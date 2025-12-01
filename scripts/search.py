from dataclasses import dataclass, field
from typing import List, Optional
from scripts.inference import run_batch_inference, setup_logging, prepare_batch_inputs
from scripts.evaluator import process_row as evaluate_decompiled_row
from scripts.evaluator import tqdm_joblib 
from scripts.create_training_pairs import extract_input_data
from src.models.vllm_sampler import VLLMSampler, VLLMSamplerClientServer, VLLMSamplerServerClone
from src.models.openai_sampler import OpenAISampler #, OpenAIChatSampler
from src.utils.reward_func import reward_func
from src.utils.prompt import edit_create_prompt, extract_c_function, asm_diff_prompt
from src.utils.exebench import ExebenchEvaluator, extract_compilation_error
from src.utils.retrieval import AsmEditRetriever
# Add after line 23 in search.py
from src.visualization.fixed_simple_tracker import create_fixed_tracker, track_completed_rows
from transformers import AutoTokenizer, pipeline
import copy
import os
import sys
import argparse
import yaml
import pandas as pd
import joblib
from joblib import Parallel, delayed
import contextlib
from tqdm import tqdm
import logging
import numpy as np
from datetime import datetime
import json
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"

@dataclass
class SearchConfig:
    input_file: str
    output_dir: str
    
    edit_model_path: str # path to the edit model to use
    
    decompilation_input_column: str # should be "decompile_-O*.source" but later perhaps we can allow raw disassembly 
    ghidra_input_column: str # should be "decompile_-O*.source"
    edit_input_column: str # should be "generations"
    reference_asm_column: str # should be "disassembly_-O*"
    data_type: str # real / synthetic
    
    reference_output_column: str = "reference_output" # should be "reference_output"

    decompile: bool = False # If True we need to decompile the function, need decompile_model_name
    
    early_stop_strategy: str = "io_correct" # "io_correct", "c_dist"
    skip_execution: bool = False # If true we should only rely on asm_dist + compilation 
    
    results_column_name: Optional[str] = None # This is required if decompile is False      
    decompile_model_name: Optional[str] = None # This is required if decompile is True
    
    opt_level: str = "-O0"
    compiler_flags: str = "-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe"
    
    # Search parameters
    search_depth: int = 4 
    search_breadth: int = 8 # default is 8 + 8 + 8 + 8 = 32
    search_beam_width: int = 2 # default is 1 -> 8 edits -> 2 narrowed down -> 8 edits -> 2 narrowed down -> 8 edits -> 2 narrowed down -> 8 edits = 
    
    # Performance parameters
    parallel_exebench_workers: int = 10 
    parallel_row_processing_workers: int = 3
    
    # VLLM parameters
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    trust_remote_code: bool = True
    port: int = None
    
    # LLM parameters
    
    decompile_temperature: float = 0.7
    decompile_top_p: float = 0.9
    decompile_top_k: int = -1
    decompile_num_samples: int = 1
    decompile_max_tokens: int = 3072
    decompile_stop_sequences: list = field(default_factory=lambda: ['#', '\n\n\n'])
    decompile_max_workers: int = 40
    
    edit_temperature: float = 0.7
    edit_top_p: float = 0.9
    edit_top_k: int = -1
    edit_num_samples: int = 1
    edit_max_tokens: int = 3072
    edit_stop_sequences: list = field(default_factory=lambda: ['#', '\n\n\n'])
    
    debug: bool = False
    limit: int = None
    shuffle: bool = False
    seed: int = 42
    start_from: int = 0
    devices: str = "6,7"
    
    # Logging control
    exebench_log_level: str = "WARNING"  # Can be DEBUG, INFO, WARNING, ERROR
    
    ## reward / reranking parameters
    
    compilation_weight: float = 0.25
    asm_weight: float = 0.25
    learned_c_weight: float = 0.00
    
    # io-percentage / correctness should be used carefully at test-time: it is strong-assumption to make that an execution oracle exists at test time
    io_percentage_weight: float = 0.25
    io_correct_weight: float = 0.25
    
    # c-weight should not be set / used unless for validation: at test time we should never believe we have access to c-dist
    c_weight: float = 0.00
    logspace: bool = True
    
    # edit prompt format 
    edit_prompt_format: str = "basic_edit" # "basic_edit", "edit_with_ghidra", "edit_asm", "edit_asm_compiler_errors", "edit_asm_c_dist"
    
    # c-feedback 
    use_real_c_dist: bool = False
    
    # optional to save validation cache -> this can help to speed up validation, but it can blow up storage
    save_cache: bool = False
    
    enable_visualization: bool = True
    viz_save_full_code: bool = True
    
    ## verifier parameters
    use_verifier: bool = False
    verifier_base_model_name: str = "meta-llama/Llama-3.1-8B"
    verifier_model_name: str = "alexshypula/decompile-search-verifier"
    verifier_device: int = "0"
    verifier_threshold: float = 0.5
    
    ## retriever parameters 
    use_retriever: bool = False 
    retriever_root_path: str = None
    retriever_k: int = 4
    
    sort_results_on_reward: bool = True
    
    
    
def filter_success_row(row, results_column_name, early_stop_strategy):
    results = row[results_column_name]
    if early_stop_strategy == "io_correct":
        return any(result["io_correct"] for result in results.values())
    elif early_stop_strategy == "c_dist":
        return any(result["c_dist"] == 0 for result in results.values())
    elif early_stop_strategy == "asm_dist":
        return any(result["asm_dist"] == 0 for result in results.values())
    else:
        raise ValueError(f"Invalid early_stop_strategy: {early_stop_strategy}")
    
    
def filter_successful_rows(df, results_column_name, early_stop_strategy):
    idx = df.apply(lambda row: filter_success_row(row, results_column_name, early_stop_strategy), axis=1)
    successful_rows = df[idx]
    unsuccessful_rows = df[~idx]
    return successful_rows, unsuccessful_rows


def debug_log_step(row, iteration: int, cfg: SearchConfig):
    logger = logging.getLogger(__name__)
    logger.debug("-"*100)
    logger.debug(f"{'*'*20} Iteration {iteration} of editing {'*'*20}")
    logger.debug(f"{'*'*20} Row fname: {row['fname']} {'*'*20}")
    logger.debug("-"*100)
    logger.debug(f"Iteration was successful: {row[f'edit_step_successful_{iteration}']}")
    logger.debug(f"Iteration was io_correct: {row[f'edit_step_io_correct_{iteration}']}")
    logger.debug(f"Iteration was asm_dist: {row[f'edit_step_asm_dist_{iteration}']}")
    logger.debug("-"*100)
    
    
    mean_io_correct = np.mean([result["io_correct"] for result in row[f'edit_results_{iteration}'].values()])
    mean_io_percentage = np.mean([result["io_percentage"] for result in row[f'edit_results_{iteration}'].values()])
    mean_asm_dist = np.mean([result["asm_dist"] for result in row[f'edit_results_{iteration}'].values()])
    mean_c_dist = np.mean([result["c_dist"] for result in row[f'edit_results_{iteration}'].values()])
    mean_compilation_errors = np.mean([result["compilation_failed"] for result in row[f'edit_results_{iteration}'].values()])
    mean_runtime_errors = np.mean([result["run_failed"] for result in row[f'edit_results_{iteration}'].values()])
    
    max_io_correct = np.max([result["io_correct"] for result in row[f'edit_results_{iteration}'].values()])
    max_io_percentage = np.max([result["io_percentage"] for result in row[f'edit_results_{iteration}'].values()])
    min_asm_dist = np.min([result["asm_dist"] for result in row[f'edit_results_{iteration}'].values()])
    min_c_dist = np.min([result["c_dist"] for result in row[f'edit_results_{iteration}'].values()])
    min_compilation_errors = np.min([result["compilation_failed"] for result in row[f'edit_results_{iteration}'].values()])
    min_runtime_errors = np.min([result["run_failed"] for result in row[f'edit_results_{iteration}'].values()])
    
    
    logger.debug(f"Mean io_correct: {mean_io_correct}")
    logger.debug(f"Mean io_percentage: {mean_io_percentage}")
    logger.debug(f"Mean asm_dist: {mean_asm_dist}")
    logger.debug(f"Mean c_dist: {mean_c_dist}")
    logger.debug(f"Mean compilation_errors: {mean_compilation_errors}")
    logger.debug(f"Mean runtime_errors: {mean_runtime_errors}")
    logger.debug(f"Max io_correct: {max_io_correct}")
    logger.debug(f"Max io_percentage: {max_io_percentage}")
    logger.debug(f"Min asm_dist: {min_asm_dist}")
    logger.debug(f"Min c_dist: {min_c_dist}")
    logger.debug(f"Min compilation_errors: {min_compilation_errors}")
    logger.debug(f"Min runtime_errors: {min_runtime_errors}")
    
    if cfg.use_verifier:
        mean_verifier_score = np.mean([result["verifier_score"] for result in row[f'edit_results_{iteration}'].values()])
        max_verifier_score = np.max([result["verifier_score"] for result in row[f'edit_results_{iteration}'].values()])
        min_verifier_score = np.min([result["verifier_score"] for result in row[f'edit_results_{iteration}'].values()])
        logger.debug(f"Mean verifier_score: {mean_verifier_score}")
        logger.debug(f"Max verifier_score: {max_verifier_score}")
        logger.debug(f"Min verifier_score: {min_verifier_score}")
    
    
def reward_func_wrapper(result_dict: dict, cfg: SearchConfig, learned_c_weight: float = np.nan):
    result_dict_copy = copy.deepcopy(result_dict)
    if cfg.use_real_c_dist == False: 
        result_dict_copy["c_dist"] = learned_c_weight
        c_weight = cfg.learned_c_weight
    else:
        c_weight = cfg.c_weight
        
    if cfg.use_verifier:
        result_dict_copy["io_percentage"] = result_dict_copy.get("verifier_score", 0.0) * 100.0
        result_dict_copy["io_correct"] = result_dict_copy.get("verifier_score", 0.0) >= cfg.verifier_threshold
    
    return reward_func(result_dict_copy, cfg.compilation_weight, cfg.io_percentage_weight, cfg.io_correct_weight, cfg.asm_weight, c_weight, cfg.logspace)
    
def get_verifier_score(reference_asm, decompiled_asm, verifier_pipe):
    if decompiled_asm is None or decompiled_asm == "":
        return 0.0
    prompt = asm_diff_prompt(reference_asm, decompiled_asm, use_diff=False)
    output = verifier_pipe(prompt)
    return output[0]["score"]

def edit_process_row(row, cfg, llm, iteration: int, override_client = None, verifier_pipe = None, 
                     retriever: AsmEditRetriever = None): 
                     
    logger = logging.getLogger(__name__)
    function_name = row.get('fname', 'unknown')
    ### get the results 
    if iteration == 1:
        results_column_name = cfg.results_column_name
        generations_column_name = cfg.edit_input_column
    else: 
        results_column_name = f"edit_results_{iteration-1}"
        generations_column_name = f"edit_extracted_functions_{iteration-1}"
        
    results = row[results_column_name]
    generations = row[generations_column_name]
    
    if cfg.learned_c_weight > 0:
        raise NotImplementedError("Learned c-weight is not implemented yet")
    
    ## prune the results based on reward func 
    graded_results = []
    existing_generations = set()
    # for generation, result in zip(generations, results):
    for result_key, result in results.items():
        generation = generations[int(result_key)]
        # deduplicate based on identical generation 
        if generation in existing_generations:
            continue
        existing_generations.add(generation)
        reward = reward_func_wrapper(result, cfg)
        graded_results.append((generation, result, reward))
        
    row[f"edit_step_rewards_{iteration-1}"] = [r[2] for r in graded_results]

    graded_results.sort(key=lambda x: x[2], reverse=True)
    
    ## prune the results based on the beam width 
    ## Iteration 0 in principle should have 1 generation for now by design
    width = cfg.search_beam_width if iteration > 0 else 1 
    width = min(width, len(graded_results))
    graded_results = graded_results[:width]
    prompts = []
    for generation, result, reward in graded_results:
        ghidra_input = extract_input_data(row, cfg.ghidra_input_column)
        if cfg.use_real_c_dist:
            c_dist = result["c_dist"]
        else:
            c_dist = np.nan
        prompts.append(format_edit_prompt(generation, ghidra_input, result, cfg.edit_prompt_format, cfg, c_dist))
        
    if cfg.use_retriever:
        new_prompts = []
        for prompt in prompts:
            retrieval_results = retriever.retrieve(prompt, k=cfg.retriever_k)
            new_prompt = format_retrieval_prompt(prompt, retrieval_results)
            new_prompts.append(new_prompt)
        prompts = new_prompts
    
    ## run inference 
    n = cfg.search_breadth // width
    logger.debug(f"Running inference with {n} samples per prompt for {function_name} iteration {iteration}")
    llm_outputs = llm.sample_batch(prompts, n=n, top_p=cfg.edit_top_p, temperature=cfg.edit_temperature, override_client=override_client)
    
    generations_dict = {}
    all_gen_idx = 0
    for prompt_output, parent_graded_result in zip(llm_outputs, graded_results):
        parent_generation, parent_result, parent_reward = parent_graded_result
        _prompt = prompt_output.prompt
        
        for j in range(len(prompt_output.outputs)):
            generation = prompt_output.outputs[j].text
            # import pdb; pdb.set_trace()
            extracted_function = extract_c_function(generation, cfg.edit_stop_sequences)
            generations_dict[all_gen_idx] = {
                "ghidra_input": ghidra_input,
                "parent_generation": parent_generation,
                "parent_result": parent_result,
                "parent_reward": parent_reward,
                "prompt": _prompt,
                "generation": generation, 
                "extracted_function": extracted_function, 
                "timestamp": datetime.now().isoformat()
            }
            all_gen_idx += 1
        
    # extracted_functions = [generations_dict[i]["extracted_function"] for i in generations_dict.keys()]
   
    ## evaluate with exebench evaluator 
    ee = ExebenchEvaluator(row, save_cache=cfg.save_cache)
    
    
    if cfg.debug:
        pbar = tqdm(total=len(generations_dict), desc="Evaluating generations")
    else:
        pbar = None
    
    # for i, (generation, result) in enumerate(zip(extracted_functions, graded_results)):
    
    ## Get the reference asm and output from the first result 
    reference_asm = row[cfg.reference_asm_column]
    reference_output = row[cfg.reference_output_column]
    
    evaluated_results = {}
    logger.debug(f"Evaluating {len(generations_dict)} generations for {function_name} iteration {iteration}")
    for i, gen_dict in generations_dict.items():
        idx_result = gen_dict
        eval_result = ee.evaluate(gen_dict["extracted_function"], reference_output, reference_asm, 
                                  cfg.opt_level, cfg.compiler_flags, 
                                  data_type=cfg.data_type, subset_keys=None, 
                                  max_workers=cfg.parallel_exebench_workers,
                                  skip_execution=cfg.skip_execution)
        idx_result["io_correct"] = eval_result["io_correct"]
        idx_result["io_percentage"] = eval_result["io_percentage"]
        idx_result["io_comparison_data"] = eval_result["io_comparison_data"]
        idx_result["compilation_failed"] = eval_result["compilation_failed"]
        idx_result["run_failed"] = eval_result["run_failed"]
        idx_result["c_dist"] = eval_result["c_dist"]
        idx_result["asm_dist"] = eval_result["asm_dist"]
        idx_result["reference_func_asm"] = eval_result["reference_func_asm"]
        idx_result["generated_func_asm"] = eval_result["decompiled_func_asm"]
        idx_result["reference_func"] = eval_result["reference_func"]
        if cfg.use_verifier and verifier_pipe is not None:
            idx_result["verifier_score"] = get_verifier_score(reference_asm, eval_result["decompiled_func_asm"], verifier_pipe)
        # we chould make the next one generated_func but in case we break downstream
        idx_result["decompiled_func"] = eval_result["decompiled_func"]
        idx_result["compilation_errors"] = extract_compilation_error(eval_result["compilation_errors"])
        idx_result["runtime_errors"] = eval_result["runtime_errors"]
        idx_result["reloc_norm_dist"] = eval_result["reloc_norm_dist"]
        idx_result["object_norm_dist"] = eval_result["object_norm_dist"]
        idx_result["stripped_norm_dist"] = eval_result["stripped_norm_dist"]
        idx_result["stripped_reloc_norm_dist"] = eval_result["stripped_reloc_norm_dist"]
        idx_result["reloc_exact_match"] = eval_result["reloc_exact_match"]
        idx_result["object_exact_match"] = eval_result["object_exact_match"]
        idx_result["stripped_reloc_exact_match"] = eval_result["stripped_reloc_exact_match"]
        idx_result["stripped_object_exact_match"] = eval_result["stripped_object_exact_match"]
        evaluated_results[i] = idx_result
        if pbar is not None:
            pbar.update(1)
            pbar.set_description(f"Evaluating generations {pbar.n}/{len(generations_dict)} for {function_name} iteration {iteration}")
    if pbar is not None:
        pbar.close()
    
    results_column_name = f"edit_results_{iteration}"
    row[results_column_name] = evaluated_results
    row[f"edit_prompts_{iteration}"] = prompts
    row[f"edit_extracted_functions_{iteration}"] = [gen_dict["extracted_function"] for gen_dict in generations_dict.values()]
    row[f"edit_step_successful_{iteration}"] = filter_success_row(row, results_column_name, cfg.early_stop_strategy)
    row[f"edit_step_io_correct_{iteration}"] = filter_success_row(row, results_column_name, "io_correct")
    row[f"edit_step_asm_dist_{iteration}"] = filter_success_row(row, results_column_name, "asm_dist")
    
    if cfg.debug:
        debug_log_step(row, iteration, cfg)

    ee.clear_cache()
    ## return the results 
    return row

def summarize_row(row, cfg):
    """Collect all results from a row for best-of-N analysis."""
    all_results = {}
    result_idx = 0
    
    # First collect initial results if they exist
    if cfg.results_column_name and cfg.results_column_name in row and isinstance(row[cfg.results_column_name], dict):
        initial_results = row[cfg.results_column_name]
        for key, result in initial_results.items():
            all_results[result_idx] = result
            result_idx += 1
    
    # Then collect edit results from each iteration
    for i in range(1, cfg.search_depth + 1):
        results_key = f"edit_results_{i}"
        if results_key in row and isinstance(row[results_key], dict):
            results = row[results_key]
            for key, result in results.items():
                all_results[result_idx] = result
                result_idx += 1
    
    # Calculate max possible generations
    max_total_generations = cfg.search_depth * cfg.search_breadth
    if cfg.results_column_name and cfg.results_column_name in row:
        # Add initial generations count
        initial_count = len(row.get(cfg.results_column_name, {}))
        max_total_generations += initial_count
        
    ## re-sort results based on the reward func if in cfg 
    if cfg.sort_results_on_reward: 
        scored_results = []
        for result in all_results.values():
            reward = reward_func_wrapper(result, cfg)
            scored_results.append((result, reward))
        scored_results.sort(key=lambda x: x[1], reverse=True)
        all_results = {i: result for i, (result, _) in enumerate(scored_results)}
    
    return all_results, max_total_generations


def compute_best_of_n_stats(all_row_results, output_dir):
    """Compute best-of-N statistics for compilation, runtime, io_correct, and io_percentage."""
    logger = logging.getLogger(__name__)
    
    # Find maximum number of generations across all rows
    max_generations = 0
    for row_results in all_row_results:
        if isinstance(row_results, dict) and row_results:
            max_idx = max((int(k) for k in row_results.keys() if str(k).isdigit()), default=-1)
            if max_idx + 1 > max_generations:
                max_generations = max_idx + 1

    if max_generations == 0:
        logger.warning("No valid results found for best-of-N analysis")
        return

    best_of_n_stats = {}
    for N in range(1, max_generations + 1):
        n_rows = 0
        n_compile = 0
        n_runtime = 0
        n_io = 0
        n_asm_zero = 0
        io_percentages = []
        asm_distances = []
        c_distances = []
        
        for row_results in all_row_results:
            if not isinstance(row_results, dict) or not row_results:
                continue
                
            n_rows += 1
            found_compile = False
            found_runtime = False
            found_io = False
            found_asm_zero = False
            best_io_percentage = 0.0
            best_asm_distance = float('inf')
            best_c_distance = float('inf')
            
            # Sort keys to ensure consistent "first N" selection
            available_keys = sorted(row_results.keys(), key=lambda x: int(x) if str(x).isdigit() else float('inf'))
            
            for i, key in enumerate(available_keys[:N]):
                res = row_results.get(key)
                if res is None:
                    continue
                    
                if not res.get("compilation_failed", True):
                    found_compile = True
                if not res.get("run_failed", True):
                    found_runtime = True
                if res.get("io_correct", False):
                    found_io = True
                if res.get("asm_dist", float('inf')) == 0:
                    found_asm_zero = True
                best_io_percentage = max(best_io_percentage, res.get("io_percentage", 0.0))
                best_asm_distance = min(best_asm_distance, res.get("asm_dist", float('inf')))
                best_c_distance = min(best_c_distance, res.get("c_dist", float('inf')))
            
            if found_compile:
                n_compile += 1
            if found_runtime:
                n_runtime += 1
            if found_io:
                n_io += 1
            if found_asm_zero:
                n_asm_zero += 1
                
            io_percentages.append(best_io_percentage)
            asm_distances.append(best_asm_distance if best_asm_distance != float('inf') else 1.0)
            c_distances.append(best_c_distance if best_c_distance != float('inf') else 1.0)

        best_of_n_stats[N] = {
            "n_rows": n_rows,
            "n_asm_zero": n_asm_zero,
            "compile_success_rate": n_compile / n_rows if n_rows else 0,
            "runtime_success_rate": n_runtime / n_rows if n_rows else 0,
            "io_success_rate": n_io / n_rows if n_rows else 0,
            "asm_zero_success_rate": n_asm_zero / n_rows if n_rows else 0,
            "mean_best_io_percentage": sum(io_percentages) / len(io_percentages) if io_percentages else 0,
            "mean_best_asm_distance": sum(asm_distances) / len(asm_distances) if asm_distances else 0,
            "mean_best_c_distance": sum(c_distances) / len(c_distances) if c_distances else 0,
        }

    # Save to JSON
    out_json = os.path.join(output_dir, "best_of_n_stats.json")
    with open(out_json, 'w') as f:
        json.dump(best_of_n_stats, f, indent=2)
    
    # Save to YAML
    out_yaml = os.path.join(output_dir, "best_of_n_stats.yaml")
    with open(out_yaml, 'w') as f:
        yaml.dump(best_of_n_stats, f)
    
    # Save to CSV
    import pandas as pd
    df = pd.DataFrame.from_dict(best_of_n_stats, orient='index')
    out_csv = os.path.join(output_dir, "best_of_n_stats.csv")
    df.to_csv(out_csv)
    
    logger.info(f"Best-of-N statistics saved to: {out_json}, {out_yaml}, {out_csv}")
    
    # Log first few N values
    logger.info("Best-of-N statistics (first 5 N):")
    for N in range(1, min(6, max_generations + 1)):
        stats = best_of_n_stats[N]
        logger.info(f"N={N}: compile={stats['compile_success_rate']:.2%}, runtime={stats['runtime_success_rate']:.2%}, io={stats['io_success_rate']:.2%}, mean_io%={stats['mean_best_io_percentage']:.1f}")
    
    return best_of_n_stats


def compute_dataset_summary_stats(all_row_results, output_dir):
    """Compute overall dataset summary statistics."""
    logger = logging.getLogger(__name__)
    
    total_rows = len(all_row_results)
    total_generations = 0
    rows_with_compile_success = 0
    rows_with_runtime_success = 0
    rows_with_io_success = 0
    
    all_io_percentages = []
    all_asm_distances = []
    all_c_distances = []
    
    for row_results in all_row_results:
        if not isinstance(row_results, dict) or not row_results:
            continue
            
        total_generations += len(row_results)
        
        # Check if this row has any successful results
        has_compile_success = False
        has_runtime_success = False
        has_io_success = False
        
        for result in row_results.values():
            if not result.get("compilation_failed", True):
                has_compile_success = True
            if not result.get("run_failed", True):
                has_runtime_success = True
            if result.get("io_correct", False):
                has_io_success = True
                
            # Collect all metrics
            all_io_percentages.append(result.get("io_percentage", 0.0))
            asm_dist = result.get("asm_dist", float('inf'))
            c_dist = result.get("c_dist", float('inf'))
            all_asm_distances.append(asm_dist if asm_dist != float('inf') else 1.0)
            all_c_distances.append(c_dist if c_dist != float('inf') else 1.0)
        
        if has_compile_success:
            rows_with_compile_success += 1
        if has_runtime_success:
            rows_with_runtime_success += 1
        if has_io_success:
            rows_with_io_success += 1
    
    summary_stats = {
        "total_rows": total_rows,
        "total_generations": total_generations,
        "avg_generations_per_row": total_generations / total_rows if total_rows else 0,
        "rows_with_compile_success": rows_with_compile_success,
        "rows_with_runtime_success": rows_with_runtime_success,
        "rows_with_io_success": rows_with_io_success,
        "compile_success_rate": rows_with_compile_success / total_rows if total_rows else 0,
        "runtime_success_rate": rows_with_runtime_success / total_rows if total_rows else 0,
        "io_success_rate": rows_with_io_success / total_rows if total_rows else 0,
        "mean_io_percentage": sum(all_io_percentages) / len(all_io_percentages) if all_io_percentages else 0,
        "mean_asm_distance": sum(all_asm_distances) / len(all_asm_distances) if all_asm_distances else 0,
        "mean_c_distance": sum(all_c_distances) / len(all_c_distances) if all_c_distances else 0,
    }
    
    # Save to JSON
    out_json = os.path.join(output_dir, "dataset_summary_stats.json")
    with open(out_json, 'w') as f:
        json.dump(summary_stats, f, indent=2)
    
    # Save to YAML
    out_yaml = os.path.join(output_dir, "dataset_summary_stats.yaml")
    with open(out_yaml, 'w') as f:
        yaml.dump(summary_stats, f)
    
    logger.info(f"Dataset summary statistics saved to: {out_json}, {out_yaml}")
    logger.info(f"Dataset summary: {total_rows} rows, {total_generations} total generations")
    logger.info(f"Success rates - compile: {summary_stats['compile_success_rate']:.2%}, runtime: {summary_stats['runtime_success_rate']:.2%}, io: {summary_stats['io_success_rate']:.2%}")
    
    return summary_stats


def make_llm(cfg, sampler_class): 
    # Base parameters that all sampler classes accept
    base_params = {
        'model_name': cfg.edit_model_path,
        'tensor_parallel_size': cfg.tensor_parallel_size,
        'max_model_len': cfg.max_model_len,
        'gpu_memory_utilization': cfg.gpu_memory_utilization,
        'trust_remote_code': cfg.trust_remote_code,
        'temperature': cfg.edit_temperature,
        'top_p': cfg.edit_top_p,
        'n': cfg.edit_num_samples,
        'max_tokens': cfg.edit_max_tokens,
        'stop_sequences': cfg.edit_stop_sequences,
        'visible_devices': cfg.devices,
    }
    
    # Add parameters specific to ClientServer classes
    if sampler_class in [VLLMSamplerClientServer, VLLMSamplerServerClone]:
        base_params['log_dir'] = cfg.output_dir
        if hasattr(cfg, 'port') and cfg.port is not None:
            base_params['port'] = cfg.port
    
    llm = sampler_class(**base_params)
    return llm


def make_verifier_pipe(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg.verifier_base_model_name)
    pipe = pipeline("text-classification", model=cfg.verifier_model_name, tokenizer=tokenizer, device=cfg.verifier_device)
    return pipe


def make_classifier_pipe(cfg): 
    tokenizer = AutoTokenizer.from_pretrained(cfg.classifier_base_model_name)


def iteratively_edit_process_row(row, cfg, llm, verifier_pipe = None): 
    
    
    if llm is None:
        if "gpt" in cfg.edit_model_path:
            llm = make_llm(cfg, OpenAISampler)
        else:
            llm = make_llm(cfg, VLLMSamplerServerClone)
        
    if cfg.use_retriever: 
        retriever = AsmEditRetriever(cfg.retriever_root_path)
    else:
        retriever = None

        
    # _override_client = llm.make_client() if isinstance(llm, VLLMSamplerClientServer) else None

    for i in range(1, cfg.search_depth + 1):
        row = edit_process_row(row, cfg, llm, i, verifier_pipe = verifier_pipe, retriever = retriever)
        if row[f"edit_step_successful_{i}"]:
            break
    
    # Collect all results for this row for later analysis
    row_results, max_total_generations = summarize_row(row, cfg)
    row["all_results_for_analysis"] = row_results
    row["max_total_generations"] = max_total_generations
        
    return row
    
    
    
    
def format_edit_prompt(generation, ghidra_input, result, edit_prompt_format, cfg, predicted_c_dist: Optional[float] = None):
    # decompiled_func should also suffice as an input 
    match edit_prompt_format:
        case "basic_edit":
            return edit_create_prompt(generation)
        case "edit_with_ghidra":
            return edit_create_prompt(generation, ghidra_input)
        case "edit_asm":
            return edit_create_prompt(generation, ghidra_input, result["reference_func_asm"], result["generated_func_asm"], cfg.opt_level)
        case "edit_asm_compiler_errors":
            return edit_create_prompt(generation, ghidra_input, result["reference_func_asm"], result["generated_func_asm"], cfg.opt_level, result["compilation_errors"])
        case "edit_asm_c_dist":
            if cfg.use_real_c_dist:
                return edit_create_prompt(generation, ghidra_input, result["reference_func_asm"], result["generated_func_asm"], cfg.opt_level, result["c_dist"])
            else:
                return edit_create_prompt(generation, ghidra_input, result["reference_func_asm"], result["generated_func_asm"], cfg.opt_level, predicted_c_dist)
        case _:
            raise ValueError(f"Invalid edit_prompt_format: {edit_prompt_format}")
        
        
def format_retrieval_prompt(formatted_edit_prompt: str, retrieval_results: List[dict]): 
    retrieved_results_str = ""
    for i,result in enumerate(retrieval_results):
        retrieved_results_str += f"Retrieved Result {i+1}: {result['full_context']}\n"
    final_prompt = f"The Most Similar Retrieved Results are: {retrieved_results_str}" 
    final_prompt += "\n\n" + f"Now please solve the following task: {formatted_edit_prompt}"
    final_prompt += "All output must be runnable c code: please do not provide any other text like explanations, reasoning, in the final output."
    return final_prompt
    
    
def main():
    parser = argparse.ArgumentParser(description='Run LLM search on ExeBench results using vLLM')
    parser.add_argument('--config_path', type=str, default='config.yaml', help='Path to YAML config file')
    args = parser.parse_args()
    config_path = args.config_path
    if not os.path.exists(config_path):
        print("Config file 'config.yaml' not found. Please create it.")
        print("See the SearchConfig class for available configuration options.")
        sys.exit(1)
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    cfg = SearchConfig(**cfg)
    
    if not os.path.exists(cfg.output_dir):
        os.makedirs(cfg.output_dir, exist_ok=True)
    
    setup_logging(cfg.debug, os.path.join(cfg.output_dir, 'search.log'))    
    logger = logging.getLogger(__name__)
    
    # Set ExebenchEvaluator logging to WARNING level to reduce verbosity
    exebench_logger = logging.getLogger('src.utils.exebench')
    exebench_logger.setLevel(logging.WARNING)
    
    
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.devices
    
    ## Do All Checks
    
    logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
    logger.info(f"Doing all checks...")
    
    # if cfg.debug:
    #     cfg.parallel_row_processing_workers = 1
        
    assert cfg.early_stop_strategy in ["io_correct", "c_dist", "asm_dist"], f"early_stop_strategy must be either io_correct or c_dist or asm_dist, got {cfg.early_stop_strategy}"
    
    assert cfg.compilation_weight + cfg.asm_weight + cfg.learned_c_weight + cfg.io_percentage_weight + cfg.io_correct_weight + cfg.c_weight == 1.0, f"weights must sum to 1.0, got {cfg.compilation_weight + cfg.asm_weight + cfg.learned_c_weight + cfg.io_percentage_weight + cfg.io_correct_weight + cfg.c_weight}"
    
    if cfg.skip_execution:
        assert cfg.io_percentage_weight == 0 and cfg.io_correct_weight == 0, "io-percentage / correctness should be 0 if skip_execution is True"
    
    if cfg.learned_c_weight > 0:
        raise NotImplementedError("Learned c-weight is not implemented yet")
    
    if cfg.edit_prompt_format == "edit_asm_c_dist": 
        if cfg.use_real_c_dist:
            logger.warning("use_real_c_dist is set: this should never be used at test time: only for validation / empirical understanding of using ground-truth c-dist")
        else:
            raise NotImplementedError("Predicted c-dist is not implemented yet")
        
    if cfg.c_weight > 0:
        logger.warning("c-weight is set, but it should not be used at test time")
        
    if cfg.io_percentage_weight > 0 or cfg.io_correct_weight > 0:
        logger.warning("io-percentage / correctness should be used carefully at test-time: it is strong-assumption to make that an execution oracle exists at test time")
    
    if cfg.decompile:
        assert cfg.decompile_model_name is not None, "decompile_model_name is required if decompile is True"
        if cfg.results_column_name is not None:
            logger.warning(f"results_column_name is provided, but it will be ignored and overwritten by the decompile model")
    else:
        assert cfg.results_column_name is not None, "results_column_name is required if decompile is False"
        
    dataset = pd.read_json(cfg.input_file, lines=True)
    
    if cfg.shuffle:
        # dataset = dataset.shuffle(seed=cfg.seed)
        dataset = dataset.sample(frac=1, random_state=cfg.seed)
        
    if cfg.limit:
        dataset = dataset.iloc[cfg.start_from:cfg.start_from + cfg.limit]
    else:
        dataset = dataset.iloc[cfg.start_from:]

    assert cfg.edit_prompt_format in ["basic_edit", "edit_with_ghidra", "edit_asm", "edit_asm_compiler_errors", "edit_asm_c_dist"], f"Invalid edit_prompt_format: {cfg.edit_prompt_format}"
    
    for colname in [cfg.reference_asm_column, cfg.reference_output_column]:
        assert colname in dataset.columns, f"column {colname} not found in dataset"
    
    logger.info(f"All checks passed! Beginning search...")
        
    # we need to run inference + evaluate to get the results 
    if cfg.decompile: 
        logger.info(f"Running decompilation...")
        
        llm = VLLMSampler(
            model_name=cfg.decompile_model_name,
            tensor_parallel_size=cfg.tensor_parallel_size,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            trust_remote_code=cfg.trust_remote_code,
            temperature=cfg.decompile_temperature,
            top_p=cfg.decompile_top_p,
            n=cfg.decompile_num_samples,
            max_tokens=cfg.decompile_max_tokens,
            stop_sequences=cfg.decompile_stop_sequences,
        )
        
        batch_inputs = prepare_batch_inputs(dataset, cfg.decompilation_input_column)
        
        inference_results = run_batch_inference(
            llm=llm,
            batch_inputs=batch_inputs,
            input_type=cfg.decompilation_input_column,
            opt_level=cfg.opt_level,
            stop_sequences=cfg.decompile_stop_sequences,
        )
        
        logger.info(f"Decompilation completed! Evaluating decompiled results...")
        
        # Properly cleanup the decompilation model before proceeding
        try:
            llm.cleanup()
        except Exception as e:
            logger.warning(f"Error during decompilation model cleanup: {e}")
        
        # Add a small delay to ensure cleanup is complete
        time.sleep(2)
        
        
        with tqdm_joblib(tqdm(total=len(batch_inputs), desc="Evaluating decompiled results")) as progress_bar:
            evaluated_results = Parallel(n_jobs=cfg.decompile_max_workers, prefer="threads")(
                delayed(evaluate_decompiled_row)(row, cfg) for row in inference_results
            )
        
        new_dataset = []    
        for result, row in zip(evaluated_results, batch_inputs):
            row["results"] = result
            new_dataset.append(row)
            
        decompiled_results = pd.DataFrame(new_dataset)
        
        logger.info(f"Decompiled results evaluated!")
        
        # now we need to run inference + evaluate to get the results 
        
    else: 
        assert cfg.results_column_name is not None, "results_column_name is required if decompile is False"
        assert cfg.results_column_name in dataset.columns, f"results_column_name {cfg.results_column_name} not found in dataset"
        decompiled_results = dataset 
    
    successful_rows, unsuccessful_rows = filter_successful_rows(decompiled_results, cfg.results_column_name, cfg.early_stop_strategy)
    
    logger.info(f"After decompilation, {len(successful_rows) / len(decompiled_results) * 100:.2f}% of rows are successful: {len(successful_rows)}/{len(decompiled_results)}")
    logger.info(f"After decompilation, {len(unsuccessful_rows) / len(decompiled_results) * 100:.2f}% of rows are unsuccessful: {len(unsuccessful_rows)}/{len(decompiled_results)}")
    
    
    if "gpt" in cfg.edit_model_path: 
        SamplerClass = OpenAISampler
    
    else: 
        if cfg.parallel_row_processing_workers > 1:
            SamplerClass = VLLMSamplerClientServer
        else:
            SamplerClass = VLLMSampler

            
    edit_llm = make_llm(cfg, SamplerClass)
    
    verifier_pipe = make_verifier_pipe(cfg) if cfg.use_verifier else None
    
    if cfg.parallel_row_processing_workers > 1 and isinstance(edit_llm, VLLMSamplerClientServer):
        setattr(cfg, "port", edit_llm.port)
    
    n_total_rows = len(decompiled_results)
    total_successful_rows = len(successful_rows)
    total_rows = len(decompiled_results)
    n_unsuccessful_rows = len(unsuccessful_rows)
    
    new_rows = []
    new_successful_rows = []
    new_unsuccessful_rows = []
    n_new_successful_rows = 0
    n_new_unsuccessful_rows = 0
    
    n_remaining_rows = len(unsuccessful_rows)
    n_rows_attempted = 0
    n_io_correct_rows = 0
    n_asm_dist_rows = 0 
    
    
    desc = f"Editing {n_unsuccessful_rows}/{total_rows}, {n_new_successful_rows}/{n_unsuccessful_rows} ({n_new_successful_rows / n_unsuccessful_rows * 100:.2f}%) new successful rows, " \
        f"{n_io_correct_rows}/{n_unsuccessful_rows} ({n_io_correct_rows / n_unsuccessful_rows * 100:.2f}%) new io_correct rows, " \
        f"{n_asm_dist_rows}/{n_unsuccessful_rows} ({n_asm_dist_rows / n_unsuccessful_rows * 100:.2f}%) new asm_dist rows"
    
    logger.info(f"Editing {n_remaining_rows}/{total_rows} remaining rows, {n_new_successful_rows}/{n_unsuccessful_rows} ({n_new_successful_rows / n_unsuccessful_rows * 100:.2f}%) new successful rows, " \
        f"{n_io_correct_rows}/{n_unsuccessful_rows} ({n_io_correct_rows / n_unsuccessful_rows * 100:.2f}%) new io_correct rows, " \
        f"{n_asm_dist_rows}/{n_unsuccessful_rows} ({n_asm_dist_rows / n_unsuccessful_rows * 100:.2f}%) new asm_dist rows")
    
    _edit_llm = None if cfg.parallel_row_processing_workers > 1 else edit_llm
    elapsed_time = 0
    start_time = time.time()
    
    with tqdm(total=n_unsuccessful_rows, desc=desc, position=0, leave=True) as progress_bar:
    # with tqdm_joblib(tqdm(total=n_unsuccessful_rows, desc=desc, position=0, leave=True)) as progress_bar:
        for edited_row in Parallel(n_jobs=cfg.parallel_row_processing_workers, prefer="threads", return_as="generator_unordered")(
        # for edited_row in Parallel(n_jobs=cfg.parallel_row_processing_workers, return_as="generator_unordered", verbose=10)(
            delayed(iteratively_edit_process_row)(row, cfg, _edit_llm, verifier_pipe) for row in unsuccessful_rows.to_dict('records')
        ):
            
            

            # if edited_row[f"edit_step_successful_{cfg.search_depth}"]:
            is_successful = False
            is_io_correct = False
            is_asm_dist = False
            for i in range(1, cfg.search_depth + 1):
                colname = f"edit_step_successful_{i}"
                io_correct_colname = f"edit_step_io_correct_{i}"
                asm_dist_colname = f"edit_step_asm_dist_{i}"
                if colname in edited_row and edited_row[colname]:
                    is_successful = True
                if io_correct_colname in edited_row and edited_row[io_correct_colname]:
                    is_io_correct = True
                if asm_dist_colname in edited_row and edited_row[asm_dist_colname]:
                    is_asm_dist = True
            
            # Count io_correct and asm_dist regardless of success status
            n_io_correct_rows += 1 if is_io_correct else 0
            n_asm_dist_rows += 1 if is_asm_dist else 0
            
            if is_successful:
                new_rows.append(edited_row)
                new_successful_rows.append(edited_row)
                n_new_successful_rows += 1
            else:
                new_unsuccessful_rows.append(edited_row)
                n_new_unsuccessful_rows += 1
            n_remaining_rows -= 1
            n_rows_attempted += 1
            # Manually update the progress bar
            progress_bar.update(1)
            desc = f"Editing {n_remaining_rows}/{n_unsuccessful_rows} remaining rows, {n_new_successful_rows}/{n_unsuccessful_rows} ({n_new_successful_rows / n_unsuccessful_rows * 100:.2f}%) new successful rows, " \
                f"{n_io_correct_rows}/{n_unsuccessful_rows} ({n_io_correct_rows / n_unsuccessful_rows * 100:.2f}%) new io_correct rows, " \
                f"{n_asm_dist_rows}/{n_unsuccessful_rows} ({n_asm_dist_rows / n_unsuccessful_rows * 100:.2f}%) new asm_dist rows"
            
            elapsed_time = time.time() - start_time
            average_time_per_row = elapsed_time / n_rows_attempted
            estimated_time_remaining = average_time_per_row * (n_unsuccessful_rows - n_rows_attempted)
            desc += f", Estimated time remaining: {estimated_time_remaining/60/60:.2f} hours. Average time per row: {average_time_per_row/60:.2f} minutes"
            progress_bar.set_description(desc)
            logging.debug(desc)
    
    new_successful_rows = pd.DataFrame(new_successful_rows)
    new_unsuccessful_rows = pd.DataFrame(new_unsuccessful_rows)
    
    successful_rows = pd.concat([successful_rows, new_successful_rows])
    unsuccessful_rows = new_unsuccessful_rows
    # unsuccessful_rows = pd.concat([unsuccessful_rows, new_unsuccessful_rows])
    logger.info(f"After editing, {len(successful_rows) / len(decompiled_results) * 100:.2f}% of rows are successful: {len(successful_rows)}/{len(decompiled_results)}")
    logger.info(f"After editing, {len(unsuccessful_rows) / len(decompiled_results) * 100:.2f}% of rows are unsuccessful: {len(unsuccessful_rows)}/{len(decompiled_results)}")
    
    all_rows = pd.concat([successful_rows, unsuccessful_rows])
    
    # Properly cleanup the edit model
    try:
        edit_llm.cleanup()
    except Exception as e:
        logger.warning(f"Error during edit model cleanup: {e}")
    
    logger.info(f"Search completed! Saving results...")
    successful_rows.to_json(os.path.join(cfg.output_dir, "successful_rows.jsonl"), lines=True, orient="records")
    unsuccessful_rows.to_json(os.path.join(cfg.output_dir, "unsuccessful_rows.jsonl"), lines=True, orient="records")
    all_rows.to_json(os.path.join(cfg.output_dir, "all_rows.jsonl"), lines=True, orient="records")
    logger.info(f"Results saved to {cfg.output_dir}")
    
    tracker = create_fixed_tracker(cfg)
    track_completed_rows(tracker, all_rows, cfg, logger)
    logger.info(f"Visualizations saved to {cfg.output_dir}")
    
    logger.info(f"After editing, {len(successful_rows) / len(decompiled_results) * 100:.2f}% of rows are successful: {len(successful_rows)}/{len(decompiled_results)}")
    logger.info(f"After editing, {len(unsuccessful_rows) / len(decompiled_results) * 100:.2f}% of rows are unsuccessful: {len(unsuccessful_rows)}/{len(decompiled_results)}")
    
    # Compute and save comprehensive statistics
    logger.info("Computing comprehensive statistics...")
    all_row_results = []
    for _, row in all_rows.iterrows():
        if "all_results_for_analysis" in row:
            all_row_results.append(row["all_results_for_analysis"])
        else:
            # Fallback: collect results from the row
            row_results, _ = summarize_row(row, cfg)
            all_row_results.append(row_results)
    
    # Compute dataset summary statistics
    compute_dataset_summary_stats(all_row_results, cfg.output_dir)
    
    # Compute best-of-N statistics
    compute_best_of_n_stats(all_row_results, cfg.output_dir)
    
    
    
        
    
        
    
        
if __name__ == "__main__":
    main()
        
        
        
