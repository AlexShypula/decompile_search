from src.utils.reward_func import reward_func, assign_goal_condition_label
from src.utils.prompt import edit_create_prompt, decomp_create_prompt, c_dist_prompt, clean_decompiled_source, asm_diff_prompt
from src.utils.prompt import clean_decompiled_source, decomp_header_source_prompt, build_header_source_target, clean_redundant_deps
from src.utils.exebench import extract_compilation_error, diff_io
from src.utils.asm_dist import asm_swap_lines, asm_delete_lines
from scripts.create_base_training_pairs import extract_input_data_and_header
from dataclasses import dataclass, field
from typing import List, Union, Optional
import yaml
import argparse
import math
import json
import os
import logging
from copy import deepcopy
from itertools import permutations
import random
import pandas as pd
from tqdm import tqdm
import joblib 
import contextlib
from joblib import Parallel, delayed
import sys


@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into tqdm progress bar given as argument"""
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


def nan_to_none(value):
    """Convert NaN values to None for consistent handling."""
    return None if pd.isna(value) else value


def nan_to_empty_str(value):
    """Convert NaN values to empty string for consistent handling."""
    return "" if pd.isna(value) else value
        

def setup_logging(debug: bool = False):
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    if debug:
        logger.setLevel(logging.DEBUG)
    return logger


@dataclass
class Config:
    # Support both single file and list of files
    input_jsonl: Union[str, List[str]]
    optimization_level: Union[str, List[str]]
    splits: Union[str, List[str]]
    output_directory: str 
    input_columns: List[str] # decompiled source or assembly 
    target_column: str # ground truth, i.e. func_def 
    
    
    generations_column: str # generations from the LLM 
    results_column: str # corresponding results dictionary from the eval script 
    ref_asm_column: str # ref_disas_-O* or stripped_ref_disas_-O*
    generation_asm_field: str # object_disassembly_-O* potentially object_stripped_disassembly_-O*
    
    # Preference pairs decompile
    n_decompile_preference_pairs_generations: int = 12 # not including target 
    n_decompile_preference_pairs_with_target: int = 4
    
    # Preference pairs edit 
    n_edit_prompts: int = 8
    n_edit_preference_pairs_generations: int = 16 # Total
    n_edit_preference_pairs_with_target: int = 8
    
    n_edit_prompts_incorrect_ratio: float = .34 # if the ratio is below this, make fewer prompts with this ratio
    n_edit_preference_pairs_incorrect_ratio: float = .34 # if the ratio is below this, make fewer preference pairs
    decompiled_data_type: str = "synthetic" # "synthetic" or "real"
    asm_imbalance_ratio: float = 0.25 # do not allow the prop of incorrect / correct to be more than this ratio
    aug_asm_pairs: bool = True
    max_aug_asm_pairs: int = None
    
    # Reward function parameters
    compilation_weight: float = 0.20
    io_percentage_weight: float = 0.20
    io_correct_weight: float = 0.20
    asm_weight: float = 0.20
    c_weight: float = 0.20
    logspace: bool = True
    
    # Processing options
    limit: int = None
    start_from: int = 0
    debug: bool = False
    shuffle: bool = False
    n_jobs: int = 40
    
    # Corrupt Assembly Pairs
    corrupt_asm_pairs: bool = False
    corrupt_swap_ratio: float = 0.5
    corrupt_delete_ratio: float = 0.5
    corrupt_min_lines_swap: int = 3
    corrupt_max_lines_swap: int = 10
    corrupt_min_lines_delete: int = 4
    corrupt_max_lines_delete: int = 10
    
    # Only generate asm_diff outputs
    asm_diff_only: bool = False
    
    def get_input_files(self) -> List[str]:
        """Convert input_jsonl to list format"""
        if isinstance(self.input_jsonl, str):
            return [self.input_jsonl]
        return self.input_jsonl
    
    def get_optimization_levels(self) -> List[str]:
        """Convert optimization_level to list format"""
        if isinstance(self.optimization_level, str):
            return [self.optimization_level]
        return self.optimization_level

    def get_splits(self) -> List[str]:
        """Convert splits to list format"""
        if isinstance(self.splits, str):
            return [self.splits]
        return self.splits

    def get_input_columns(self) -> List[str]:
        """Convert input_columns to list format"""
        if isinstance(self.input_columns, str):
            return [self.input_columns]
        return self.input_columns

def extract_input_data(item: dict, input_column: str) -> str:
    """Extract input data from item based on column specification"""
    input_data = None
    if "decompile" in input_column:
        # Handle decompile.source format like in inference.py
        colname = input_column.split(".")[0]  # Extract "decompile" from "decompile.source"
        sample_data = item[colname]
        if isinstance(sample_data, dict):
            input_data = sample_data["source"]
            input_data = clean_decompiled_source(input_data)
        else:
            raise ValueError(f"Sample data is not a dictionary: {sample_data}")
    else:
        # Handle direct column access
        input_data = item.get(input_column, "")
    
    return input_data or ""



  
  
# Huggingface Preference Format for   
# {"prompt": "The sky is",
#  "chosen": " blue.",
#  "rejected": " green."}

## Huggingface Prompt-Completion Format
# {"prompt": "The sky is",
#  "completion": " blue."}

## Hugginface Prompt-Only (for GRPO)
# {"prompt": "The sky is"}

## Autotrain text regression format
# {"text": "The sky is",
#  "target": " blue."}

## Overall Logic 

# 1. Decompile: We hae 2 major steps Input -> Decompiled  
# 2. Edit: Decompiled (incorrect) -> Decompiled (ideally improved) 

# within each of these we have 3 datasets to create 

# prompt completion (SFT)
# preference (DPO) 
# prompt-only (GRPO)

def create_all_edit_prompt_variants(
    decompiled_input, 
    input_data=None, 
    reference_asm=None, 
    decompile_asm=None, 
    opt_level=None, 
    compilation_errors=None, 
    c_dist=None, 
    goal_condition_label=None
):
    """Create all 5 variants of edit prompts"""
    return {
        "basic_edit": edit_create_prompt(
            decompiled_input=decompiled_input
        ),
        "edit_with_ghidra": edit_create_prompt(
            decompiled_input=decompiled_input, 
            ghidra_input=input_data
        ),
        "edit_asm": edit_create_prompt(
            decompiled_input=decompiled_input, 
            ghidra_input=input_data, 
            reference_asm=reference_asm, 
            decompile_asm=decompile_asm, 
            opt_level=opt_level
        ),
        "edit_asm_compiler_errors": edit_create_prompt(
            decompiled_input=decompiled_input, 
            ghidra_input=input_data, 
            reference_asm=reference_asm, 
            decompile_asm=decompile_asm, 
            opt_level=opt_level, 
            compiler_errors=compilation_errors
        ),
        "edit_asm_c_dist": edit_create_prompt(
            decompiled_input=decompiled_input, 
            ghidra_input=input_data, 
            reference_asm=reference_asm, 
            decompile_asm=decompile_asm, 
            opt_level=opt_level, 
            c_dist=c_dist
        ), 

    }
    
    
def generate_c_dist_prompt_variants(
    ghidra_input, 
    decompiled_input, 
    reference_asm, 
    decompiled_asm, 
    opt_level, 
):
    return {
        "ghidra_and_decompiled": c_dist_prompt(
            ghidra_input=ghidra_input, 
            decompiled_input=decompiled_input, 
            reference_asm=reference_asm, 
            decompiled_asm=decompiled_asm, 
            opt_level=opt_level, 
        ), 
        "ghidra_and_decompiled_asm_diff": c_dist_prompt(
            ghidra_input=ghidra_input, 
            decompiled_input=decompiled_input, 
            reference_asm=reference_asm, 
            decompiled_asm=decompiled_asm, 
            opt_level=opt_level, 
        )
    }
    
def generate_asm_diff_prompt_variants(
    reference_asm, 
    decompiled_asm, 
    ghidra_input, 
    decompiled_input, 
    split=None,
):
    return {
        "raw_asm": asm_diff_prompt(
            reference_asm=reference_asm, 
            decompiled_asm=decompiled_asm, 
            use_diff=False, 
            split=split,
        ), 
        "asm_diff": asm_diff_prompt(
            reference_asm=reference_asm, 
            decompiled_asm=decompiled_asm, 
            use_diff=True,
            split=split,
        ),
        "asm_diff_with_ghidra": asm_diff_prompt(
            reference_asm=reference_asm, 
            decompiled_asm=decompiled_asm, 
            ghidra_input=ghidra_input, 
            decompiled_input=decompiled_input, 
            use_diff=True,
            split=split,
        )
    }

def process_row(row: dict, config: Config) -> dict:
    """Process a single row of the input data"""
    logger = logging.getLogger(__name__)
   
    prompt_only_output_dict = {
        "decompile": [], 
        "basic_edit": [], 
        "edit_with_ghidra": [], 
        "edit_asm": [], 
        "edit_asm_compiler_errors": [], 
        "edit_asm_c_dist": [],  
    }
    prompt_completion_output_dict = {
        "decompile": [], 
        "basic_edit": [], 
        "edit_with_ghidra": [], 
        "edit_asm": [], 
        "edit_asm_compiler_errors": [], 
        "edit_asm_c_dist": [],  
        "edit_with_ghidra_goal_condition_label": [],
        "goal_conditioned_decompile": [],
    }
    preference_output_dict = {
        "decompile": [], 
        "basic_edit": [], 
        "edit_with_ghidra": [], 
        "edit_asm": [], 
        "edit_asm_compiler_errors": [], 
        "edit_asm_c_dist": [],  
    }
    
    c_dist_output_dict = {
        "ghidra_and_decompiled": [],
        "ghidra_and_decompiled_asm_diff": [],
    }
    
    asm_diff_output_dict = {
        "raw_asm": [],
        "asm_diff": [],
        "asm_diff_with_ghidra": [],
    }
    
    asm_diff_only = config.asm_diff_only
    
    optimization_level = row["optimization_level"]
    input_column = row["input_column_name"]
    
    # calculate rewards for generations 
    generations = row.get(config.generations_column, [])
    if isinstance(generations, str):
        generations = [generations]
    if not isinstance(generations, list):
        logger.warning(f"Row has invalid generations in column {config.generations_column}")
        return prompt_only_output_dict, prompt_completion_output_dict, preference_output_dict
    
    results = row.get(config.results_column, {})
    generation_rewards = []
    for i, generation in enumerate(generations):
        if generation is None:
            continue
        result_i = None
        # handle int and str indices 
        if isinstance(results, dict):
            result_i = results.get(str(i))
            if result_i is None:
                result_i = results.get(i)
        elif isinstance(results, list):
            if i < len(results):
                result_i = results[i]
        if result_i is None or not isinstance(result_i, dict):
            logging.warning(f"No result found for generation {i}")
            continue
            # raise ValueError(f"No result found for generation {i}")
        try:
            reward = reward_func(
                result_i,
                compilation_weight=config.compilation_weight,
                io_percentage_weight=config.io_percentage_weight,
                io_correct_weight=config.io_correct_weight,
                asm_weight=config.asm_weight,
                c_weight=config.c_weight,
                logspace=config.logspace,
            )
            goal_condition_label = assign_goal_condition_label(result_i, is_reference=False)
        except Exception as e:
            raise ValueError(f"Failed to compute reward for generation {i}: {e}")
        # generation_rewards.append((generation, reward))
        
        decompiled_output = result_i.get("decompiled_output", {}).get(config.decompiled_data_type)
        if config.aug_asm_pairs and decompiled_output is None:
            logger.debug(f"Decompiled output is None for decompiled_data_type={config.decompiled_data_type}, skipping aug_asm_pairs for this generation")
            # decompiled_output = None


        generation_rewards.append({
            "generation": generation,
            "reward": reward,
            "goal_condition_label": goal_condition_label, 
            "reference_func_asm": nan_to_empty_str(row.get(config.ref_asm_column)),
            "generated_func_asm": nan_to_empty_str(result_i.get(config.generation_asm_field)),
            "asm_dist": result_i.get("asm_dist"),
            "compilation_failed": result_i.get("compilation_failed"),
            # "decompiled_func": result_i.get("decompiled_func"),
            "compilation_errors": extract_compilation_error(result_i.get("compilation_errors")),
            "runtime_errors": result_i.get("runtime_errors"),
            "run_failed": result_i.get("run_failed"),
            "io_percentage": result_i.get("io_percentage"),
            "io_correct": result_i.get("io_correct"),
            "c_dist": result_i.get("c_dist", 1.0),
            "decompiled_output": decompiled_output 
        })
        
    if any(v == None for v in generation_rewards):
        raise ValueError(f"Generation rewards are missing some values: {generation_rewards}, the results dict is: {results}")
        
    # deduplicate 
    # generation_rewards = list(set(generation_rewards))
    seen_generation_rewards = set()
    deduplicated_generation_rewards = []
    for gen_reward_dict in generation_rewards:
        if gen_reward_dict["generation"] not in seen_generation_rewards:
            seen_generation_rewards.add(gen_reward_dict["generation"])
            deduplicated_generation_rewards.append(gen_reward_dict)
    generation_rewards = deduplicated_generation_rewards
        
    # sort by reward 
    generation_rewards.sort(key=lambda x: x["reward"], reverse=False)
    
    # 1. Decompile 
    # input_data = extract_input_data(row, input_column)
    input_data, header = extract_input_data_and_header(row, input_column)
    if not input_data:
        raise ValueError(f"No input data found for row {row}, value at input column {row[config.input_column]}")
    target_data = row[config.target_column]
    if not input_data:
        raise ValueError(f"No input data found for row {row}")
    
    if not asm_diff_only:
        ## Prompt-Only 
        
        prompt_only_output_dict["decompile"] = [{"prompt": decomp_create_prompt(input_data, "decompiled_source")}]
        
        ## Prompt-Completion 
        prompt = decomp_header_source_prompt(header, input_data) 
        _data_type = row["split"]
        deps_col = "synth_deps" if _data_type == "synthetic" else "real_deps"
        deps = row[deps_col]
        
        deps_first_target = build_header_source_target(deps, target_data, "deps_first", remove_redundant_deps=True)
        
        prompt_completion_output_dict["decompile"] = [{  
            # "prompt": decomp_create_prompt(input_data, "decompiled_source"),
            "prompt": prompt,
            "completion": deps_first_target,
            "completion_reward": 1.0,  # Ground truth gets perfect reward
        }]
        
        ## Goal-conditioned decompile prompt-completion
        ## Loop over all generations and their goal condition labels
        ## First, add the target generation with perfect goal condition
        goal_conditioned_generation_rewards = deepcopy(generation_rewards)
        goal_conditioned_generation_rewards.insert(0, {
            "generation": target_data,
            "reward": 1.0,
            "is_reference": True,
            "goal_condition_label": "Exact Bytewise Match, Fully Idiomatic",
            "asm_dist": 0,
            "io_percentage": 100.0,
            "io_correct": True,
            "c_dist": 0.0,
        })
        
        for gen_reward_dict in goal_conditioned_generation_rewards:
            generation = gen_reward_dict["generation"]
            goal_condition_label = gen_reward_dict["goal_condition_label"]
            reward = gen_reward_dict["reward"]
            
            
            goal_conditioned_prompt = decomp_header_source_prompt(header, input_data, goal_condition_label=goal_condition_label)
            deps_first_target = build_header_source_target(deps, generation, "deps_first", remove_redundant_deps=True)
            
            prompt_completion_output_dict["goal_conditioned_decompile"].append({
                "prompt": goal_conditioned_prompt,
                "completion": deps_first_target,
                "completion_reward": reward,
                "goal_condition_label": goal_condition_label,
                "io_percentage": gen_reward_dict.get("io_percentage"),
                "io_correct": gen_reward_dict.get("io_correct"),
                "asm_dist": gen_reward_dict.get("asm_dist"),
                "c_dist": gen_reward_dict.get("c_dist"),
            }) 
        
    
        
        ## Preference 
        ## make all pairs 
        decompile_preference_pairs = [] 
        decompile_pref_prompt = decomp_header_source_prompt(header, input_data)
        for i in range(len(generation_rewards)):
            for j in range(i+1, len(generation_rewards)):
                item_i = generation_rewards[i]
                item_j = generation_rewards[j]
                generation_i, reward_i = item_i["generation"], item_i["reward"]
                generation_j, reward_j = item_j["generation"], item_j["reward"]
                if reward_i != reward_j and reward_i < reward_j:
                    # Add deps to chosen/rejected targets
                    chosen_with_deps = build_header_source_target(deps, generation_j, "deps_first", remove_redundant_deps=True)
                    rejected_with_deps = build_header_source_target(deps, generation_i, "deps_first", remove_redundant_deps=True)
                    decompile_preference_pairs.append({
                        "prompt": decompile_pref_prompt,
                        "chosen": chosen_with_deps, 
                        "rejected": rejected_with_deps,
                        "chosen_reward": reward_j,
                        "rejected_reward": reward_i,
                        "reward_difference": reward_j - reward_i,
                    })
                if len(decompile_preference_pairs) >= config.n_decompile_preference_pairs_generations:
                    break
                
        if len(decompile_preference_pairs) < config.n_decompile_preference_pairs_generations:
            logger.debug(
                f"Fewer decompile preference pairs than desired; {len(decompile_preference_pairs)} < {config.n_decompile_preference_pairs_generations}"
            )
        random.shuffle(decompile_preference_pairs)
        decompile_preference_pairs = decompile_preference_pairs[:config.n_decompile_preference_pairs_generations]
        
        _shuffled_generation_rewards = deepcopy(generation_rewards)
        random.shuffle(_shuffled_generation_rewards)
        for i in range(min(config.n_decompile_preference_pairs_with_target, len(_shuffled_generation_rewards))):
            generation_i = _shuffled_generation_rewards[i]["generation"]
            reward_i = _shuffled_generation_rewards[i]["reward"]
            # Target data is assumed to have the highest possible reward (1.0 or max reward)
            target_reward = 1.0  # Assuming perfect reward for ground truth
            # Add deps to rejected target (chosen is already deps_first_target)
            rejected_with_deps = build_header_source_target(deps, generation_i, "deps_first", remove_redundant_deps=True)
            decompile_preference_pairs.append({
                "prompt": decompile_pref_prompt, 
                "chosen": deps_first_target,  # Already has deps from earlier
                "rejected": rejected_with_deps,
                "chosen_reward": target_reward,
                "rejected_reward": reward_i,
                "reward_difference": target_reward - reward_i,
            })
        # decompile_output_dict["preference"] = decompile_preference_pairs
        preference_output_dict["decompile"] = decompile_preference_pairs
        
    # 2. Edit 
    
    shuffled_generation_rewards = deepcopy(generation_rewards)
    random.shuffle(shuffled_generation_rewards)
    # use min-incorrect + remainder logic  
    
    ## Prompt-Only and Prompt-Completion
    
    ## Here is some extra logic to try to up-weigh the number of incorrect prompts in the dataset
    ## Often in the training set, we have many correct generations because we're doing this all on the training set
    correct_shuffled_generation_rewards = [item for item in shuffled_generation_rewards if item["io_correct"]]
    incorrect_shuffled_generation_rewards = [item for item in shuffled_generation_rewards if not item["io_correct"]]
    len_correct = len(correct_shuffled_generation_rewards)
    len_incorrect = len(incorrect_shuffled_generation_rewards)
    total_len = len_correct + len_incorrect
    if len_incorrect < (config.n_edit_prompts_incorrect_ratio * total_len):
        new_total = math.ceil(len_incorrect / config.n_edit_prompts_incorrect_ratio)
        n_correct = new_total - len_incorrect
        correct_shuffled_generation_rewards = correct_shuffled_generation_rewards[:n_correct]
        shuffled_generation_rewards = correct_shuffled_generation_rewards + incorrect_shuffled_generation_rewards    
    
    n_prompts = min(config.n_edit_prompts, len(shuffled_generation_rewards))
    # edit_output_dict["prompt_only"] = [{"prompt": shuffled_generation_rewards[i]["generation"]} for i in range(n_prompts)]
    # prompt_only_generation_rewards = shuffled_generation_rewards[:n_prompts]
    # import pdb; pdb.set_trace()
    # generations = [item["generation"] for item in shuffled_generation_rewards]
    # print(f"Generations: {generations}")
    
    # Build header_source for edit prompts
    edit_header_source = decomp_header_source_prompt(
        decompiled_header=header,
        decompiled_source=input_data,
    )
    
    for i in range(n_prompts):
        if not asm_diff_only:
            # Clean the decompiled input
            cleaned_edit_input = clean_redundant_deps(shuffled_generation_rewards[i]["generation"])
            
            prompt_variants = create_all_edit_prompt_variants(
                decompiled_input=cleaned_edit_input,
                input_data=edit_header_source,  # Use header_source instead of raw input_data
                reference_asm=shuffled_generation_rewards[i]["reference_func_asm"],
                decompile_asm=shuffled_generation_rewards[i]["generated_func_asm"],
                opt_level=optimization_level,
                goal_condition_label=shuffled_generation_rewards[i]["goal_condition_label"],
            )
            
            for prompt_name, prompt in prompt_variants.items():
                prompt_only_output_dict[prompt_name].append({
                    "prompt": prompt
                })
                prompt_completion_output_dict[prompt_name].append({
                    "prompt": prompt,
                    "completion": deps_first_target,  # Use deps_first_target instead of raw target_data
                    "completion_reward": 1.0,  # Ground truth gets perfect reward
                    "base_generation_reward": shuffled_generation_rewards[i]["reward"],  # Reward of the base generation being edited
                    "io_percentage": shuffled_generation_rewards[i]["io_percentage"],
                    "io_correct": shuffled_generation_rewards[i]["io_correct"],
                    "asm_dist": shuffled_generation_rewards[i]["asm_dist"],
                    "c_dist": shuffled_generation_rewards[i]["c_dist"],
                    "base_generation_goal_condition_label": shuffled_generation_rewards[i]["goal_condition_label"],
                })    
            
            c_dist_variants = generate_c_dist_prompt_variants(
                ghidra_input=input_data, 
                decompiled_input=shuffled_generation_rewards[i]["generation"], 
                reference_asm=shuffled_generation_rewards[i]["reference_func_asm"], 
                decompiled_asm=shuffled_generation_rewards[i]["generated_func_asm"], 
                opt_level=optimization_level,
            )
            
            for prompt_name, prompt in c_dist_variants.items():
                c_dist_output_dict[prompt_name].append({
                    "text": prompt, 
                    "target": shuffled_generation_rewards[i]["c_dist"]
                })
                
       
            
        if (shuffled_generation_rewards[i]["asm_dist"] != 0.0 and 
            isinstance(shuffled_generation_rewards[i]["generated_func_asm"], str) and shuffled_generation_rewards[i]["generated_func_asm"] and
            isinstance(shuffled_generation_rewards[i]["reference_func_asm"], str) and shuffled_generation_rewards[i]["reference_func_asm"]): 
            
            asm_diff_variants = generate_asm_diff_prompt_variants(
                reference_asm=shuffled_generation_rewards[i]["reference_func_asm"], 
                decompiled_asm=shuffled_generation_rewards[i]["generated_func_asm"], 
                ghidra_input=input_data, 
                decompiled_input=shuffled_generation_rewards[i]["generation"], 
                split=row["split"],
            )
            for prompt_name, prompt in asm_diff_variants.items():
                asm_diff_output_dict[prompt_name].append({
                    "text": prompt,
                    "target": shuffled_generation_rewards[i]["io_percentage"]
                })
                
     ## 
    descending_generation_rewards = deepcopy(shuffled_generation_rewards)
    descending_generation_rewards.sort(key=lambda x: x["reward"], reverse=True)
    descending_generation_rewards.insert(0, {
        "generation": target_data,
        "reward": 1.0,
        "is_reference": True, 
        "goal_condition_label": "Exact Bytewise Match, Fully Idiomatic", 
        "asm_dist": 0, 
        "io_percentage": 100.0, 
    })
    for i, target_generation_rewards_dict in enumerate(descending_generation_rewards[:-1]):
        # randomly sample a potentially worse generation to pair with
        input_generation_rewards_dict = random.choice(descending_generation_rewards[i+1:])
        
        header_source = decomp_header_source_prompt(
            decompiled_header=header,
            decompiled_source=input_data,
        )
        
        generation_to_edit = input_generation_rewards_dict["generation"]
        cleaned_generation_to_edit = clean_redundant_deps(generation_to_edit)
        goal_condition_label = target_generation_rewards_dict["goal_condition_label"]
        
        
        edit_prompt = edit_create_prompt(
            decompiled_input = cleaned_generation_to_edit,
            ghidra_input = header_source,
            opt_level = optimization_level,
            goal_condition_label = goal_condition_label,
        )
        
        target_generation = target_generation_rewards_dict["generation"]
        target_generation_with_deps = build_header_source_target(deps, target_generation, "deps_first", remove_redundant_deps=True)
        
        # goal_condition_edit_prompt = edit_create_prompt(
        #     decompiled_input = input_generation_rewards_dict["generation"], 
        #     ghidra_input = input_data, 
        #     opt_level = optimization_level, 
        #     goal_condition_label = target_generation_rewards_dict["goal_condition_label"],
        # )
        #  "prompt": prompt,
        #             "completion": target_data,
        #             "completion_reward": 1.0,  # Ground truth gets perfect reward
        #             "base_generation_reward": shuffled_generation_rewards[i]["reward"],  # Reward of the base generation being edited
        #             "io_percentage": shuffled_generation_rewards[i]["io_percentage"],
        #             "io_correct": shuffled_generation_rewards[i]["io_correct"],
        #             "asm_dist": shuffled_generation_rewards[i]["asm_dist"],
        #             "c_dist": shuffled_generation_rewards[i]["c_dist"],
        #             "base_generation_goal_condition_label": shuffled_generation_rewards[i]["goal_condition_label"],
        
        
        prompt_completion_output_dict["edit_with_ghidra_goal_condition_label"].append({
            "prompt": edit_prompt, 
            "completion": target_generation_with_deps, 
            "is_reference": target_generation_rewards_dict.get("is_reference", False), 
            "completion_reward": target_generation_rewards_dict["reward"], 
            "base_reward": input_generation_rewards_dict["reward"], 
            "base_generation_goal_condition_label": input_generation_rewards_dict["goal_condition_label"],
            "completion_goal_condition_label": target_generation_rewards_dict["goal_condition_label"], 
            "input_io_percentage": input_generation_rewards_dict["io_percentage"], 
            
        })
                
    if config.corrupt_asm_pairs: 
        correct_generation_rewards = [item for item in generation_rewards if item["io_correct"] and isinstance(item["generated_func_asm"], str) and item["generated_func_asm"] and isinstance(item["reference_func_asm"], str) and item["reference_func_asm"]]
        n_pairs_swap = math.floor(config.corrupt_swap_ratio * len(correct_generation_rewards))
        n_pairs_delete = math.floor(config.corrupt_delete_ratio * len(correct_generation_rewards))
        pairs_swap = random.sample(correct_generation_rewards, n_pairs_swap)
        pairs_delete = random.sample(correct_generation_rewards, n_pairs_delete)
        new_examples = []
        for item in pairs_swap:
            asm_j = item["generated_func_asm"]
            n_lines_swap = random.randint(config.corrupt_min_lines_swap, config.corrupt_max_lines_swap)
            n_lines_swap = min(n_lines_swap, len(asm_j.split('\n')) - 1)
            new_asm_j = asm_swap_lines(asm_j, n_lines_swap)
            if asm_j == new_asm_j:
                continue
            new_examples.append({
                "reference_func_asm": item["reference_func_asm"],
                "generated_func_asm": new_asm_j,
                "generation": item["generation"],
                "io_percentage": 0.0,
            })
        for item in pairs_delete:
            asm_j = item["generated_func_asm"]
            n_lines_delete = random.randint(config.corrupt_min_lines_delete, config.corrupt_max_lines_delete)
            n_lines_delete = min(n_lines_delete, len(asm_j.split('\n')))
            new_asm_j = asm_delete_lines(asm_j, n_lines_delete)
            if asm_j == new_asm_j:
                continue
            new_examples.append({
                "reference_func_asm": item["reference_func_asm"],
                "generated_func_asm": new_asm_j,
                "generation": item["generation"],
                "io_percentage": 0.0,
            })
        for new_example in new_examples:
            asm_diff_variants = generate_asm_diff_prompt_variants(
                reference_asm=new_example["reference_func_asm"],
                decompiled_asm=new_example["generated_func_asm"],
                ghidra_input=input_data,
                decompiled_input=new_example["generation"],
                split=row["split"],
            )
            for prompt_name, prompt in asm_diff_variants.items():
                asm_diff_output_dict[prompt_name].append({
                    "text": prompt,
                    "target": new_example["io_percentage"],
                })
                
    ## Augment Assembly Pairs Using Decompiled Outputs 
    ## Instead of making asm pairs for equivalence between ref and gen, we do it between generations 
    ## by dynamically checking the decompiled outputs for equivalence 
    equiv_pairs = []
    inequiv_pairs = []
    if config.aug_asm_pairs: 
        for i in range(len(generation_rewards)):
            for j in range(i+1, len(generation_rewards)):
                item_i = generation_rewards[i]
                item_j = generation_rewards[j]
                if item_i["runtime_errors"] and item_j["runtime_errors"]: # both have runtime errors, skip
                    logging.debug(f"Both generations have runtime errors, skipping")
                    continue
                asm_i = item_i["generated_func_asm"]
                asm_j = item_j["generated_func_asm"]
                gen_i = item_i["generation"]
                gen_j = item_j["generation"]
                if not isinstance(asm_i, str) or not isinstance(asm_j, str) or not asm_i or not asm_j or asm_i == asm_j:
                    continue
                decompiled_output_i = item_i.get("decompiled_output")
                decompiled_output_j = item_j.get("decompiled_output")
                # Skip if either decompiled output is missing or not a dict
                if not isinstance(decompiled_output_i, dict) or not isinstance(decompiled_output_j, dict):
                    continue
                combined_keys = set(decompiled_output_i.keys()) | set(decompiled_output_j.keys())
                correct = 0; total = len(combined_keys); 
                if total == 0:
                    # No keys to compare, skip this pair
                    continue
                for key in combined_keys:
                    if key not in decompiled_output_i or key not in decompiled_output_j:
                        continue
                    if diff_io(decompiled_output_i[key], decompiled_output_j[key]):
                        correct += 1
                percentage = (correct / (total)) * 100.0 
                if random.random() < 0.5:
                    tup = (asm_i, asm_j, gen_i, gen_j, percentage) 
                else: 
                    tup = (asm_j, asm_i, gen_j, gen_i, percentage) 
                if percentage == 100.0:
                    equiv_pairs.append(tup)
                else:
                    inequiv_pairs.append(tup)
        random.shuffle(equiv_pairs)
        random.shuffle(inequiv_pairs)
        total_pairs = len(equiv_pairs) + len(inequiv_pairs)
        
        if config.corrupt_asm_pairs: 
            n_pairs_delete = math.floor(config.corrupt_delete_ratio * total_pairs) 
            n_pairs_swap = math.floor(config.corrupt_swap_ratio * total_pairs) 
            pairs_delete = equiv_pairs[:n_pairs_delete]
            pairs_swap = equiv_pairs[n_pairs_delete:n_pairs_delete+n_pairs_swap]
            for pair in pairs_delete:
                asm_i, asm_j, gen_i, gen_j, percentage = pair
                n_lines_delete = random.randint(config.corrupt_min_lines_delete, config.corrupt_max_lines_delete)
                n_lines_delete = min(n_lines_delete, len(asm_j.split('\n')))
                new_asm_j = asm_delete_lines(asm_j, n_lines_delete)
                if asm_j == new_asm_j:
                    continue
                inequiv_pairs.append((asm_i, new_asm_j, gen_i, gen_j, 0.0)) 
            for pair in pairs_swap:
                asm_i, asm_j, gen_i, gen_j, percentage = pair
                n_lines_swap = random.randint(config.corrupt_min_lines_swap, config.corrupt_max_lines_swap)
                n_lines_swap = min(n_lines_swap, len(asm_j.split('\n')) - 1)
                new_asm_j = asm_swap_lines(asm_j, n_lines_swap)
                if asm_j == new_asm_j:
                    continue
                inequiv_pairs.append((asm_i, new_asm_j, gen_i, gen_j, 0.0)) 
                
            random.shuffle(inequiv_pairs)
            total_pairs = len(equiv_pairs) + len(inequiv_pairs)    
        
        if total_pairs > 0:
            if len(equiv_pairs) / total_pairs > config.asm_imbalance_ratio:
                equiv_pairs = equiv_pairs[:math.floor(config.asm_imbalance_ratio * total_pairs)]
            if len(inequiv_pairs) / total_pairs > config.asm_imbalance_ratio:
                inequiv_pairs = inequiv_pairs[:math.floor(config.asm_imbalance_ratio * total_pairs)]
            asm_pairs = equiv_pairs + inequiv_pairs
            if config.max_aug_asm_pairs is not None and len(asm_pairs) > config.max_aug_asm_pairs:
                asm_pairs = asm_pairs[:config.max_aug_asm_pairs]
            random.shuffle(asm_pairs)
            for asm_i, asm_j, gen_i, gen_j, percentage in asm_pairs:
                asm_diff_variants = generate_asm_diff_prompt_variants(
                    reference_asm=asm_i,
                    decompiled_asm=asm_j,
                    ghidra_input=gen_i, 
                    decompiled_input=gen_j,
                    split=row["split"],
                )
                for prompt_name, prompt in asm_diff_variants.items():
                    asm_diff_output_dict[prompt_name].append({
                        "text": prompt,
                        "target": percentage,
                    })
                    
            # logger.info(f"Added {len(asm_pairs)} asm pairs to asm_diff_output_dict from {len(generation_rewards)} generations")
                
    ## Preference 
    if not asm_diff_only:
        ## first make all permutations with 3 elements 
        edit_preference_base_pairs = []
        all_permutations = list(permutations(generation_rewards, 3))
        random.shuffle(all_permutations)
        
        incorrect_permutations = [permutation for permutation in all_permutations if not permutation[0]["io_correct"]]
        correct_permutations = [permutation for permutation in all_permutations if permutation[0]["io_correct"]]
        len_incorrect = len(incorrect_permutations)
        len_correct = len(correct_permutations)
        total_len = len_incorrect + len_correct
        # if len_incorrect < config.n_edit_preference_pairs_incorrect_ratio * len_correct:
        #     n_incorrect = int(config.n_edit_preference_pairs_incorrect_ratio * len_correct) - len_incorrect
        #     all_permutations = correct_permutations + incorrect_permutations[:n_incorrect]
        if len_incorrect < (config.n_edit_preference_pairs_incorrect_ratio * total_len):
            new_total = math.ceil(len_incorrect / config.n_edit_preference_pairs_incorrect_ratio)
            n_correct = new_total - len_incorrect
            correct_permutations = correct_permutations[:n_correct]
            all_permutations = correct_permutations + incorrect_permutations
        
        for permutation in all_permutations:
            item_i, item_j, item_k = permutation[0], permutation[1], permutation[2]
            generation_i, reward_i = item_i["generation"], item_i["reward"]
            generation_j, reward_j = item_j["generation"], item_j["reward"]
            generation_k, reward_k = item_k["generation"], item_k["reward"]
            if (reward_i < reward_k and reward_j < reward_k): 
                ## Logic is that the prompt is improved from i to k 
                ## and that j is rejected vs. k 
                edit_preference_base_pairs.append({
                    "base_generation_dict": item_i,
                    "chosen": generation_k, 
                    "rejected": generation_j,
                    "chosen_reward": reward_k,
                    "rejected_reward": reward_j,
                    "base_reward": reward_i,
                    "reward_difference": reward_k - reward_j,
                })
            if len(edit_preference_base_pairs) >= config.n_edit_preference_pairs_generations:
                break 
            
        all_permutations = list(permutations(generation_rewards, 2))
        incorrect_permutations = [permutation for permutation in all_permutations if not permutation[0]["io_correct"]]
        correct_permutations = [permutation for permutation in all_permutations if permutation[0]["io_correct"]]
        len_incorrect = len(incorrect_permutations)
        len_correct = len(correct_permutations)
        total_len = len_incorrect + len_correct
        if len_incorrect < (config.n_edit_preference_pairs_incorrect_ratio * total_len):
            new_total = math.ceil(len_incorrect / config.n_edit_preference_pairs_incorrect_ratio)
            n_correct = new_total - len_incorrect
            correct_permutations = correct_permutations[:n_correct]
            all_permutations = correct_permutations + incorrect_permutations
        
        random.shuffle(all_permutations)
        
        for permutation in all_permutations:
            item_i, item_j = permutation[0], permutation[1]
            generation_i, reward_i = item_i["generation"], item_i["reward"]
            generation_j, reward_j = item_j["generation"], item_j["reward"]
            if reward_i < reward_j and generation_j != target_data:
                target_reward = 1.0  # Ground truth gets perfect reward
                edit_preference_base_pairs.append({
                    "base_generation_dict": item_i, 
                    "chosen": target_data, 
                    "rejected": generation_j,
                    "chosen_reward": target_reward,
                    "rejected_reward": reward_j,
                    "base_reward": reward_i,
                    "reward_difference": target_reward - reward_j,
                })
            if len(edit_preference_base_pairs) >= config.n_edit_preference_pairs_with_target:
                break 
            
        # Build header_source for edit preference prompts
        edit_pref_header_source = decomp_header_source_prompt(
            decompiled_header=header,
            decompiled_source=input_data,
        )
        
        for edit_preference_base_pair in edit_preference_base_pairs:
            # Clean the decompiled input (the generation being edited)
            cleaned_decompiled_input = clean_redundant_deps(edit_preference_base_pair["base_generation_dict"]["generation"])
            
            prompt_variants = create_all_edit_prompt_variants(
                decompiled_input=cleaned_decompiled_input,
                input_data=edit_pref_header_source,  # Use header_source instead of raw input_data
                reference_asm=edit_preference_base_pair["base_generation_dict"]["reference_func_asm"],
                decompile_asm=edit_preference_base_pair["base_generation_dict"]["generated_func_asm"],
                opt_level=optimization_level,
            )
            
            # Add deps to chosen/rejected targets
            chosen_with_deps = build_header_source_target(deps, edit_preference_base_pair["chosen"], "deps_first", remove_redundant_deps=True)
            rejected_with_deps = build_header_source_target(deps, edit_preference_base_pair["rejected"], "deps_first", remove_redundant_deps=True)
            
            for prompt_name, prompt in prompt_variants.items():
                preference_output_dict[prompt_name].append({
                    "prompt": prompt,
                    "chosen": chosen_with_deps,
                    "rejected": rejected_with_deps,
                    "chosen_reward": edit_preference_base_pair["chosen_reward"],
                    "rejected_reward": edit_preference_base_pair["rejected_reward"],
                    "base_reward": edit_preference_base_pair["base_reward"],
                    "reward_difference": edit_preference_base_pair["reward_difference"],
                })
    
    
    return prompt_only_output_dict, prompt_completion_output_dict, preference_output_dict, c_dist_output_dict, asm_diff_output_dict


def main(config: Config):
    """Main function to create training pairs"""
    logger = setup_logging(config.debug)
    logger.info(f"Creating training pairs for {config.input_jsonl}")
    
    # create output directory 
    os.makedirs(config.output_directory, exist_ok=True)
    
    input_files = config.get_input_files()
    optimization_levels = config.get_optimization_levels()
    input_columns = config.get_input_columns()
    splits = config.get_splits()
    
    # Initialize global results dictionary
    all_dfs = {}
    if not config.asm_diff_only:
        for k in ["prompt_only", "prompt_completion", "preference"]: 
            all_dfs[k] = {}
            for split in ["decompile", "basic_edit", "edit_with_ghidra", "edit_asm", "edit_asm_compiler_errors", "edit_asm_c_dist"]: 
                all_dfs[k][split] = []
            if k == "prompt_completion": 
                all_dfs[k]["edit_with_ghidra_goal_condition_label"] = []
                all_dfs[k]["goal_conditioned_decompile"] = []
                
        all_dfs["c_dist"] = {}
        for split in ["ghidra_and_decompiled", "ghidra_and_decompiled_asm_diff"]:
            all_dfs["c_dist"][split] = []
    
    all_dfs["asm_diff"] = {}
    for split in ["raw_asm", "asm_diff", "asm_diff_with_ghidra"]:
        all_dfs["asm_diff"][split] = []
    
    # Outer loop: process each input file separately
    load_args = list(zip(input_files, optimization_levels, input_columns, splits))
    total_rows_processed = 0
    
    for file_idx, (input_file, optimization_level, input_column, split) in enumerate(load_args):
        logger.info(f"Processing file {file_idx + 1}/{len(load_args)}: {input_file}")
        
        # Load single dataframe
        logger.info(f"Loading {input_file}...")
        df = pd.read_json(input_file, lines=True)
        df["optimization_level"] = optimization_level
        df["input_column_name"] = input_column
        df["split"] = split
        logger.info(f"Loaded {input_file} with {len(df)} rows")
        
        # Filter rows
        df = df[df[config.results_column] != {}]
        logger.info(f"Rows after filtering: {len(df)}")
        
        if len(df) == 0:
            logger.warning(f"No valid rows in {input_file}, skipping...")
            continue
        
        # Convert to list of dicts
        rows = df.to_dict(orient="records")
        del df  # Free memory immediately
        
        # Apply start_from and limit if this is the first file
        if file_idx == 0 and config.start_from:
            rows = rows[config.start_from:]
        if config.limit and total_rows_processed + len(rows) > config.limit:
            rows = rows[:config.limit - total_rows_processed]
        
        if len(rows) == 0:
            logger.info(f"No rows to process for {input_file} after applying limits")
            continue
            
        logger.info(f"Processing {len(rows)} rows from {input_file}...")
        
        # Inner loop: process rows in parallel
        with tqdm_joblib(tqdm(total=len(rows), desc=f"Processing {input_file}", file=sys.stderr)) as pbar:
            results = Parallel(n_jobs=config.n_jobs, prefer="processes")(
                delayed(process_row)(row, config) for row in rows
            )
        
        del rows  # Free memory
        total_rows_processed += len(results)
        
        # Collect results from this dataframe
        for prompt_only_output_dict, prompt_completion_output_dict, preference_output_dict, c_dist_output_dict, asm_diff_output_dict in results:
            if not config.asm_diff_only:
                for split in ["decompile", "basic_edit", "edit_with_ghidra", "edit_asm", "edit_asm_compiler_errors", "edit_asm_c_dist"]: 
                    all_dfs["prompt_only"][split].extend(prompt_only_output_dict[split])
                    all_dfs["prompt_completion"][split].extend(prompt_completion_output_dict[split])
                    all_dfs["preference"][split].extend(preference_output_dict[split])
                all_dfs["prompt_completion"]["edit_with_ghidra_goal_condition_label"].extend(prompt_completion_output_dict["edit_with_ghidra_goal_condition_label"])
                all_dfs["prompt_completion"]["goal_conditioned_decompile"].extend(prompt_completion_output_dict["goal_conditioned_decompile"])
                for split in ["ghidra_and_decompiled", "ghidra_and_decompiled_asm_diff"]:
                    all_dfs["c_dist"][split].extend(c_dist_output_dict[split])
            for split in ["raw_asm", "asm_diff", "asm_diff_with_ghidra"]:
                all_dfs["asm_diff"][split].extend(asm_diff_output_dict[split])
        
        del results  # Free memory
        logger.info(f"Completed processing {input_file}. Total rows processed so far: {total_rows_processed}")
        
        # Stop if we've reached the limit
        if config.limit and total_rows_processed >= config.limit:
            logger.info(f"Reached limit of {config.limit} rows, stopping...")
            break
    
    # Save all aggregated results
    logger.info(f"Saving results from {total_rows_processed} total processed rows...")
    
    if not config.asm_diff_only:
        for k in ["prompt_only", "prompt_completion", "preference"]:
            for split in ["decompile", "basic_edit", "edit_with_ghidra", "edit_asm", "edit_asm_compiler_errors", "edit_asm_c_dist"]:
                df = pd.DataFrame(all_dfs[k][split])
                df.to_json(os.path.join(config.output_directory, f"{split}_{k}.jsonl"), orient="records", lines=True)
                logger.info(f"Saved {split}_{k}.jsonl with {len(df)} rows")
        df = pd.DataFrame(all_dfs["prompt_completion"]["edit_with_ghidra_goal_condition_label"]) 
        df.to_json(os.path.join(config.output_directory, "edit_with_ghidra_goal_condition_label_prompt_completion.jsonl"), orient="records", lines=True)
        logger.info(f"Saved edit_with_ghidra_goal_condition_label_prompt_completion.jsonl with {len(df)} rows")
        
        df = pd.DataFrame(all_dfs["prompt_completion"]["goal_conditioned_decompile"])
        df.to_json(os.path.join(config.output_directory, "goal_conditioned_decompile_prompt_completion.jsonl"), orient="records", lines=True)
        logger.info(f"Saved goal_conditioned_decompile_prompt_completion.jsonl with {len(df)} rows")
        
        # Handle c_dist datasets separately
        for split in ["ghidra_and_decompiled", "ghidra_and_decompiled_asm_diff"]:
            df = pd.DataFrame(all_dfs["c_dist"][split])
            df.to_json(os.path.join(config.output_directory, f"c_dist_{split}.jsonl"), orient="records", lines=True)
            logger.info(f"Saved c_dist_{split}.jsonl with {len(df)} rows")
        
    for split in ["raw_asm", "asm_diff", "asm_diff_with_ghidra"]:
        df = pd.DataFrame(all_dfs["asm_diff"][split])
        df.to_json(os.path.join(config.output_directory, f"asm_diff_{split}.jsonl"), orient="records", lines=True)
        logger.info(f"Saved asm_diff_{split}.jsonl with {len(df)} rows")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    config = Config(**config_dict)
    main(config)