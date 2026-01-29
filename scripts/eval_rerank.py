import argparse
import atexit
import contextlib
import json
import os
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional
import copy
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from transformers import AutoTokenizer

from src.utils.prompt import asm_diff_prompt
from vllm import LLM

os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class SearchConfig:
    results_file: str
    verifier_model_path: str
    output_dir: str
    split: str # "synthetic" or "real"
    verifier_tokenizer_path: str = "Qwen/Qwen3-32B"
    verifier_devices: List[str] = field(default_factory=lambda: ["0", "1"])
    asm_prompt_format: str = "basic_asm_diff"
    verification_strategy: str = "vanilla"
    stop_if_equiv_asm: bool = True
    top_k: int = 8
    max_samples: int = 32
    diversity_alpha: float = 1.0
    double_sided_verification: bool = False
    limit: Optional[int] = None
    ref_asm_column: str = "reference_func_asm"
    gen_asm_field: str = "decompiled_object_disassembly"
    dist_field: str = "asm_dist"
    generations_column: str = "generations"
    

    def __post_init__(self) -> None:
        if self.asm_prompt_format not in {"basic_asm_diff", "basic_asm_no_diff"}:
            raise ValueError(
                f"Invalid asm_prompt_format '{self.asm_prompt_format}'. "
                "Expected 'basic_asm_diff' or 'basic_asm_no_diff'."
            )
        if self.verification_strategy not in {"vanilla", "heuristic_pairwise", "asm_dist"}:
            raise ValueError(
                f"Invalid verification_strategy '{self.verification_strategy}'. "
                "Expected 'vanilla' or 'heuristic_pairwise' or 'asm_dist'."
            )
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit, if provided, must be positive.")
        if not self.output_dir:
            raise ValueError("output_dir must be provided and non-empty.")
    
## reminder of the structure of the results column: a dict where each key is the index (str) and the value is the dict of results
# {'0': {'error_type': 'success',
#   'compilation_failed': False,
#   'run_failed': False,
#   'io_correct': True,
#   'io_percentage': 100.0,
#   'asm_dist': 0.0,
#   'c_dist': 0.256410256410256,
#   'reference_func_asm': '\n/tmp/decompile_a598p9yu/executable:     file format elf64-x86-64\n\n\nDisassembly of section .text:\n\n000000000001ee1d <alter>:\n   1ee1d:\tf3 0f 1e fa          \tendbr64 \n   1ee21:\t55                   \tpush   %rbp\n   1ee22:\t48 89 e5             \tmov    %rsp,%rbp\n   1ee25:\t48 89 7d f8          \tmov    %rdi,-0x8(%rbp)\n   1ee29:\t48 8b 45 f8          \tmov    -0x8(%rbp),%rax\n   1ee2d:\t48 83 c0 02          \tadd    $0x2,%rax\n   1ee31:\tc6 00 72             \tmovb   $0x72,(%rax)\n   1ee34:\t90                   \tnop\n   1ee35:\t5d                   \tpop    %rbp\n   1ee36:\tc3                   \tret    \n',
#   'generated_func_asm': '\n/tmp/decompile_4jhulrf1/executable:     file format elf64-x86-64\n\n\nDisassembly of section .text:\n\n000000000001ee1d <alter>:\n   1ee1d:\tf3 0f 1e fa          \tendbr64 \n   1ee21:\t55                   \tpush   %rbp\n   1ee22:\t48 89 e5             \tmov    %rsp,%rbp\n   1ee25:\t48 89 7d f8          \tmov    %rdi,-0x8(%rbp)\n   1ee29:\t48 8b 45 f8          \tmov    -0x8(%rbp),%rax\n   1ee2d:\t48 83 c0 02          \tadd    $0x2,%rax\n   1ee31:\tc6 00 72             \tmovb   $0x72,(%rax)\n   1ee34:\t90                   \tnop\n   1ee35:\t5d                   \tpop    %rbp\n   1ee36:\tc3                   \tret    \n',
#   'reference_func': "void alter(char *a)\n{\n *(a+2) = 'r';\n}",
#   'generated_func': " void alter(char s[]) {\n    s[2] = 'r';\n}",
#   'compilation_errors': None,
#   'runtime_errors': None},


# def make_basic_verifier_prediction(generation, result, verifier_pipe, cfg: SearchConfig):
    
#     reference_asm = result["reference_func_asm"]
#     generated_asm = result["generated_func_asm"]
    
#     if cfg.verifier_type == "classifier": 
#         raise NotImplementedError("Classifier verifier not implemented")
#     elif cfg.verifier_type == "regression":
#         verifier_score = get_basic_verifier_score(reference_asm, generated_asm, verifier_pipe)
#         return verifier_score
#     else:
#         raise ValueError(f"Invalid verifier type: {cfg.verifier_type}")
    
    
    
    
# def get_basic_verifier_row_predictions(generations, results, verifier_pipe, cfg: SearchConfig):
#     predictions = []
#     for generation, result in zip(generations, results):
#         prediction = make_basic_verifier_prediction(generation, result, verifier_pipe, cfg)
#         predictions.append(prediction)
#     return predictions


# def load_llm(cfg: SearchConfig):
#     path = cfg.verifier_model_path
#     tokenizer_path = cfg.verifier_tokenizer_path
#     if cfg.verifier_type == "classifier": 
#         llm = LLM(model=path, 
#                   tokenizer=tokenizer_path, 
#                   task="classify", 
#                   enforce_eager=True, 
#                   tensor_parallel_size=len(cfg.verifier_devices))
#         return llm
#     elif cfg.verifier_type == "regression":
#         raise NotImplementedError("Regression verifier not implemented")
#     else:
#         raise ValueError(f"Invalid verifier type: {cfg.verifier_type}")
    
class ClassifierVerifier:
    def __init__(self, cfg: SearchConfig):
        self.cfg = cfg
        self.model_path = cfg.verifier_model_path
        self.tokenizer_path = cfg.verifier_tokenizer_path
        self.devices = cfg.verifier_devices
        self.asm_prompt_format = cfg.asm_prompt_format
        assert self.asm_prompt_format in ["basic_asm_diff", "basic_asm_no_diff"], f"Invalid asm prompt format, got {self.asm_prompt_format} but expected 'basic_asm_diff' or 'basic_asm_no_diff'"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(self.devices)
        self.max_prompt_tokens = 4000
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path, trust_remote_code=True
        )
        self._devnull = open(os.devnull, "w", encoding="utf-8")
        atexit.register(self._devnull.close)
        self.llm = LLM(model=self.model_path, 
                       tokenizer=self.tokenizer_path, 
                       task="classify", 
                       enforce_eager=True, 
                       tensor_parallel_size=len(self.devices))
        
    def make_prompt(self, reference_asm, generated_asm, split=None):
        
        prompt = asm_diff_prompt(reference_asm, generated_asm, use_diff=self.asm_prompt_format == "basic_asm_diff", split=split)
        return self._truncate_prompt(prompt)

    def _truncate_prompt(self, prompt: str) -> str:
        tokenized = self.prompt_tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=False,
        )
        token_ids = tokenized["input_ids"]
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        if len(token_ids) <= self.max_prompt_tokens:
            return prompt
        truncated_ids = token_ids[: self.max_prompt_tokens]
        return self.prompt_tokenizer.decode(
            truncated_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    @contextlib.contextmanager
    def _suppress_vllm_output(self):
        with contextlib.redirect_stdout(self._devnull), contextlib.redirect_stderr(self._devnull):
            yield
            
    def predict_individual(self, reference_asm, generated_asm):
        prompt = self.make_prompt(reference_asm, generated_asm)
        with self._suppress_vllm_output():
            output = self.llm.classify(prompt)
        probs = output.outputs.probs
        positive_prob = probs[1]
        return positive_prob
    
    def predict_batch(self, reference_asm_list, generated_asm_list):
        prompts = [self.make_prompt(reference_asm, generated_asm) for reference_asm, generated_asm in zip(reference_asm_list, generated_asm_list)]
        with self._suppress_vllm_output():
            outputs = self.llm.classify(prompts)
        positive_probs = [output.outputs.probs[1] for output in outputs]
        return positive_probs
    
    def predict_pairwise_matrix(self, generated_asm_list, reverse=True): 
        prompts = [] 
        for i in range(len(generated_asm_list)):
            for j in range(i+1, len(generated_asm_list)):
                gen_i = generated_asm_list[i]
                gen_j = generated_asm_list[j]
                prompt = self.make_prompt(gen_i, gen_j)
                prompts.append((i, j, prompt))
                if reverse:
                    prompt = self.make_prompt(gen_j, gen_i)
                    prompts.append((j, i, prompt))
        
        _prompts = [prompt for _, _, prompt in prompts]
        with self._suppress_vllm_output():
            outputs = self.llm.classify(_prompts)
        probs = [output.outputs.probs[1] for output in outputs]
        mtx = np.zeros((len(generated_asm_list), len(generated_asm_list)))
        for (i, j, prompt), prob in zip(prompts, probs):
            mtx[i, j] = prob
            # if reverse was set to True, we already filled in the other triangle of the matrix
            # but if it was not set, we can fill it in by copying the values from the other triangle
            if not reverse:
                mtx[j, i] = prob 
        # fill in diagonal elements
        for i in range(len(generated_asm_list)):
            mtx[i, i] = 1.0
        return mtx
    
    
def get_row_verification_scores(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    results = row["results"]
    generations = row[cfg.generations_column]
    results = first_n_results(results, cfg.max_samples)
    generations = generations[:cfg.max_samples]
    ambiguous_results = {}
    final_results = {}
    equiv_asm = False
    ref_asm = row[cfg.ref_asm_column]
    if ref_asm is None or ref_asm == "":
        raise ValueError(f"Reference assembly is None or empty for row {row['fname']} func def is {row['func_def']}")
    for index, generation in enumerate(generations):
        # result = results[str(index)]
        result = results.get(str(index), None)
        if result is None:
            logging.warning(f"Result is None for index {index} for row {row['fname']}")
            final_results[str(index)] = {
                "is_ambiguous": False,
                "verification_score": 0.0,
                "generation": generation,
                "reference_asm": None,
                "generated_asm": None,
            }
            continue
        generated_asm = result[cfg.gen_asm_field]
        if result["compilation_failed"] or generated_asm is None or generated_asm == "":
            final_results[str(index)] = {
                "is_ambiguous": False,
                "verification_score": 0.0,
                "generation": generation,
                "reference_asm": None,
                "generated_asm": None,
            }
        elif result[cfg.dist_field] == 0.0: 
            equiv_asm = True
            final_results[str(index)] = {
                "is_ambiguous": False,
                "verification_score": 1.0,
                "generation": generation,
                "reference_asm": None,
                "generated_asm": None,
            }
        else: 
            ambiguous_results[str(index)] = {
                "reference_asm": ref_asm,
                "generated_asm": generated_asm,
                "generation": generations[index],
            }

    if cfg.stop_if_equiv_asm and equiv_asm:
        return final_results

    if not ambiguous_results:
        return final_results

    reference_asm_list = [value["reference_asm"] for value in ambiguous_results.values()]
    generated_asm_list = [value["generated_asm"] for value in ambiguous_results.values()]
    if any(reference_asm is None for reference_asm in reference_asm_list): 
        raise ValueError(f"Reference assembly is None for row {row['fname']} func def is {row['func_def']}")
    if any(generated_asm is None for generated_asm in generated_asm_list):
        raise ValueError(f"Generated assembly is None for row {row['fname']} func def is {row['func_def']}")
    probs = verifier.predict_batch(reference_asm_list, generated_asm_list)

    for (index, value), prob in zip(ambiguous_results.items(), probs):
        final_results[index] = {
            "is_ambiguous": True,
            "verification_score": prob,
            "reference_asm": value["reference_asm"],
            "generated_asm": value["generated_asm"],
            "generation": value["generation"],
        }
    
    return final_results


def get_pariwise_scores(results_dict: dict, verifier: ClassifierVerifier, cfg: SearchConfig):
    generated_asm_list = [result["generated_asm"] for result in results_dict.values()]
    mtx = verifier.predict_pairwise_matrix(generated_asm_list, reverse=cfg.double_sided_verification)
    return mtx


def first_n_results(results_dict: dict, n: int):
    keys = list(results_dict.keys())
    return {key: results_dict[key] for key in keys[:n]}



def process_row_vanilla_verification(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    # return the index with the highest verification score
    verification_scores = get_row_verification_scores(row, verifier, cfg)
    clear_results = {
        index: result
        for index, result in verification_scores.items()
        if not result["is_ambiguous"]
    }
    if clear_results:
        sorted_clear = sorted(
            clear_results.items(),
            key=lambda item: item[1]["verification_score"],
            reverse=True,
        )
        if sorted_clear[0][1]["verification_score"] == 1.0:
            return [sorted_clear[0][0]]
    
    # if no clear results, just return the top k results based on verification score
    sorted_results = sorted(
        verification_scores.items(),
        key=lambda item: item[1]["verification_score"],
        reverse=True,
    )
    return [key for key, _ in sorted_results[: cfg.top_k]]


def process_row_heuristic_pairwise_verification(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    ## get verification scores 
    verification_scores = get_row_verification_scores(row, verifier, cfg)
    clear_results = {
        index: result
        for index, result in verification_scores.items()
        if not result["is_ambiguous"]
    }
    if clear_results:
        sorted_clear = sorted(
            clear_results.items(),
            key=lambda item: item[1]["verification_score"],
            reverse=True,
        )
        if sorted_clear[0][1]["verification_score"] == 1.0:
            return [sorted_clear[0][0]]

    ambiguous_results = {
        index: result
        for index, result in verification_scores.items()
        if result["is_ambiguous"]
    }
    if not ambiguous_results:
        sorted_results = sorted(
            verification_scores.items(),
            key=lambda item: item[1]["verification_score"],
            reverse=True,
        )
        return [key for key, _ in sorted_results[: cfg.top_k]]

    sorted_ambiguous_results = sorted(
        ambiguous_results.items(),
        key=lambda item: item[1]["verification_score"],
        reverse=True,
    )
    if len(sorted_ambiguous_results) == 1:
        return [sorted_ambiguous_results[0][0]]
    # then get pairwise scores 
    generated_asm_list = [result["generated_asm"] for _, result in sorted_ambiguous_results]
    mtx = verifier.predict_pairwise_matrix(generated_asm_list, reverse=cfg.double_sided_verification)
    # then do the heuristic selection
    k = min(cfg.top_k, len(sorted_ambiguous_results))  # or however you want to set k
    alpha = cfg.diversity_alpha 
    
    selected_indices = []  # indices into sorted_ambiguous_results
    selected = []  # final selected keys
    remaining_indices = list(range(len(sorted_ambiguous_results)))
    
    for _ in range(k):
        best_score = float('-inf')
        best_idx = None
        
        for idx in remaining_indices:
            # Quality score: P(prog == ref)
            quality = sorted_ambiguous_results[idx][1]["verification_score"]
            
            # Diversity penalty: sum of similarities to already selected programs
            similarity_penalty = 0
            # alternatives: we could take the max over all the similarities 
            
            for selected_idx in selected_indices:
                # mtx[idx, selected_idx] gives P(prog_idx == prog_selected_idx)
                similarity_penalty += mtx[idx, selected_idx]
                # similarity_penalty += mtx[selected_idx, idx]
                
            # normalize the similarity penalty by the number of selected indices
            similarity_penalty /= (len(selected_indices) + 1) 
            # Marginal gain
            marginal_gain = quality - alpha * similarity_penalty
            
            if marginal_gain > best_score:
                best_score = marginal_gain
                best_idx = idx
        if best_idx is None:
            best_idx = remaining_indices[0]
        elif best_idx not in remaining_indices:
            logging.critical(f"Best index {best_idx} not in remaining indices {remaining_indices}")
            best_idx = remaining_indices[0]
        # Add best program to selected set
        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)
        selected.append(sorted_ambiguous_results[best_idx][0])  # append the original key
    
    return selected



def process_row_asm_dist_verification(row, verifier: ClassifierVerifier, cfg: SearchConfig):
    results = row["results"]
    results = first_n_results(results, cfg.max_samples)
    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1][cfg.dist_field],
        reverse=False,
    )
    return [key for key, _ in sorted_results[: cfg.top_k]] if len(sorted_results) > cfg.top_k else [key for key, _ in sorted_results]
    
    

def check_best_of_n_results(results_dict: dict, indices: list):
    is_correct = False 
    for index in indices:
        result = results_dict[index]
        if result["io_correct"]:
            is_correct = True
            break
    return is_correct


reranking_strategy_to_function = {
    "vanilla": process_row_vanilla_verification,
    "heuristic_pairwise": process_row_heuristic_pairwise_verification,
    "asm_dist": process_row_asm_dist_verification,
}
    

def _json_default(obj):
    if obj is pd.NaT:
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (pd.Timedelta, np.timedelta64)):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def main(args: SearchConfig):
    results_df = pd.read_json(args.results_file, lines=True)
    # generations = results_df[args.generations_column]
    # results = results_df[args.results_column]
    
    if args.limit is not None:
        results_df = results_df.head(args.limit)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ## make verifier pipe, this is the re-ranker 
    verifier = ClassifierVerifier(args) if args.verification_strategy != "asm_dist" else None
    n_correct = 0 
    n_total = 0 
    max_k = args.top_k
    best_of_n_correct = {n: 0 for n in range(max_k + 1)}
    reranked_rows = []

    pbar = tqdm(
        total=len(results_df),
        desc=f"Processing rows (correct: {n_correct}, total: {n_total}, accuracy: 0.00%)",
    )
    reranking_function = reranking_strategy_to_function[args.verification_strategy]
    for _, row in results_df.iterrows():
        indices = reranking_function(row, verifier, args)
        reranked_results = {key: row["results"][key] for key in indices}

        row_dict = row.to_dict()
        row_dict["reranked_indices"] = indices
        row_dict["reranked_results"] = reranked_results
        reranked_rows.append(row_dict)

        is_correct = check_best_of_n_results(row["results"], indices)
        if is_correct:
            n_correct += 1

        for n in range(1, max_k + 1):
            prefix = indices[:n] if n <= len(indices) else indices
            if prefix and check_best_of_n_results(row["results"], prefix):
                best_of_n_correct[n] += 1

        n_total += 1
        accuracy = (n_correct / n_total * 100) if n_total else 0.0
        pbar.set_description(
            f"Processing rows (correct: {n_correct}, total: {n_total}, accuracy: {accuracy:.2f}%)"
        )
        pbar.update(1)
    pbar.close()
    final_accuracy = (n_correct / n_total * 100) if n_total else 0.0
    print(f"Accuracy: {final_accuracy:.2f}%")

    reranked_path = output_dir / "reranked_results.jsonl"
    with reranked_path.open("w") as f:
        for row_dict in reranked_rows:
            f.write(json.dumps(row_dict, default=_json_default))
            f.write("\n")

    best_of_n_stats = {
        str(n): {
            "correct": best_of_n_correct[n],
            "accuracy": (best_of_n_correct[n] / n_total) if n_total else None,
        }
        for n in range(max_k + 1)
    }
    stats = {
        "total_rows": n_total,
        "overall_accuracy_pct": final_accuracy,
        "best_of_n": best_of_n_stats,
    }
    stats_path = output_dir / "best_of_n_stats.json"
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2, default=_json_default)
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    config = yaml.load(open(args.config, "r"), Loader=yaml.FullLoader)
    cfg = SearchConfig(**config)
    main(cfg)
    
    
    
    
    
    
    
    