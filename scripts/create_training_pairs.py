from src.utils.reward_func import reward_func
from dataclasses import dataclass, field
from typing import List, Union
import yaml
import argparse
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
    output_directory: str 
    input_column: str # decompiled source or assembly 
    target_column: str # ground truth, i.e. func_def 
    
    
    generations_column: str # generations from the LLM 
    results_column: str # corresponding results dictionary from the eval script 
    
    # Preference pairs decompile
    n_decompile_preference_pairs_generations: int = 12 # not including target 
    n_decompile_preference_pairs_with_target: int = 4
    
    # Preference pairs edit 
    n_edit_prompts: int = 8
    n_edit_preference_pairs_generations: int = 16 # Total
    n_edit_preference_pairs_with_target: int = 8
    
    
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
    
    def get_input_files(self) -> List[str]:
        """Convert input_jsonl to list format"""
        if isinstance(self.input_jsonl, str):
            return [self.input_jsonl]
        return self.input_jsonl


def extract_input_data(item: dict, input_column: str) -> str:
    """Extract input data from item based on column specification"""
    input_data = None
    
    if "decompile" in input_column:
        # Handle decompile.source format like in inference.py
        colname = input_column.split(".")[0]  # Extract "decompile" from "decompile.source"
        sample_data = item.get(colname, {})
        if isinstance(sample_data, dict):
            input_data = sample_data.get("source", "")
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

## Overall Logic 

# 1. Decompile: We hae 2 major steps Input -> Decompiled  
# 2. Edit: Decompiled (incorrect) -> Decompiled (ideally improved) 

# within each of these we have 3 datasets to create 

# prompt completion (SFT)
# preference (DPO) 
# prompt-only (GRPO)

def process_row(row: dict, config: Config) -> dict:
    """Process a single row of the input data"""
    logger = logging.getLogger(__name__)
    decompile_output_dict = {
        "prompt_only": None, 
        "prompt_completion": None, 
        "preference": None, 
    }
    edit_output_dict = {
        "prompt_only": None, 
        "prompt_completion": None, 
        "preference": None, 
    }
    
    # calculate rewards for generations 
    generations = row.get(config.generations_column, [])
    if isinstance(generations, str):
        generations = [generations]
    if not isinstance(generations, list):
        logger.warning(f"Row has invalid generations in column {config.generations_column}")
        return decompile_output_dict, edit_output_dict
    results = row.get(config.results_column, {})
    generation_rewards = []
    for i, generation in enumerate(generations):
        result_i = None
        # handle int and str indices 
        if isinstance(results, dict):
            result_i = results.get(str(i))
            if result_i is None:
                result_i = results.get(i)
        elif isinstance(results, list):
            if i < len(results):
                result_i = results[i]
        if result_i is None:
            raise ValueError(f"No result found for generation {i}")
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
        except Exception as e:
            raise ValueError(f"Failed to compute reward for generation {i}: {e}")
        generation_rewards.append((generation, reward))
        
    # deduplicate 
    generation_rewards = list(set(generation_rewards))
        
    # sort by reward 
    generation_rewards.sort(key=lambda x: x[1], reverse=False)
    
    # 1. Decompile 
    input_data = extract_input_data(row, config.input_column)
    target_data = row[config.target_column]
    if not input_data:
        raise ValueError(f"No input data found for row {row}")
    ## Prompt-Only 
    decompile_output_dict["prompt_only"] = {"prompt": input_data}
    ## Prompt-Completion 
    decompile_output_dict["prompt_completion"] = {
        "prompt": input_data, 
        "completion": target_data, 
    }
    
    ## Preference 
    ## make all pairs 
    decompile_preference_pairs = [] 
    for i in range(len(generation_rewards)):
        for j in range(i+1, len(generation_rewards)):
            generation_i, reward_i = generation_rewards[i]
            generation_j, reward_j = generation_rewards[j]
            if reward_i != reward_j and reward_i < reward_j:
                decompile_preference_pairs.append({
                    "prompt": input_data, 
                    "chosen": generation_j, 
                    "rejected": generation_i, 
                })
    if len(decompile_preference_pairs) < config.n_decompile_preference_pairs_generations:
        logger.debug(
            f"Fewer decompile preference pairs than desired; {len(decompile_preference_pairs)} < {config.n_decompile_preference_pairs_generations}"
        )
    random.shuffle(decompile_preference_pairs)
    decompile_preference_pairs = decompile_preference_pairs[:config.n_decompile_preference_pairs_generations]
    
    _shuffled_generation_rewards = deepcopy(generation_rewards)
    random.shuffle(_shuffled_generation_rewards)
    for i in range(min(config.n_decompile_preference_pairs_with_target, len(_shuffled_generation_rewards))):
        generation_i = _shuffled_generation_rewards[i][0]
        decompile_preference_pairs.append({
            "prompt": input_data, 
            "chosen": target_data, 
            "rejected": generation_i, 
        })
    decompile_output_dict["preference"] = decompile_preference_pairs
        
    # 2. Edit 
    shuffled_generation_rewards = deepcopy(generation_rewards)
    random.shuffle(shuffled_generation_rewards)
    ## Prompt-Only 
    n_prompts = min(config.n_edit_prompts, len(shuffled_generation_rewards))
    edit_output_dict["prompt_only"] = [{"prompt": shuffled_generation_rewards[i][0]} for i in range(n_prompts)]
    ## Prompt-Completion 
    edit_output_dict["prompt_completion"] = [
        {
            "prompt": shuffled_generation_rewards[i][0], 
            "completion": target_data, 
        } for i in range(n_prompts)
    ]
    
    ## Preference 
    ## first make all permutations with 3 elements 
    edit_preference_pairs = []
    all_permutations = list(permutations(generation_rewards, 3))
    random.shuffle(all_permutations)
    
    for permutation in all_permutations:
        generation_i, reward_i = permutation[0]
        generation_j, reward_j = permutation[1]
        generation_k, reward_k = permutation[2]
        if (reward_i < reward_k and reward_j < reward_k): 
            ## Logic is that the prompt is improved from i to k 
            ## and that j is rejected vs. k 
            edit_preference_pairs.append({
                "prompt": generation_i, 
                "chosen": generation_k, 
                "rejected": generation_j, 
            })
        if len(edit_preference_pairs) >= config.n_edit_preference_pairs_generations:
            break 
        
    all_permutations = list(permutations(generation_rewards, 2))
    random.shuffle(all_permutations)
    
    for permutation in all_permutations:
        generation_i, reward_i = permutation[0]
        generation_j, reward_j = permutation[1]
        if reward_i < reward_j:
            edit_preference_pairs.append({
                "prompt": generation_i, 
                "chosen": target_data, 
                "rejected": generation_j, 
            })
        if len(edit_preference_pairs) >= config.n_edit_preference_pairs_with_target:
            break 
        
    edit_output_dict["preference"] = edit_preference_pairs
    
    return decompile_output_dict, edit_output_dict


def main(config: Config):
    """Main function to create training pairs"""
    logger = setup_logging(config.debug)
    logger.info(f"Creating training pairs for {config.input_jsonl}")
    
    # create output directory 
    os.makedirs(config.output_directory, exist_ok=True)
    
    input_files = config.get_input_files()
    input_dfs = []
    for input_file in input_files:
        input_dfs.append(pd.read_json(input_file, lines=True))
    
    # concatenate all input dfs 
    input_df = pd.concat(input_dfs)
    
    decompile_prompt_only = []
    decompile_prompt_completion = []
    decompile_preference = []
    edit_prompt_only = []
    edit_prompt_completion = []
    edit_preference = []
    
    rows = input_df.to_dict(orient="records")
    with tqdm_joblib(tqdm(total=len(rows), desc="Processing samples", file=sys.stderr)) as pbar:
        results = Parallel(n_jobs=config.n_jobs, prefer="threads")(delayed(process_row)(row, config) for row in rows)
    for decomp_result, edit_result in results:
        # these two are dicts only 
        decompile_prompt_only.append(decomp_result["prompt_only"])
        decompile_prompt_completion.append(decomp_result["prompt_completion"])
        
        # these are all lists 
        decompile_preference.extend(decomp_result["preference"] or [])
        edit_prompt_only.extend(edit_result["prompt_only"] or [])
        edit_prompt_completion.extend(edit_result["prompt_completion"] or [])
        edit_preference.extend(edit_result["preference"] or [])
    
    decompile_prompt_only = pd.DataFrame(decompile_prompt_only)
    decompile_prompt_completion = pd.DataFrame(decompile_prompt_completion)
    decompile_preference = pd.DataFrame(decompile_preference)
    edit_prompt_only = pd.DataFrame(edit_prompt_only)
    edit_prompt_completion = pd.DataFrame(edit_prompt_completion)
    edit_preference = pd.DataFrame(edit_preference)
    
    # save to jsonl 
    decompile_prompt_only.to_json(os.path.join(config.output_directory, "decompile_prompt_only.jsonl"), orient="records", lines=True)
    decompile_prompt_completion.to_json(os.path.join(config.output_directory, "decompile_prompt_completion.jsonl"), orient="records", lines=True)
    decompile_preference.to_json(os.path.join(config.output_directory, "decompile_preference.jsonl"), orient="records", lines=True)
    edit_prompt_only.to_json(os.path.join(config.output_directory, "edit_prompt_only.jsonl"), orient="records", lines=True)
    edit_prompt_completion.to_json(os.path.join(config.output_directory, "edit_prompt_completion.jsonl"), orient="records", lines=True)
    edit_preference.to_json(os.path.join(config.output_directory, "edit_preference.jsonl"), orient="records", lines=True)
    
    
    
    
    