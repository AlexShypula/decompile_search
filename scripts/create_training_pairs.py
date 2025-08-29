from src.utils.reward_func import reward_func
from dataclasses import dataclass, field
from typing import List, Union
import yaml
import argparse
import json
import os
import logging
from copy import deepcopy
from itertools import combinations, permutations
import random
import pandas as pd
import tqdm
import joblib 
import contextlib
from joblib import Parallel, delayed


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
    debug: bool = False
    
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
    generations = row[config.generations_column]
    results = row[config.results_column]
    generation_rewards = []
    for i, generation in enumerate(generations):
        result = result[str(i)]
        reward = reward_func(result, config)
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
    decompile_output_dict["prompt_only"] = input_data
    ## Prompt-Completion 
    decompile_output_dict["prompt_completion"] = {
        "prompt": input_data, 
        "completion": target_data, 
    }
    
    ## Preference 
    ## make all pairs 
    
    preference_pairs = [] 
    for i in range(len(generation_rewards)):
        for j in range(i+1, len(generation_rewards)):
            reward_i, generation_i = generation_rewards[i]
            reward_j, generation_j = generation_rewards[j]
            if reward_i != reward_j:
                assert reward_i < reward_j # should be true by sorting 
                # preference_pairs.append((generation_i, generation_j))
                preference_pairs.append({
                    "prompt": input_data, 
                    "chosen": generation_j, 
                    "rejected": generation_i, 
                })
                
    if len(preference_pairs) < config.preference_pairs_generations:
        logger.debug(f"Fewer preference pairs than desired for row; {len(preference_pairs)} < {config.preference_pairs_generations}, 
                     likely due to rewards being the same for multiple generations")
        
        
    preference_pairs.shuffle()
    preference_pairs = preference_pairs[:config.preference_pairs_generations]
    
    _shuffled_generation_rewards = deepcopy(generation_rewards)
    _shuffled_generation_rewards.shuffle()
    
    for i in range(config.preference_pairs_with_target):
        generation_i = _shuffled_generation_rewards[i][0]
        preference_pairs.append({
            "prompt": input_data, 
            "chosen": target_data, 
            "rejected": generation_i, 
        })
        
    # 2. Edit 
    shuffled_generation_rewards = deepcopy(generation_rewards)
    shuffled_generation_rewards.shuffle()
    ## Prompt-Only 
    edit_output_dict["prompt_only"] = [shuffled_generation_rewards[i][0] for i in range(config.n_edit_prompts)]
    ## Prompt-Completion 
    edit_output_dict["prompt_completion"] = [
        {
            "prompt": shuffled_generation_rewards[i][0], 
            "completion": target_data, 
        } for i in range(config.n_edit_prompts)
    ]
    
    ## Preference 
    ## first make all permutations with 3 elements 
    all_permutations = list(permutations(generation_rewards, 3))
    all_permutations.shuffle()
    
    for permutation in all_permutations:
        reward_i, generation_i = permutation[0]
        reward_j, generation_j = permutation[1]
        reward_k, generation_k = permutation[2]
        if (reward_i < reward_k and reward_j < reward_k): 
            ## Logic is that the prompt is improved from i to k 
            ## and that j is rejected vs. k 
            preference_pairs.append({
                "prompt": generation_i, 
                "chosen": generation_k, 
                "rejected": generation_j, 
            })
        if len(preference_pairs) >= config.n_edit_preference_pairs_generations:
            break 
        
    all_permutations = list(permutations(generation_rewards, 2))
    all_permutations.shuffle()
    
    for permutation in all_permutations:
        reward_i, generation_i = permutation[0]
        reward_j, generation_j = permutation[1]
        if reward_i < reward_j:
            preference_pairs.append({
                "prompt": generation_i, 
                "chosen": target_data, 
                "rejected": generation_j, 
            })
        if len(preference_pairs) >= config.n_edit_preference_pairs_with_target:
            break 
        
    edit_output_dict["preference"] = preference_pairs
    
    return decompile_output_dict, edit_output_dict


def main(config: Config):
    """Main function to create training pairs"""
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
    
    with tqdm_joblib(tqdm(total=len(input_df), desc="Processing samples", file=sys.stderr)) as pbar:
        for decomp_result, edit_result in Parallel(n_jobs=config.n_jobs, prefer="threads", return_as="generator_unordered")(delayed(_process_single_row)(row) for row in data_to_process):
        
            # these two are dicts only 
            decompile_prompt_only.append(decomp_result["prompt_only"])
            decompile_prompt_completion.append(decomp_result["prompt_completion"])
                
            # these are all lists 
            decompile_preference.extend(decomp_result["preference"])
            edit_prompt_only.extend(edit_result["prompt_only"])
            edit_prompt_completion.extend(edit_result["prompt_completion"])
            edit_preference.extend(edit_result["preference"])
    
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
    
    
    
    
    