# %%
import pandas as pd 
import glob 
import json
import sys 
from scripts.create_base_training_pairs import extract_input_data_and_header
from src.utils.prompt import edit_create_prompt, decomp_create_prompt, c_dist_prompt, clean_decompiled_source, asm_diff_prompt, build_header_source_target, decomp_header_source_prompt
from src.utils.prompt import clean_redundant_deps

DEBUG = False
JOBS = 50

# pattern = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/*/*/results.jsonl"
# output_path = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/training_pairs/edit_with_ghidra_prompt_completion.jsonl"

# pattern = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/*/*/results.jsonl"
# pattern = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/O*/valid_real/results.jsonl"
# # output_path = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/training_pairs/edit_with_ghidra_prompt_completion.jsonl"
# output_path = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/training_pairs/edit_with_ghidra_prompt_completion_valid_real_O0_O2.jsonl"

# pattern = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/*/*/results.jsonl"
pattern = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/O*/valid_synth/results.jsonl"
# output_path = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/training_pairs/edit_with_ghidra_prompt_completion.jsonl"
output_path = "/workspaces/decompile_search/data/exebench_mining/stripped_mining/inference_22b_n1_stripped/training_pairs/edit_with_ghidra_prompt_completion_valid_synth_O0_O2.jsonl"



# %%
matches = glob.glob(pattern)

print(matches)


# %%
pth1 = matches[0]
rows = []
with open(pth1, "r") as f:
    for i, line in enumerate(f):
        rows.append(json.loads(line))
        if i == 10:
            break
        

        



# %%
print(rows[0]["generations"]) 


# %%
print(rows[0]["generations"]) 


# %%
for k in rows[0].keys():
    if "decompile" in k:
        print(k)
    
    
    
    
    


# %%
rows[0]["strip_decompile_-O0"]


# %%
decompiled, header = extract_input_data_and_header(rows[0], "strip_decompile_-O0.source")
print("decompiled")
print(decompiled)
print("header")
print(header)






# %%
print(rows[0]["prompt"])

# %%
## for unstrupped we want to make the edit prompt using 
## 1 the decompiled input column, the generation in the generation column, and then we predict the func_def 

from typing import Tuple
import traceback
def process_row(row: dict, input_column: str, use_header: bool = False, add_deps = False) -> Tuple[str, str]:
    try: 
        """Process a row of data to extract input data and header"""
        if row["generations"] is None or len(row["generations"]) == 0:
            return None
        ghidra_input, ghidra_header = extract_input_data_and_header(row, input_column)
        if use_header:
            header_source = decomp_header_source_prompt(
            decompiled_header=ghidra_header, 
            decompiled_source=ghidra_input
            )
            generation = row["generations"][0]
            cleaned_generation = clean_redundant_deps(generation)
            edit_prompt = edit_create_prompt(
                decompiled_input=cleaned_generation, 
                ghidra_input=header_source, 
            )
            
        
        
        else: 
            # create the edit prompt 
            edit_prompt = edit_create_prompt(
                decompiled_input=row["generations"][0], 
                ghidra_input=ghidra_input, 
            )
        
        # target will be the func_def 
        if add_deps:
            data_type = row["_data_type"]
            deps_col = "synth_deps" if data_type == "synthetic" else "real_deps"
            deps = row[deps_col]
            func_def = row["func_def"]
            target = build_header_source_target(
                header=deps, 
                source=func_def, 
                strategy="deps_first", 
                remove_redundant_deps=True
                )

        else: 
            target = row["func_def"]
        
        return {"prompt": edit_prompt, "completion": target}
    
    except Exception as e:
        traceback.print_exc()
        return None



    
    
    


# # %%
# matches[0]

# # %%

# print(clean_redundant_deps(rows[0]["synth_deps"]))

# # %%
# rows[0]["_data_type"] = "synthetic"
# d = process_row(rows[0], "strip_decompile_-O0.source", use_header=True, add_deps=True)

# # %%
# print(d["prompt"])


# # %%
# print(d["completion"])

# %%
import contextlib
from joblib import Parallel, delayed
import joblib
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




# %%
def get_opt_level(pth: str) -> str:
    return pth.split("/")[-3]







# %%
def get_data_type(pth: str) -> str:
    if "synth" in pth:
        return "synthetic"
    else:
        return "real"

# %%
get_data_type(matches[0])

# %%
from tqdm import tqdm
# output_dir = "/workspaces/decompile_search/data/exebench_mining/inference_22b_n1_unstripped/training_pairs"
all_results = []

if DEBUG:
    matches = matches[:2]

# pbar = tqdm(total=len(matches), desc="Processing each output dataframe", position=0, leave=True)
pbar = tqdm(total = len(matches), desc="Processing each output dataframe", position=0, leave=True)

for i, pth in enumerate(matches):
    
    opt_level = get_opt_level(pth)
    data_type = get_data_type(pth)
    df = pd.read_json(pth, orient="records", lines=True)
    df["_data_type"] = data_type
    if DEBUG:
        df = df.iloc[:100]
    pbar.set_description(f"Processing path {i+1}/{len(matches)}: {pth} with {len(df)} rows and opt level {opt_level}")
    with tqdm_joblib(tqdm(desc=f"Processing rows of dataframe {i}", total=len(df))) as progress_bar:
        results = Parallel(n_jobs=JOBS, prefer="processes")(
            delayed(process_row)(row, f"strip_decompile_-{opt_level}.source", use_header=True, add_deps=True) for row in df.to_dict('records')
        )
        all_results.extend(results)
    
    pbar.update(1)
    
    

import os
valid_results = [r for r in all_results if r is not None]
with open(output_path, "w") as f:
    for result in valid_results:
        f.write(json.dumps(result) + "\n")

print(f"Saved {len(valid_results)} results to {output_path} (filtered {len(all_results) - len(valid_results)} None values)")
    
                
            
    
    
    
    
print("--------------------------------")
print(all_results[5]["prompt"])
print("--------------------------------")
print(all_results[5]["completion"])
print("--------------------------------")
