import pandas as pd 
import argparse 
from datasets import load_dataset
from tqdm import tqdm
import os 

EXCLUDE_COLUMNS = ["asm"]



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--successful_output_path", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_json(args.input_path, lines=True)
    dataset = load_dataset('jordiae/exebench', split=args.split)
    
    df = df.sort_values(by="row_index")
    df.reset_index(drop=True, inplace=True)

    for i in tqdm(range(len(df)), desc="Verifying no mismatch or missing rows"):
        if not df["fname"][i] == dataset[i]["fname"]:
            print(df["fname"][i], dataset[i]["fname"])
            raise ValueError("Fname mismatch")

    ## add all columns from the dataset to the df 
    for k in tqdm(dataset.column_names, desc="Adding columns from dataset"):
        if k not in df.columns and k not in EXCLUDE_COLUMNS:
            df[k] = dataset[k]

    df.to_json(args.output_path, orient="records", lines=True)
    
    df_successful = df[df["overall_success"]]
    print(f"Number of successful rows: {len(df_successful)} out of {len(df)}")
    df_successful.to_json(args.successful_output_path, orient="records", lines=True)
    
    
