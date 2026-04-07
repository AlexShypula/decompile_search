
from dataclasses import dataclass
from typing import List, Union, Optional
import argparse
import os
import logging
import yaml
import pandas as pd
from tqdm import tqdm
import joblib 
import contextlib
from joblib import Parallel, delayed
import sys
from src.utils.decomp_mapping import compile_decompile_mapping_pipeline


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
    input_columns: Union[str, List[str]]
    opt_levels: Union[str, List[str]]
    data_type: Union[str, List[str]]
    output_directory: str
    n_jobs: int = 1
    start_from: Optional[int] = None
    limit: Optional[int] = None
    debug: bool = False
    clean_redundant_deps: bool = False
    compiler_flags: str = "-lm -pipe"
    
    def _resolve_unions(self, value: Union[str, List[str]]) -> List[str]:
        if isinstance(value, str):
            return [value]
        return value
    
    def get_input_columns(self) -> List[str]:
        return self._resolve_unions(self.input_columns)
    
    def get_opt_levels(self) -> List[str]:
        return self._resolve_unions(self.opt_levels)
    
    def get_data_type(self) -> List[str]:
        return self._resolve_unions(self.data_type)
    
    def get_input_jsonl(self) -> List[str]:
        return self._resolve_unions(self.input_jsonl)
    
    
logger = logging.getLogger(__name__)


def process_row(row: dict, config: Config) -> Optional[dict]:
    data_type = row["_data_type"]
    opt_level = row["_opt_level"]
    input_column = row["_input_column"]
    fname = row.get("fname", "unknown")
    try:
        pipeline_results_dict = compile_decompile_mapping_pipeline(
            row, 
            flags=config.compiler_flags,
            optimize_level=opt_level,
            decompile_src_column=input_column,
            override_data_type=data_type)
        pipeline_results_dict["fname"] = fname
        pipeline_results_dict["_data_type"] = data_type
        pipeline_results_dict["_opt_level"] = opt_level
        pipeline_results_dict["_input_column"] = input_column
        return pipeline_results_dict
    except Exception as e:
        logger.warning(f"Skipping row fname={fname} opt={opt_level} col={input_column}: {e}")
        return None


def main(config: Config):
    logger = setup_logging(config.debug)
    logger.info(f"Processing {config.input_jsonl}")
    
    input_files = config.get_input_jsonl()
    all_results = []
    n_skipped = 0
    for input_file, data_type, opt_level, input_column in zip(input_files, config.get_data_type(), config.get_opt_levels(), config.get_input_columns()):
        df = pd.read_json(input_file, lines=True)
        df["_data_type"] = data_type
        df["_opt_level"] = opt_level
        df["_input_column"] = input_column
        rows = df.to_dict(orient="records")
        if config.start_from:
            rows = rows[config.start_from:]
        if config.limit:
            rows = rows[:config.limit]
        with tqdm_joblib(tqdm(total=len(rows), desc=f"Processing {input_file}", file=sys.stderr)) as pbar:
            results = Parallel(n_jobs=config.n_jobs, prefer="threads")(delayed(process_row)(row, config) for row in rows)
        successful = [r for r in results if r is not None]
        skipped = len(results) - len(successful)
        n_skipped += skipped
        logger.info(f"  {input_file} [{opt_level}]: {len(successful)} succeeded, {skipped} skipped")
        all_results.extend(successful)

    logger.info(f"Processed {len(all_results)} rows, skipped {n_skipped} from {input_files}") 
    
    output_df = pd.DataFrame(all_results)
    output_df.to_json(os.path.join(config.output_directory, "decomp_identifier.jsonl"), orient="records", lines=True)
    logger.info(f"Saved {len(output_df)} rows to {os.path.join(config.output_directory, 'decomp_identifier.jsonl')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)

    config = Config(**config_dict)
    os.makedirs(config.output_directory, exist_ok=True)
    main(config)