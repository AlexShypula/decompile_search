#!/usr/bin/env python
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator
import json
import pprint
import argparse
import logging
import time
import traceback
import multiprocessing as mp
from multiprocessing import Pool
import pandas as pd
from functools import partial
import sys
import threading
import os
import contextlib
import joblib
from tqdm import tqdm

def setup_logging(debug=False, log_file=None):
    """Setup logging configuration based on debug flag"""
    level = logging.DEBUG if debug else logging.INFO
    
    # Create formatters
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Clear any existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if log_file is provided)
    if log_file:
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Also configure the exebench logger specifically
    exebench_logger = logging.getLogger('src.utils.exebench')
    exebench_logger.setLevel(level)
    
    
def process_single_row(row_data):
    row, idx = row_data
    all_results = {
        "row_index": idx,
        "constructor_time": 0,
        "compile_for_decompile_time": 0,
        "decompile_time": 0,
        "disassembly_time": 0,
        "reference_output_compilation_time": 0,
        "reference_output_run_time": 0,
        "reference_output_total_time": 0,
        "constructor_success": False,
        "compile_for_decompile_success": False,
        "decompile_success": False,
        "strip_decompile_success": False,
        "disassembly_success": False,
        "reference_output_success": False,
        "constructor_error": None,
        "compile_for_decompile_error": None,
        "strip_compile_for_decompile_error": None,
        "decompile_error": None,
        "strip_decompile_error": None,
        "disassembly_error": None,
        "reference_output_error": None,
        "fname": row.get("fname", "unknown"),
        "func_signature": row.get("func_signature", None),
        "processed_at": time.time(),
        "overall_success": False,
        "decompile": None,
        "strip_decompile": None,
        "function_code_bytes": None,
        "disassembly": None,
        "reference_output": None,
        "function_range": None,
    }
    logger = logging.getLogger(f"worker_{mp.current_process().name}")
    try:
        ee = None
        try:
            start_time = time.perf_counter()
            ee = ExebenchEvaluator(row)
            end_time = time.perf_counter()
            all_results["constructor_time"] = end_time - start_time
            all_results["constructor_success"] = True
            logger.debug(f"Constructor succeeded for {all_results['fname']}")
        except Exception as e:
            all_results["constructor_error"] = str(e)
            logger.error(f"Constructor failed for {all_results['fname']}: {e}")
            return all_results
        # unstripped binary
        binary_path = None
        try:
            start_time = time.perf_counter()
            binary_path = ee.compile_for_decompilation(optimize_level="-O0", compiler_flags="-lm -pipe")
            end_time = time.perf_counter()
            all_results["compile_for_decompile_time"] = end_time - start_time
            all_results["compile_for_decompile_success"] = True
            all_results["function_range"] = ee.get_range(binary_path=binary_path)
            logger.debug(f"Compile for decompilation succeeded for {all_results['fname']}")
        except Exception as e:
            all_results["compile_for_decompile_error"] = str(e)
            logger.error(f"Compile for decompilation failed for {all_results['fname']}: {e}")
        if binary_path is not None:
            try:
                start_time = time.perf_counter()
                decompile = ee.decompile_exebench_function(binary_path, function_address=all_results["function_range"]['start'])
                end_time = time.perf_counter()
                all_results["decompile_time"] = end_time - start_time
                all_results["decompile"] = decompile
                assert len(decompile["source"]) > 3, "Decompiled source is too short"
                all_results["decompile_success"] = True
                logger.debug(f"Decompilation succeeded for {all_results['fname']}")
            except Exception as e:
                all_results["decompile_error"] = str(e)
                logger.error(f"Decompilation failed for {all_results['fname']}: {e}")
        if binary_path is not None and all_results.get("function_range"):
            try:
                start_time = time.perf_counter()
                disassembly = ee.get_disassembly_by_range(executable=binary_path, func_range=all_results["function_range"])
                end_time = time.perf_counter()
                all_results["disassembly_time"] = end_time - start_time
                all_results["disassembly"] = disassembly
                
                # Get raw bytes and convert to JSON-serializable format
                raw_bytes = ee.get_bytes_by_range(executable=binary_path, func_range=all_results["function_range"])
                # Convert bytes to list of integers for JSON serialization
                all_results["function_code_bytes"] = list(raw_bytes)
                
                all_results["disassembly_success"] = True
                logger.debug(f"Disassembly succeeded for {all_results['fname']}")
            except Exception as e:
                all_results["disassembly_error"] = str(e)
                logger.error(f"Disassembly failed for {all_results['fname']}: {e}")
        # stripped binary
        stripped_binary_path = None
        try:
            start_time = time.perf_counter()
            stripped_binary_path = ee.compile_for_decompilation(optimize_level="-O0", compiler_flags="-lm -pipe", strip=True)
            end_time = time.perf_counter()
            all_results["strip_compile_for_decompile_time"] = end_time - start_time
            all_results["strip_compile_for_decompile_success"] = True
            logger.debug(f"Strip compile for decompilation succeeded for {all_results['fname']}")
        except Exception as e:
            all_results["strip_compile_for_decompile_error"] = str(e)
            logger.error(f"Strip compile for decompilation failed for {all_results['fname']}: {e}")
        if stripped_binary_path is not None:
            try:
                start_time = time.perf_counter()
                decompile = ee.decompile_exebench_function(stripped_binary_path, function_address=all_results["function_range"]['start'])
                end_time = time.perf_counter()
                all_results["strip_decompile_time"] = end_time - start_time
                all_results["strip_decompile"] = decompile
                assert len(decompile["source"]) > 3, "Strip decompiled source is too short"
                all_results["strip_decompile_success"] = True
                logger.debug(f"Strip decompilation succeeded for {all_results['fname']}")
            except Exception as e:
                all_results["strip_decompile_error"] = str(e)
                logger.error(f"Strip decompilation failed for {all_results['fname']}: {e}")
        # reference outputs
        try:
            start_time = time.perf_counter()
            reference_outputs = ee.get_reference_outputs(compiler_flags="-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe", check=True)
            end_time = time.perf_counter()
            all_results["reference_output_total_time"] = end_time - start_time
            compilation_time = reference_outputs.get("compilation_time", 0)
            run_time = reference_outputs.get("run_time", 0)
            all_results["reference_output_compilation_time"] = compilation_time
            all_results["reference_output_run_time"] = run_time
            all_results["reference_output"] = reference_outputs
            all_results["reference_output_success"] = True
            logger.debug(f"Reference outputs succeeded for {all_results['fname']}")
        except Exception as e:
            all_results["reference_output_error"] = str(e)
            logger.error(f"Reference outputs failed for {all_results['fname']}: {e}")
        all_results["overall_success"] = all([
            all_results["constructor_success"],
            all_results["compile_for_decompile_success"],
            all_results["decompile_success"],
            all_results["disassembly_success"],
            all_results["reference_output_success"]
        ])
        return all_results
    except Exception as e:
        logger.error(f"Unexpected error processing row {idx}: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        all_results["fatal_error"] = str(e)
        return all_results


def analyze_and_print_results(results):
    """Analyze results and print summary"""
    total_jobs = len(results)
    success_counts = {
        'constructor': 0,
        'compile_for_decompile': 0,
        'decompile': 0,
        'disassembly': 0,
        'reference_output': 0,
        'all_steps': 0  # All steps successful
    }
    
    error_counts = {}
    failed_cases = []
    successful_cases = []
    
    for result in results:
        # Count successes
        if result.get('constructor_success', False):
            success_counts['constructor'] += 1
        if result.get('compile_for_decompile_success', False):
            success_counts['compile_for_decompile'] += 1
        if result.get('decompile_success', False):
            success_counts['decompile'] += 1
        if result.get('disassembly_success', False):
            success_counts['disassembly'] += 1
        if result.get('reference_output_success', False):
            success_counts['reference_output'] += 1
            
        # Check if all steps succeeded
        all_successful = all([
            result.get('constructor_success', False),
            result.get('compile_for_decompile_success', False),
            result.get('decompile_success', False),
            result.get('disassembly_success', False),
            result.get('reference_output_success', False)
        ])
        if all_successful:
            success_counts['all_steps'] += 1
            successful_cases.append(result)
        
        # Count errors and collect failed cases
        has_error = False
        error_info = {}
        
        for step in ['constructor', 'compile_for_decompile', 'decompile', 'disassembly', 'reference_output']:
            error_key = f'{step}_error'
            if result.get(error_key):
                error_msg = str(result[error_key])[:100]  # Truncate long error messages
                
                # Count error types
                if error_key not in error_counts:
                    error_counts[error_key] = {}
                if error_msg not in error_counts[error_key]:
                    error_counts[error_key][error_msg] = 0
                error_counts[error_key][error_msg] += 1
                
                error_info[error_key] = result[error_key]
                has_error = True
        
        # Check for fatal errors
        if result.get('fatal_error'):
            error_info['fatal_error'] = result['fatal_error']
            has_error = True
            if 'fatal_error' not in error_counts:
                error_counts['fatal_error'] = {}
            fatal_msg = str(result['fatal_error'])[:100]
            if fatal_msg not in error_counts['fatal_error']:
                error_counts['fatal_error'][fatal_msg] = 0
            error_counts['fatal_error'][fatal_msg] += 1
        
        if has_error:
            failed_case = {
                'fname': result.get('fname', 'unknown'),
                'row_index': result.get('row_index', -1),
                'errors': error_info,
                'success_flags': {
                    'constructor_success': result.get('constructor_success', False),
                    'compile_for_decompile_success': result.get('compile_for_decompile_success', False),
                    'decompile_success': result.get('decompile_success', False),
                    'disassembly_success': result.get('disassembly_success', False),
                    'reference_output_success': result.get('reference_output_success', False),
                }
            }
            failed_cases.append(failed_case)

    # Print summary
    print("\n" + "="*60)
    print("EXECUTION SUMMARY")
    print("="*60)
    print(f"Total jobs processed: {total_jobs}")
    print(f"Fully successful jobs: {success_counts['all_steps']} ({success_counts['all_steps']/total_jobs*100:.1f}%)")
    print()
    
    print("Success rates by step:")
    for step, count in success_counts.items():
        if step != 'all_steps':
            percentage = count/total_jobs*100 if total_jobs > 0 else 0
            print(f"  {step.replace('_', ' ').title()}: {count}/{total_jobs} ({percentage:.1f}%)")
    
    print(f"\nFailed jobs: {len(failed_cases)} ({len(failed_cases)/total_jobs*100:.1f}%)")
    
    if error_counts:
        print("\nError distribution:")
        for error_type, error_msgs in error_counts.items():
            print(f"  {error_type.replace('_', ' ').title()}:")
            for msg, count in sorted(error_msgs.items(), key=lambda x: x[1], reverse=True):
                print(f"    {count}x: {msg}")
    
    print("="*60 + "\n")
    
    return failed_cases, successful_cases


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
        
        
from joblib import Parallel, delayed

# with tqdm_joblib(tqdm(desc="My calculation", total=10)) as progress_bar:
#     Parallel(n_jobs=16)(delayed(sqrt)(i**2) for i in range(10))

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='ExeBench decompilation driver script')
    parser.add_argument('--debug', action='store_true', 
                        help='Enable debug logging')
    parser.add_argument('--split', default='test_synth', 
                        help='Dataset split to use (default: test_synth)')
    parser.add_argument('-n', '--num-samples', type=int, default=-1,
                        help='Number of samples to process (default: -1)')
    parser.add_argument('-o', '--output-prefix',
                        help='Output file to save results (optional)')
    parser.add_argument('--shuffle', action='store_true',
                        help='Shuffle the dataset before processing')
    parser.add_argument('--num-proc', type=int, default=1,
                        help='Number of processes to use for multiprocessing (default: 1)')
    parser.add_argument('--csv-file',
                        help='Output file to save results as CSV (optional)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume processing from existing results')
    parser.add_argument('--skip', type=int, default=0,
                        help='Number of samples to skip from the beginning (default: 0)')
    
    args = parser.parse_args()
    
    # Setup logging based on debug flag
    log_file_path = f"{args.output_prefix}_log.txt" if args.output_prefix else None
    setup_logging(debug=args.debug, log_file=log_file_path)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting driver with split={args.split}, n={args.num_samples}, debug={args.debug}, shuffle={args.shuffle}, num_proc={args.num_proc}, skip={args.skip}")

    split = args.split
    n = args.num_samples
    
    if args.output_prefix:
        jsonl_file = f"{args.output_prefix}.jsonl"
        successful_file = f"{args.output_prefix}_successful.jsonl"
        failed_file = f"{args.output_prefix}_failed.jsonl"
    else:
        jsonl_file = "results.jsonl"
        successful_file = "successful.jsonl"
        failed_file = "failed.jsonl"
    
    # Load dataset
    dataset = load_dataset("jordiae/exebench", split=split, trust_remote_code=True)
    
    # Shuffle the dataset if requested
    seed = 42
    if args.shuffle:
        logger.info("Shuffling dataset")
        dataset = dataset.shuffle(seed=seed)
    
    # Apply skip first, then select n samples
    if args.skip > 0:
        logger.info(f"Skipping first {args.skip} samples")
        dataset = dataset.select(range(args.skip, len(dataset)))
        
    if n is not None and n > 0:
        dataset = dataset.select(range(n))
    
    # Convert to list of tuples (row, index)
    data_to_process = [(dataset[i], i) for i in range(len(dataset))]
    
    logger.info("Starting multiprocessing")
    
    if args.resume and os.path.exists(jsonl_file):
        logger.info(f"Resuming from existing results file: {jsonl_file}")
        with open(jsonl_file, "r") as fin:
            for line in fin:
                if not line.strip():
                    continue
                result = json.loads(line)
        # then we use "path" key to filter out the data_to_process
        data_to_process = [row for row in data_to_process if row[0]["path"] not in result]
        logger.info(f"Filtered out {len(result)} items from {jsonl_file}")
        logger.info(f"Remaining items to process: {len(data_to_process)}")
    
    # Remove any previous results file if not resuming
    if not args.resume and os.path.exists(jsonl_file):
        os.remove(jsonl_file)
    
    if not data_to_process:
        logger.info("All items already processed! Reading existing results...")
    else:
        logger.info(f"Processing {len(data_to_process)} items")
        with tqdm_joblib(tqdm(total=len(data_to_process), desc="Processing samples", file=sys.stderr)) as pbar, \
             open(jsonl_file, "a") as fout:
            for result in Parallel(n_jobs=args.num_proc, prefer="threads", return_as="generator_unordered")(delayed(process_single_row)(row) for row in data_to_process):
                if result is not None:
                    fout.write(json.dumps(result) + "\n")
                # Extra flush for visibility
                sys.stderr.flush()
        print(f"\nProcessing completed!", file=sys.stderr)

    # Post-processing: read results.jsonl line by line and write to successful/failed files
    success_count = 0
    fail_count = 0
    with open(jsonl_file, "r") as fin, \
         open(successful_file, "w") as fout_success, \
         open(failed_file, "w") as fout_fail:
        for line in fin:
            if not line.strip():
                continue
            result = json.loads(line)
            if result.get("overall_success", False):
                fout_success.write(json.dumps(result) + "\n")
                success_count += 1
            else:
                fout_fail.write(json.dumps(result) + "\n")
                fail_count += 1
    print(f"Total: {success_count + fail_count}")
    print(f"Successful: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Success rate: {success_count / (success_count + fail_count) * 100:.2f}%")

    # # Save results to CSV if specified
    # if csv_file:
    #     logger.info(f"Saving results to CSV: {csv_file}")
    #     # Flatten the results for CSV (excluding complex nested data)
    #     csv_data = []
    #     for result in successful_cases:
    #         csv_row = {
    #             'row_index': result.get('row_index', -1),
    #             'fname': result.get('fname', 'unknown'),
    #             'constructor_success': result.get('constructor_success', False),
    #             'compile_for_decompile_success': result.get('compile_for_decompile_success', False),
    #             'decompile_success': result.get('decompile_success', False),
    #             'disassembly_success': result.get('disassembly_success', False),
    #             'reference_output_success': result.get('reference_output_success', False),
    #             'constructor_time': result.get('constructor_time', 0),
    #             'compile_for_decompile_time': result.get('compile_for_decompile_time', 0),
    #             'decompile_time': result.get('decompile_time', 0),
    #             'disassembly_time': result.get('disassembly_time', 0),
    #             'reference_output_total_time': result.get('reference_output_total_time', 0),
    #             'has_error': any(result.get(f'{step}_error') for step in ['constructor', 'compile_for_decompile', 'decompile', 'disassembly', 'reference_output']) or result.get('fatal_error'),
    #             'all_steps_successful': all([
    #                 result.get('constructor_success', False),
    #                 result.get('compile_for_decompile_success', False),
    #                 result.get('decompile_success', False),
    #                 result.get('disassembly_success', False),
    #                 result.get('reference_output_success', False)
    #             ])
    #         }
    #         csv_data.append(csv_row)
        
    #     df = pd.DataFrame(csv_data)
    #     df.to_csv(csv_file, index=False)
        
    return None 


    # # Print sample results (first few)
    # logger.info("Sample results:")
    # for idx, r in enumerate(successful_cases[:3]):
    #     print(f"\nRow {r.get('row_index', idx)} {r['fname']}:")
    #     print(f"  All steps successful: {all([r.get('constructor_success', False), r.get('compile_for_decompile_success', False), r.get('decompile_success', False), r.get('disassembly_success', False), r.get('reference_output_success', False)])}")
    #     if r.get('decompile'):
    #         print(f"  Decompilation result: {type(r['decompile'])}")

    # logger.info("Driver completed successfully")
    # return successful_cases


if __name__ == "__main__":
    main()
