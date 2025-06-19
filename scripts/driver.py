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
    """Process a single row - this function will be used with multiprocessing"""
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
        # Success flags
        "constructor_success": False,
        "compile_for_decompile_success": False,
        "decompile_success": False,
        "disassembly_success": False,
        "reference_output_success": False,
        # Error messages
        "constructor_error": None,
        "compile_for_decompile_error": None,
        "decompile_error": None,
        "disassembly_error": None,
        "reference_output_error": None,
        # Keep track of function name for debugging
        "fname": row.get("fname", "unknown"),
        # Initialize all result keys to None to ensure consistent schema
        "decompile": None,
        "disassembly": None,
        "reference_output": None,
        "func_def": row.get("func_def", None),
        "func_signature": row.get("func_signature", None),
    }
    all_results.update(row)
    # Setup logging for this process
    logger = logging.getLogger(f"worker_{mp.current_process().name}")
    
    try:
        # Step 1: Constructor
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
            return all_results  # Can't continue without evaluator
        
        # Step 2: Compile for decompilation
        binary_path = None
        try:
            start_time = time.perf_counter()
            binary_path = ee.compile_for_decompilation(optimize_level="-O0", compiler_flags="-lm -pipe")
            end_time = time.perf_counter()
            all_results["compile_for_decompile_time"] = end_time - start_time
            all_results["compile_for_decompile_success"] = True
            logger.debug(f"Compile for decompilation succeeded for {all_results['fname']}")
        except Exception as e:
            all_results["compile_for_decompile_error"] = str(e)
            logger.error(f"Compile for decompilation failed for {all_results['fname']}: {e}")
        
        # Step 3: Decompile the compiled binary
        if binary_path is not None:
            try:
                start_time = time.perf_counter()
                decompile = ee.decompile_exebench_function(binary_path)
                end_time = time.perf_counter()
                all_results["decompile_time"] = end_time - start_time
                all_results["decompile"] = decompile
                all_results["decompile_success"] = True
                logger.debug(f"Decompilation succeeded for {all_results['fname']}")
            except Exception as e:
                all_results["decompile_error"] = str(e)
                logger.error(f"Decompilation failed for {all_results['fname']}: {e}")
        
        # Step 4: Get disassembly
        if binary_path is not None:
            try:
                start_time = time.perf_counter()
                disassembly = ee.get_disassembly(executable=binary_path)
                end_time = time.perf_counter()
                all_results["disassembly_time"] = end_time - start_time
                all_results["disassembly"] = disassembly
                all_results["disassembly_success"] = True
                logger.debug(f"Disassembly succeeded for {all_results['fname']}")
            except Exception as e:
                all_results["disassembly_error"] = str(e)
                logger.error(f"Disassembly failed for {all_results['fname']}: {e}")
        
        # Step 5: Get reference outputs
        try:
            start_time = time.perf_counter()
            reference_outputs = ee.get_reference_outputs(compiler_flags="-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe")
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


import contextlib
import joblib
from tqdm import tqdm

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
    
    args = parser.parse_args()
    
    # Setup logging based on debug flag
    log_file_path = f"{args.output_prefix}_log.txt" if args.output_prefix else None
    setup_logging(debug=args.debug, log_file=log_file_path)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting driver with split={args.split}, n={args.num_samples}, debug={args.debug}, shuffle={args.shuffle}, num_proc={args.num_proc}")

    split = args.split
    n = args.num_samples
    output_prefix = args.output_prefix
    
    output_file = f"{output_prefix}_all.json"
    error_file = f"{output_prefix}_errors.json"
    successful_file = f"{output_prefix}_successful.json"
    
    # Load dataset
    dataset = load_dataset("jordiae/exebench", split=split, trust_remote_code=True)
    
    # Shuffle the dataset if requested
    seed = 42
    if args.shuffle:
        logger.info("Shuffling dataset")
        dataset = dataset.shuffle(seed=seed)
        
    if n is not None and n > 0:
        dataset = dataset.select(range(n))
    
    # Convert to list of tuples (row, index)
    data_to_process = [(dataset[i], i) for i in range(len(dataset))]
    
    logger.info("Starting multiprocessing")
    
    # Process with joblib and tqdm progress bar
    # Use file=sys.stderr to avoid interfering with logging to stdout
    with tqdm_joblib(tqdm(desc="Processing samples", total=len(data_to_process), file=sys.stderr)) as progress_bar:
        results = Parallel(n_jobs=args.num_proc)(
            delayed(process_single_row)(data) for data in data_to_process
        )

    # Analyze results and create summary
    logger.info("Analyzing results...")
    failed_cases, successful_cases = analyze_and_print_results(results)
    
    # save the successful results to a json file
    if successful_file:
        logger.info(f"Saving {len(successful_cases)} successful results to {successful_file}")
        with open(successful_file, 'w') as f:
            json.dump(successful_cases, f, default=str)
    
    # Save results to JSON if output file is specified
    if output_file:
        logger.info(f"Saving {len(results)} results to {output_file}")
        with open(output_file, 'w') as f:
            json.dump(results, f, default=str)

    # Save results to CSV if specified
    if args.csv_file:
        logger.info(f"Saving results to CSV: {args.csv_file}")
        # Flatten the results for CSV (excluding complex nested data)
        csv_data = []
        for result in results:
            csv_row = {
                'row_index': result.get('row_index', -1),
                'fname': result.get('fname', 'unknown'),
                'constructor_success': result.get('constructor_success', False),
                'compile_for_decompile_success': result.get('compile_for_decompile_success', False),
                'decompile_success': result.get('decompile_success', False),
                'disassembly_success': result.get('disassembly_success', False),
                'reference_output_success': result.get('reference_output_success', False),
                'constructor_time': result.get('constructor_time', 0),
                'compile_for_decompile_time': result.get('compile_for_decompile_time', 0),
                'decompile_time': result.get('decompile_time', 0),
                'disassembly_time': result.get('disassembly_time', 0),
                'reference_output_total_time': result.get('reference_output_total_time', 0),
                'has_error': any(result.get(f'{step}_error') for step in ['constructor', 'compile_for_decompile', 'decompile', 'disassembly', 'reference_output']) or result.get('fatal_error'),
                'all_steps_successful': all([
                    result.get('constructor_success', False),
                    result.get('compile_for_decompile_success', False),
                    result.get('decompile_success', False),
                    result.get('disassembly_success', False),
                    result.get('reference_output_success', False)
                ])
            }
            csv_data.append(csv_row)
        
        df = pd.DataFrame(csv_data)
        df.to_csv(args.csv_file, index=False)

    # Save failed cases to error file
    if failed_cases:
        logger.info(f"Saving {len(failed_cases)} failed cases to {error_file}")
        if error_file:
            logger.info(f"Saving {len(failed_cases)} failed cases to {error_file}")
            with open(error_file, 'w') as f:
                json.dump(failed_cases, f, indent=2, default=str)
        else:
            logger.warning(f"Found {len(failed_cases)} failed cases but no error file specified")

    # Print sample results (first few)
    logger.info("Sample results:")
    for idx, r in enumerate(results[:3]):
        print(f"\nRow {r.get('row_index', idx)} {r['fname']}:")
        print(f"  All steps successful: {all([r.get('constructor_success', False), r.get('compile_for_decompile_success', False), r.get('decompile_success', False), r.get('disassembly_success', False), r.get('reference_output_success', False)])}")
        if r.get('decompile'):
            print(f"  Decompilation result: {type(r['decompile'])}")

    logger.info("Driver completed successfully")
    return results


if __name__ == "__main__":
    main()
