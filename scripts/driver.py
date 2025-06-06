from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator
import pprint
import argparse
import logging

def setup_logging(debug=False):
    """Setup logging configuration based on debug flag"""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Also configure the exebench logger specifically
    exebench_logger = logging.getLogger('src.utils.exebench')
    exebench_logger.setLevel(level)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='ExeBench decompilation driver script')
    parser.add_argument('--debug', action='store_true', 
                        help='Enable debug logging')
    parser.add_argument('--split', default='test_synth', 
                        help='Dataset split to use (default: test_synth)')
    parser.add_argument('-n', '--num-samples', type=int, default=2,
                        help='Number of samples to process (default: 2)')
    
    args = parser.parse_args()
    
    # Setup logging based on debug flag
    setup_logging(debug=args.debug)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting driver with split={args.split}, n={args.num_samples}, debug={args.debug}")

    split = args.split
    n = args.num_samples

    dataset = load_dataset("jordiae/exebench", split=split, trust_remote_code=True)
    dataset = dataset.select(range(n))

    def per_row(row, n):
        logger = logging.getLogger(__name__)
        logger.debug(f"Processing row {n} with keys: {list(row.keys())}")
        
        import pdb
        pdb.set_trace()

        try:
            ee = ExebenchEvaluator(row)

            # Step 1: First compile the function for decompilation with specified optimization level
            binary_path = ee.compile_for_decompilation(optimize_level="-O0")
            
            # Step 2: Then decompile the compiled binary
            decompile = ee.decompile_exebench_function(binary_path)
            assert decompile is not None

            outputs = {
                "decompile": decompile,
                "recompile_error": None,
                # "reference_outputs": json.dumps(ee.get_reference_outputs()),
            }

            try:
                code = decompile["header"] + "\n" + decompile["source"]
                open("/tmp/code.c", "w").write(code)
                
                compile_results = ee.compile_decompiled(decompiled_func=code, compiler_flags="-DNO_BOOL")
                logger.info(f"Row {n} compilation successful!")
            except RuntimeError as e:
                logger.error(f"Row {n} compilation failed: {e} ({type(e).__name__})")
                outputs["recompile_error"] = str(e)

            #pprint.pprint(outputs)

            return outputs
        except RuntimeError as e:
            logger.error(f"per_row failed with RuntimeError: {e}")
            return {}

    logger.info("Starting dataset mapping")
    dataset2 = dataset.map(per_row, num_proc=1, load_from_cache_file=False, with_indices=True)

    for idx, r in enumerate(dataset2):
        print(f"Row {idx} {r['fname']}:")
        pprint.pprint(r['decompile'])
        print(f"Errors recompiling {idx} {r['fname']}: {r['recompile_error']}")

    logger.info("Driver completed successfully")
    return dataset2


if __name__ == "__main__":
    main()
