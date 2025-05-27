import json
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator, diff_io, exebench_dict_to_dict


def main():

    split = "test_synth"
    n = 2

    dataset = load_dataset("jordiae/exebench", split=split, trust_remote_code=True)
    dataset = dataset.select([1])

    def per_row(row):
        try:
            ee = ExebenchEvaluator(row)

            # Step 1: First compile the function for decompilation with specified optimization level
            binary_path = ee.compile_for_decompilation(optimize_level="-O0")
            
            # Step 2: Then decompile the compiled binary
            decompile = ee.decompile_exebench_function(binary_path)
            assert decompile is not None

            import pprint
            pprint.pprint(decompile)

            print(f"before compile_results {decompile['source']}")
            try:
                code = decompile["header"] + "\n" + decompile["source"]
                print(code)
                open("/tmp/code.c", "w").write(code)
                compile_results = ee.compile_decompiled(decompiled_func=code)
            except RuntimeError as e:
                print(f"Exception when compiling: {e} {type(e).__name__}")
                compile_results = None
            print(f"compile_results {compile_results}")

            outputs = {
                "decompile": decompile,
                # "reference_outputs": json.dumps(ee.get_reference_outputs()),
            }
            return outputs
        except RuntimeError as e:
            print(f"per_row: Oopsy, an error occurred: {e}")
            return {}

    dataset2 = dataset.map(per_row, num_proc=28, load_from_cache_file=False)

    # print(dataset2["reference_outputs"])
    return dataset2


if __name__ == "__main__":
    main()
