import json
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator, diff_io, exebench_dict_to_dict


def main():

    split = "test_synth"
    n = 1

    dataset = load_dataset("jordiae/exebench", split=split, trust_remote_code=True)
    dataset = dataset.select(range(n))

    def per_row(row):
        try:
            ee = ExebenchEvaluator(row)
            outputs = {
                "decompile": ee.find_decompiled_function(),
                "reference_outputs": json.dumps(ee.get_reference_outputs()),
            }
            return outputs
        except RuntimeError as e:
            print(f"Oopsy, an error occurred: {e}")
            return {}

    dataset2 = dataset.map(per_row, num_proc=28)

    # print(dataset2["reference_outputs"])
    return dataset2


if __name__ == "__main__":
    main()
