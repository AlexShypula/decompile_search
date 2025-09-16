import os
import json
import argparse

def convert_json_to_jsonl(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.endswith('.json') and not fname.endswith('.jsonl'):
                json_path = os.path.join(dirpath, fname)
                jsonl_path = os.path.splitext(json_path)[0] + '.jsonl'
                print(f"Converting {json_path} -> {jsonl_path}")
                try:
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                    # If the data is a dict, wrap in a list for jsonl
                    if isinstance(data, dict):
                        data = [data]
                    with open(jsonl_path, 'w') as f:
                        for row in data:
                            f.write(json.dumps(row) + '\n')
                except Exception as e:
                    print(f"Failed to convert {json_path}: {e}")

if __name__ == "__main__":
    # Change this to your results root directory
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default=".")
    args = parser.parse_args()
    convert_json_to_jsonl(args.root_dir)