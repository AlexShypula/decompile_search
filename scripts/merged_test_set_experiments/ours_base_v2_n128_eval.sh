#!/bin/bash
# Ours Base Merged V2 N=128 Evaluation - Run sequentially

CONFIG_DIR="/workspaces/decompile_search/configs/test_experiments/ours_base_merged_v2/eval"

# Stripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O0_128.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_real_O2_128.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O0_128.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/stripped/eval_test_synth_O2_128.yaml"

# Unstripped
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O0_128.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_real_O2_128.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O0_128.yaml"
python scripts/evaluator.py --config_path "${CONFIG_DIR}/unstripped/eval_test_synth_O2_128.yaml"

echo "All ours_base_merged_v2 N=128 evaluations completed"
