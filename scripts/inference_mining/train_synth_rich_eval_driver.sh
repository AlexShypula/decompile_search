#!/bin/bash
set -e

# 80-100 percentile splits
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O2_22_80_100.yaml
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O0_22_80_100.yaml

# 60-80 percentile splits
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O2_22_60_80.yaml
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O0_22_60_80.yaml

# 40-60 percentile splits
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O2_22_40_60.yaml
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O0_22_40_60.yaml

# # 20-40 percentile splits
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O2_22_20_40.yaml
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O0_22_20_40.yaml

# # 0-20 percentile splits
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O2_22_0_20.yaml
python3 scripts/evaluator.py --config_path configs/training_inference/synth_rich/eval_train_synth_rich_O0_22_0_20.yaml
