#!/bin/bash
set -e


# python3 scripts/evaluator.py --config_path configs/training_inference/eval_train_real_simple_O0_22.yaml
# python3 scripts/evaluator.py --config_path configs/training_inference/eval_train_real_simple_O2_22.yaml


# python3 scripts/evaluator.py --config_path configs/training_inference/eval_train_real_simple_O0_6.7.yaml
python3 scripts/evaluator.py --config_path configs/training_inference/eval_train_real_simple_O2_6.7.yaml

