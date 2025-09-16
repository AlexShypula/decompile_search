#!/bin/bash
set -e

python3 scripts/inference.py --config_path configs/training_inference/train_real_simple_O0_22.yaml

python3 scripts/inference.py --config_path configs/training_inference/train_real_simple_O2_22.yaml

python3 scripts/inference.py --config_path configs/training_inference/train_real_simple_O0_6.7.yaml

python3 scripts/inference.py --config_path configs/training_inference/train_real_simple_O2_6.7.yaml