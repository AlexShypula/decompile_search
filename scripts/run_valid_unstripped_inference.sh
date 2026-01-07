#!/bin/bash

# Run all 4 valid inference tasks in parallel

python scripts/inference.py --config_path configs/training_inference/stripped_inference/valid/valid_real_O0.yaml &
python scripts/inference.py --config_path configs/training_inference/stripped_inference/valid/valid_real_O2.yaml &
python scripts/inference.py --config_path configs/training_inference/stripped_inference/valid/valid_synth_O0.yaml &
python scripts/inference.py --config_path configs/training_inference/stripped_inference/valid/valid_synth_O2.yaml &

wait
echo "All inference tasks completed!"

