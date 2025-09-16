#!/bin/bash
set -e

# python3 scripts/inference.py --config_path configs/llm4decompile/inference_synth_6.7b.yaml
python3 scripts/inference.py --config_path configs/llm4decompile/inference_synth_22b.yaml
python3 scripts/inference.py --config_path configs/llm4decompile/inference_real_6.7b.yaml
# python3 scripts/inference.py --config_path configs/llm4decompile/inference_real_22b.yaml 