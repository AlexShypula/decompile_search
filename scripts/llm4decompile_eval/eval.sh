#!/bin/bash
set -e

python3 scripts/evaluator.py --config_path configs/llm4decompile/eval_real_22b.yaml 
python3 scripts/evaluator.py --config_path configs/llm4decompile/eval_synth_6.7b.yaml
python3 scripts/evaluator.py --config_path configs/llm4decompile/eval_synth_22b.yaml
python3 scripts/evaluator.py --config_path configs/llm4decompile/eval_real_6.7b.yaml
