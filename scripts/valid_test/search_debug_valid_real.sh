#!/bin/bash


CUDA_VISIBLE_DEVICES=4 python scripts/search.py --config_path configs/valid_test/search_valid_1b_O0_ghidra.yaml


CUDA_VISIBLE_DEVICES=5 python scripts/search.py --config_path configs/valid_test/search_valid_3b_O0_ghidra.yaml

CUDA_VISIBLE_DEVICES=7 python scripts/search.py --config_path configs/valid_test/search_valid_8b_O0_ghidra.yaml

CUDA_VISIBLE_DEVICES=6 python scripts/search.py --config_path configs/valid_test/search_valid_8b_O0_breadth_ghidra.yaml
