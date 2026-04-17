#!/bin/bash

# Training script for Llama-3.2-3B-Instruct models
# /workspaces/decompile_search/configs/training
# |-- edit_basic_train_real_simple_io_O0_22b_llama3B.yaml
# |-- edit_with_asm_train_real_simple_io_O0_22b_llama3B.yaml
# `-- edit_with_ghidra_train_real_simple_io_O0_22b_llama3B.yaml

# For multi-GPU training with Transformers/TRL, accelerate launch is recommended
# It provides better optimization and memory management than torchrun

# # Basic edit training
# accelerate launch --num_processes=8 src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama3B.yaml

# # ASM edit training  
# accelerate launch --num_processes=8 src/training/trainer.py --mode sft --config configs/training/edit_with_asm_train_real_simple_io_O0_22b_llama3B.yaml

# Ghidra edit training
# accelerate launch --num_processes=4 src/training/trainer.py --mode sft --config configs/training/edit_with_ghidra_train_real_simple_io_O0_22b_llama3B.yaml --resume_from_checkpoint True

accelerate launch --num_processes=4 src/training/trainer.py --mode sft --config /workspaces/decompile_search/configs/training/edit_with_ghidra_train_real_simple_io_O0_O2_22b_llama3B.yaml

# Alternative launch methods:
# 
# 1. Auto-detect GPUs (recommended):
# accelerate launch src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama3B.yaml
#
# 2. Specific GPU count:
# accelerate launch --num_processes=4 src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama3B.yaml
#
# 3. Using torchrun (alternative):
# torchrun --nproc_per_node=8 src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama3B.yaml
