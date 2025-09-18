#!/bin/bash

# Training script for Llama-3.1-8B-Instruct models
# /workspaces/decompile_search/configs/training
# |-- edit_basic_train_real_simple_io_O0_22b_llama8B.yaml
# |-- edit_with_asm_train_real_simple_io_O0_22b_llama8B.yaml
# `-- edit_with_ghidra_train_real_simple_io_O0_22b_llama8B.yaml

# For multi-GPU training with Transformers/TRL, accelerate launch is recommended
# It provides better optimization and memory management than torchrun



# Ghidra edit training
accelerate launch --num_processes=6 --mixed_precision bf16 src/training/trainer.py --mode sft --config configs/training/edit_with_ghidra_train_real_simple_io_O0_22b_llama8B.yaml --resume_from_checkpoint True

# ASM edit training  
accelerate launch --num_processes=6 --mixed_precision bf16 src/training/trainer.py --mode sft --config configs/training/edit_with_asm_train_real_simple_io_O0_22b_llama8B.yaml --resume_from_checkpoint True

# Basic edit training
accelerate launch --num_processes=6 --mixed_precision bf16 src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama8B.yaml --resume_from_checkpoint True

# accelerate launch --config_file configs/training/fsdp_cp.yaml src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama8B.yaml

#accelerate launch --config_file configs/training/fsdp_cp.yaml src/training/trainer.py --mode sft --config configs/training/edit_with_asm_train_real_simple_io_O0_22b_llama8B.yaml


#accelerate launch --config_file configs/training/fsdp_cp.yaml src/training/trainer.py --mode sft --config configs/training/edit_with_ghidra_train_real_simple_io_O0_22b_llama8B.yaml

# Alternative launch methods:
# 
# 1. Auto-detect GPUs (recommended):
# accelerate launch src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama8B.yaml
#
# 2. Specific GPU count:
# accelerate launch --num_processes=4 src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama8B.yaml
#
# 3. Using torchrun (alternative):
# torchrun --nproc_per_node=8 src/training/trainer.py --mode sft --config configs/training/edit_basic_train_real_simple_io_O0_22b_llama8B.yaml
