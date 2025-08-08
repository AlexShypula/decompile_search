#!/bin/bash

# Shared configuration
PREFIX=results_asm_compile_caching_strip
DECOMPILE_OPT_FLAGS=""
STRIP_DECOMPILE_OPT_FLAGS="-O0,-O2"
GET_REFERENCE_OUTPUTS=False
NUM_PROC=40

# Test synth
N=-1
# NUM_PROC=40 
SPLIT=test_synth
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

## if the base directory does not exist, create it
if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# Valid synth
N=-1
# NUM_PROC=40 
SPLIT=valid_synth
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

## if the base directory does not exist, create it
if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# Train synth rich IO
N=-1
# NUM_PROC=40
SPLIT=train_synth_rich_io
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# # Train synth simple IO
# N=140
# NUM_PROC=80
# SPLIT=train_synth_simple_io_debug
# EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
# OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

# if [ ! -d "$EXPERIMENT_ROOT" ]; then
#     mkdir -p "$EXPERIMENT_ROOT"
# fi

# python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#   --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#   --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS"
