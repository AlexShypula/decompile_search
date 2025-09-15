#!/bin/bash

# Shared configuration
PREFIX=results_asm_compile_caching_no_strip
DECOMPILE_OPT_FLAGS="-O0,-O2"
STRIP_DECOMPILE_OPT_FLAGS=""
GET_REFERENCE_OUTPUTS=True
NUM_PROC=20

# Test real
N=-1
# NUM_PROC=40 
SPLIT=test_real
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# Valid real
N=-1
# NUM_PROC=40 
SPLIT=valid_real
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# Train real simple IO
N=-1
# NUM_PROC=40 
SPLIT=train_real_simple_io
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS"