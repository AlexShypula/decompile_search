#!/bin/bash

# Shared configuration
PREFIX=results_asm_compile_caching_no_strip
DECOMPILE_OPT_FLAGS="-O0,-O2"
STRIP_DECOMPILE_OPT_FLAGS=""
GET_REFERENCE_OUTPUTS=True
NUM_PROC=40
N=-1

# # Test synth
# N=-1
# # NUM_PROC=40 
# SPLIT=test_synth
# EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
# OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

# ## if the base directory does not exist, create it
# if [ ! -d "$EXPERIMENT_ROOT" ]; then
#     mkdir -p "$EXPERIMENT_ROOT"
# fi

# python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#   --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#   --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#   --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# # Valid synth
# N=-1
# # NUM_PROC=40 
# SPLIT=valid_synth
# EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/$SPLIT
# OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

# ## if the base directory does not exist, create it
# if [ ! -d "$EXPERIMENT_ROOT" ]; then
#     mkdir -p "$EXPERIMENT_ROOT"
# fi

# python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#   --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#   --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#   --get-reference-outputs="$GET_REFERENCE_OUTPUTS"

# # Train synth rich IO
N=-1
# NUM_PROC=40
SPLIT=train_synth_rich_io
EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/${SPLIT}_redo_failed
OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

if [ ! -d "$EXPERIMENT_ROOT" ]; then
    mkdir -p "$EXPERIMENT_ROOT"
fi

python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
  --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
  --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
  --get-reference-outputs="$GET_REFERENCE_OUTPUTS" 
  # \
  # --debug

# # # Train synth simple IO
# # N=140
# # NUM_PROC=80
# NUM_PROC=30
# N=100000
# SKIP=0
# SPLIT=train_synth_simple_io
# EXPERIMENT_ROOT=/workspaces/decompile_search/data/exebench_mining/${SPLIT}_split_1
# OUTPUT_PREFIX=$EXPERIMENT_ROOT/$PREFIX

# if [ ! -d "$EXPERIMENT_ROOT" ]; then
#     mkdir -p "$EXPERIMENT_ROOT"
# fi

# python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#   --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#   --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#   --get-reference-outputs="$GET_REFERENCE_OUTPUTS" \
#   --skip="$SKIP"


#   N=100000
#   SKIP=100000 
#   SPLIT=train_synth_simple_io
#   OUTPUT_PREFIX=$EXPERIMENT_ROOT/${SPLIT}_split_2

#   python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#     --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#     --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#     --get-reference-outputs="$GET_REFERENCE_OUTPUTS" \
#     --skip="$SKIP"

#   N=100000
#   SKIP=200000
#   SPLIT=train_synth_simple_io
#   OUTPUT_PREFIX=$EXPERIMENT_ROOT/${SPLIT}_split_3

#   python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#     --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#     --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#     --get-reference-outputs="$GET_REFERENCE_OUTPUTS" \
#     --skip="$SKIP"

#   N=100000
#   SKIP=300000
#   SPLIT=train_synth_simple_io
#   OUTPUT_PREFIX=$EXPERIMENT_ROOT/${SPLIT}_split_4

#   python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#     --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#     --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#     --get-reference-outputs="$GET_REFERENCE_OUTPUTS" \
#     --skip="$SKIP"

#   N=100000
#   SKIP=400000
#   SPLIT=train_synth_simple_io
#   OUTPUT_PREFIX=$EXPERIMENT_ROOT/${SPLIT}_split_5

#   python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#     --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#     --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#     --get-reference-outputs="$GET_REFERENCE_OUTPUTS" \
#     --skip="$SKIP"

#   N=-1
#   SKIP=500000
#   SPLIT=train_synth_simple_io
#   OUTPUT_PREFIX=$EXPERIMENT_ROOT/${SPLIT}_split_6

#   python scripts/driver.py --split "$SPLIT" -n "$N" --num-proc "$NUM_PROC" --output-prefix "$OUTPUT_PREFIX" \
#     --decompile-opt-flags="$DECOMPILE_OPT_FLAGS" \
#     --strip-decompile-opt-flags="$STRIP_DECOMPILE_OPT_FLAGS" \
#     --get-reference-outputs="$GET_REFERENCE_OUTPUTS" \
#     --skip="$SKIP"