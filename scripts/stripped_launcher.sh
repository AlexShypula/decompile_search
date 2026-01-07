#!/bin/bash
# Launcher script for stripped inference across 6 GPUs (2-7)
# Priority jobs (train_real, synth_rich) run first, then synth_simple splits

set -e

CONFIG_DIR="/workspaces/decompile_search/configs/training_inference/stripped_inference"
SCRIPT="/workspaces/decompile_search/scripts/inference.py"

echo "Starting stripped inference jobs on GPUs 2-7..."
echo "Priority: train_real (GPUs 2-3), synth_rich (GPUs 4-7)"
echo ""

# GPU 2: train_real O0 (priority) → synth_simple O0 splits 1,4,7,10
(
    echo "[GPU 2] Starting train_real_O0_split_1 (priority)..."
    python $SCRIPT --config_path $CONFIG_DIR/gpu_2/train_real_O0_split_1.yaml && \
    echo "[GPU 2] Starting synth_simple_O0_split_1..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_2/synth_simple_O0_split_1.yaml && \
    echo "[GPU 2] Starting synth_simple_O0_split_4..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_2/synth_simple_O0_split_4.yaml && \
    echo "[GPU 2] Starting synth_simple_O0_split_7..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_2/synth_simple_O0_split_7.yaml && \
    echo "[GPU 2] Starting synth_simple_O0_split_10..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_2/synth_simple_O0_split_10.yaml && \
    echo "[GPU 2] All jobs completed!"
) &

# GPU 3: train_real O2 (priority) → synth_simple O2 splits 1,4,7,10
(
    echo "[GPU 3] Starting train_real_O2_split_1 (priority)..."
    python $SCRIPT --config_path $CONFIG_DIR/gpu_3/train_real_O2_split_1.yaml && \
    echo "[GPU 3] Starting synth_simple_O2_split_1..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_3/synth_simple_O2_split_1.yaml && \
    echo "[GPU 3] Starting synth_simple_O2_split_4..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_3/synth_simple_O2_split_4.yaml && \
    echo "[GPU 3] Starting synth_simple_O2_split_7..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_3/synth_simple_O2_split_7.yaml && \
    echo "[GPU 3] Starting synth_simple_O2_split_10..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_3/synth_simple_O2_split_10.yaml && \
    echo "[GPU 3] All jobs completed!"
) &

# GPU 4: synth_rich O0 split 1 (priority) → synth_simple O0 splits 2,5,8
(
    echo "[GPU 4] Starting synth_rich_O0_split_1 (priority)..."
    python $SCRIPT --config_path $CONFIG_DIR/gpu_4/synth_rich_O0_split_1.yaml && \
    echo "[GPU 4] Starting synth_simple_O0_split_2..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_4/synth_simple_O0_split_2.yaml && \
    echo "[GPU 4] Starting synth_simple_O0_split_5..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_4/synth_simple_O0_split_5.yaml && \
    echo "[GPU 4] Starting synth_simple_O0_split_8..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_4/synth_simple_O0_split_8.yaml && \
    echo "[GPU 4] All jobs completed!"
) &

# GPU 5: synth_rich O2 split 1 (priority) → synth_simple O2 splits 2,5,8
(
    echo "[GPU 5] Starting synth_rich_O2_split_1 (priority)..."
    python $SCRIPT --config_path $CONFIG_DIR/gpu_5/synth_rich_O2_split_1.yaml && \
    echo "[GPU 5] Starting synth_simple_O2_split_2..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_5/synth_simple_O2_split_2.yaml && \
    echo "[GPU 5] Starting synth_simple_O2_split_5..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_5/synth_simple_O2_split_5.yaml && \
    echo "[GPU 5] Starting synth_simple_O2_split_8..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_5/synth_simple_O2_split_8.yaml && \
    echo "[GPU 5] All jobs completed!"
) &

# GPU 6: synth_rich O0 split 2 (priority) → synth_simple O0 splits 3,6,9
(
    echo "[GPU 6] Starting synth_rich_O0_split_2 (priority)..."
    python $SCRIPT --config_path $CONFIG_DIR/gpu_6/synth_rich_O0_split_2.yaml && \
    echo "[GPU 6] Starting synth_simple_O0_split_3..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_6/synth_simple_O0_split_3.yaml && \
    echo "[GPU 6] Starting synth_simple_O0_split_6..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_6/synth_simple_O0_split_6.yaml && \
    echo "[GPU 6] Starting synth_simple_O0_split_9..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_6/synth_simple_O0_split_9.yaml && \
    echo "[GPU 6] All jobs completed!"
) &

# GPU 7: synth_rich O2 split 2 (priority) → synth_simple O2 splits 3,6,9
(
    echo "[GPU 7] Starting synth_rich_O2_split_2 (priority)..."
    python $SCRIPT --config_path $CONFIG_DIR/gpu_7/synth_rich_O2_split_2.yaml && \
    echo "[GPU 7] Starting synth_simple_O2_split_3..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_7/synth_simple_O2_split_3.yaml && \
    echo "[GPU 7] Starting synth_simple_O2_split_6..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_7/synth_simple_O2_split_6.yaml && \
    echo "[GPU 7] Starting synth_simple_O2_split_9..." && \
    python $SCRIPT --config_path $CONFIG_DIR/gpu_7/synth_simple_O2_split_9.yaml && \
    echo "[GPU 7] All jobs completed!"
) &

echo "All GPU jobs launched in background. Waiting for completion..."
wait
echo ""
echo "========================================="
echo "All inference jobs completed successfully!"
echo "========================================="

