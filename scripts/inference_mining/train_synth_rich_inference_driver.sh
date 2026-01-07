#!/bin/bash
set -e

# Base directory
BASE_DIR="/workspaces/decompile_search"
CONFIG_DIR="${BASE_DIR}/configs/training_inference/synth_rich"

# Define all config files in order (80-100, 60-80, 40-60, 20-40, 0-20)
# "train_synth_rich_O2_22_80_100.yaml"
CONFIGS=(
    "train_synth_rich_O0_22_80_100.yaml"
    "train_synth_rich_O2_22_60_80.yaml"
    "train_synth_rich_O0_22_60_80.yaml"
    "train_synth_rich_O2_22_40_60.yaml"
    "train_synth_rich_O0_22_40_60.yaml"
    "train_synth_rich_O2_22_20_40.yaml"
    "train_synth_rich_O0_22_20_40.yaml"
    "train_synth_rich_O2_22_0_20.yaml"
    "train_synth_rich_O0_22_0_20.yaml"
)

# First, validate all config files exist
echo "=== Validating all config files exist ==="
for config in "${CONFIGS[@]}"; do
    config_path="${CONFIG_DIR}/${config}"
    if [[ ! -f "$config_path" ]]; then
        echo "ERROR: Config file not found: $config_path"
        exit 1
    else
        echo "✓ Found: $config_path"
    fi
done

echo -e "\n=== All config files validated successfully! ==="
echo -e "\n=== Starting inference runs ==="

# Now run inference for each config
for config in "${CONFIGS[@]}"; do
    config_path="${CONFIG_DIR}/${config}"
    
    # Extract optimization level and percentile range for better logging
    if [[ $config == *"O0"* ]]; then
        opt_level="O0"
    else
        opt_level="O2"
    fi
    
    if [[ $config == *"80_100"* ]]; then
        percentile="80-100"
    elif [[ $config == *"60_80"* ]]; then
        percentile="60-80"
    elif [[ $config == *"40_60"* ]]; then
        percentile="40-60"
    elif [[ $config == *"20_40"* ]]; then
        percentile="20-40"
    elif [[ $config == *"0_20"* ]]; then
        percentile="0-20"
    fi
    
    echo -e "\n--- Running ${opt_level} inference for ${percentile} percentile splits ---"
    echo "Config: $config_path"
    
    cd "$BASE_DIR"
    python3 scripts/inference.py --config_path "$config_path"
    
    echo "✓ Completed ${opt_level} inference for ${percentile} percentile splits"
done

echo -e "\n=== All inference runs completed successfully! ==="