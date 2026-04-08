#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG_DIR="$REPO_ROOT/configs/identifier_mapping"

echo "=== Running identifier mapping for test sets ==="
python "$SCRIPT_DIR/driver_decomp_identifier.py" --config "$CONFIG_DIR/map_test_sets.yaml"

echo ""
echo "=== Running identifier mapping for valid sets ==="
python "$SCRIPT_DIR/driver_decomp_identifier.py" --config "$CONFIG_DIR/map_valid_sets.yaml"

echo ""
echo "=== Running identifier mapping for train sets ==="
python "$SCRIPT_DIR/driver_decomp_identifier.py" --config "$CONFIG_DIR/map_train_sets.yaml"

echo ""
echo "=== All identifier mapping runs complete ==="
