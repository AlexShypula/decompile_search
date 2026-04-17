#!/bin/bash
set -e

# python3 scripts/inference.py --config_path configs/valid_test/valid_real_O0_22.yaml

# python3 scripts/inference.py --config_path configs/valid_test/valid_real_O2_22.yaml

# python3 scripts/inference.py --config_path configs/valid_test/valid_real_O0_6.7.yaml

# python3 scripts/inference.py --config_path configs/valid_test/valid_real_O2_6.7.yaml

# python3 scripts/inference.py --config_path configs/valid_test/valid_real_O0_22_n128.yaml

# python3 scripts/inference.py --config_path configs/valid_test/valid_real_O2_22_n128.yaml

python3 scripts/inference.py --config_path configs/valid_test/valid_real_strip_O0_22.yaml

python3 scripts/inference.py --config_path configs/valid_test/valid_real_strip_O2_22.yaml