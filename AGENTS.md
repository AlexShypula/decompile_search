# AGENTS.md

## Project Overview

This repository benchmarks decompilation quality by compiling C code, disassembling binaries, decompiling with Ghidra, executing ExeBench I/O tests, and scoring similarity.

Key components:
- `src/utils/exebench.py` - orchestration for compile, decompile, run, and cache.
- `src/GhidraFunctionCPPExporter/` - custom Ghidra exporter that emits per-function C and headers.
- `scripts/driver.py` - config-driven evaluation over datasets.
- `scripts/inference.py` - LLM inference over decompiled C or disassembly.
- `configs/` - evaluation and inference configs.

## Setup Commands

This repo uses Python scripts plus system tools (gcc/objdump) and Ghidra.

### System dependencies (devcontainer)
The devcontainer already installs build tools, Java 21, and Ghidra. It also sets:
- `GHIDRA_INSTALL_DIR=/opt/ghidra`

### Python environment
No pinned requirements file is present. Create a venv and install the packages used by the scripts you run.

Minimal evaluation dependencies (from imports in `scripts/driver.py`):
```bash
python -m venv .venv
source .venv/bin/activate
pip install datasets pandas joblib tqdm
```

Inference dependencies (adds YAML + vLLM):
```bash
pip install pyyaml vllm
```

### Environment variables
The runtime reads a `.dotenv` file at repo root. Ensure it sets:
- `GHIDRA_INSTALL_DIR` (path to Ghidra install)
- `TMP_ROOT` (temporary dir for Ghidra projects)

Do not commit secrets or local paths in `.dotenv`.

## Development Workflow

### Evaluate on ExeBench
```bash
python scripts/driver.py --config configs/eval_debug_test_synth.yaml --limit 5
```

### Run the Ghidra exporter directly
```bash
./src/GhidraFunctionCPPExporter/export.bash /path/to/binary
./src/GhidraFunctionCPPExporter/export.bash /path/to/binary address_set_str "0x1124c0"
```

### LLM inference
```bash
python scripts/inference.py --config your_config.yaml
```

## Testing Instructions

Primary tests live in `tests/utils/test_exebench.py`.

Run all tests:
```bash
pytest tests/utils/test_exebench.py -v
```

Run a single test:
```bash
pytest tests/utils/test_exebench.py::TestExebenchEvaluator::test_decompiled_output_matches_reference -v
```

Run only synthetic tests:
```bash
pytest -k synth -q
```

## Code Style

No formatter or lint configuration is defined in-repo. Follow existing style and keep changes localized.

## Build and Deployment

This repository is script-driven; no build artifacts are produced beyond evaluation outputs and caches.

Outputs and caches:
- ExeBench cache root: `/workspaces/decompile_search/data/exebench_cache/`
- Temporary Ghidra projects: `TMP_ROOT` (from `.dotenv`)

## Critical Project Invariants

- Function addresses passed to Ghidra are offset by `+0x100000`. Changing this breaks exports.
- Ghidra exporter must emit both a `.c` and header file, and the first line of `.c` must be `#include`.
- Default timeouts in `src/utils/exebench.py` are tuned for Ghidra; change carefully.
- Builtin libc function renaming in `ExebenchEvaluator` avoids linker conflicts; keep list consistent.

## Pull Request Guidelines

- Evaluator changes should update tests in `tests/utils/test_exebench.py`.
- Exporter changes should verify `.c` + header output and update `src/GhidraFunctionCPPExporter/README.md`.
- If timeouts change, update both code comments in `src/utils/exebench.py` and documentation.
- For inference or model changes, test with a small config first (e.g. `--limit 2`).

## Debugging Tips

- Decompilation timeouts: inspect `TMP_ROOT` for leftover Ghidra projects and check stored stderr in results.
- Missing `#include` in exported `.c` files will cause evaluator failures.
- Real dataset splits may fail to compile or run due to libc dependencies; consider `SKIP_REAL_TESTS=True` in tests.
