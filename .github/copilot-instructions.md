# Copilot instructions — decompile_search

Purpose: Give brief, actionable guidance so AI agents can make safe, high-value changes in this repo.

## Big picture
- Core flow: compile -> disassemble -> decompile (Ghidra exporter) -> run & compare I/O using the Exebench dataset.
- Key code: `src/utils/exebench.py` (ExebenchEvaluator), `scripts/driver.py` (orchestration), `src/GhidraFunctionCPPExporter/export.bash` (Ghidra headless frontend).

## Quick environment checklist
- Ensure Ghidra is installed and `GHIDRA_INSTALL_DIR` is set (used by `export.bash`).
- Repository loads `/workspaces/decompile_search/.dotenv` at runtime — confirm env vars there.
- Tests use `jordiae/exebench` (HF dataset); network access or cached data may be required.

## How to run important things
- Run unit/integration tests: `pytest tests/utils -q` (or `pytest -q`).
- Run the evaluation driver: check `scripts/driver.py` for usage; typical runs call `ExebenchEvaluator` across dataset rows.
- Run exporter manually (example):
  - `./src/GhidraFunctionCPPExporter/export.bash ./examples/binary` (see exporter README for options).

## Invariants and gotchas agents must preserve
- Address offset: decompilation code adds `+0x100000` before passing addresses to Ghidra — changing this affects exports (`src/utils/exebench.py`).
- Exporter outputs: tests expect a header file **and** a `.c` file where the first line contains an `#include`; missing files raise runtime errors.
- Timeouts: decompile/compile/run use default timeouts (e.g., `DEFAULT_DECOMPILE_TIMEOUT` in `src/utils/exebench.py`). Adjust with care and update tests.

## Debugging tips
- If decompilation fails, inspect `export.bash` stdout/stderr (captured by `ExebenchEvaluator`) and temporary project folders under `TMP_ROOT`.
- To reproduce locally, run the exporter on a single function/address to validate outputs before changing evaluator logic.

## PR guidance for AI edits
- Make small, test-driven changes. Update or add tests under `tests/utils` that exercise the change end-to-end.
- If you modify decompiler integration, also update `src/GhidraFunctionCPPExporter/README.md` and add an integration test that validates header/.c outputs.
- Document env requirements (Ghidra version, any required dataset access) in this file or the repo README if you add platform-specific steps.

## Useful references
- `src/utils/exebench.py` — core evaluator & decompiler invocation
- `src/GhidraFunctionCPPExporter/export.bash` & `README.md` — exporter usage and flags
- `scripts/driver.py` — orchestration/driver for evaluation runs
- `tests/utils/test_exebench.py` — example tests and dataset usage

---
If you want, I can shorten this further, include a sample `pytest -k` invocation for a specific test, or add exact snippets showing where to change timeouts or address offsets.