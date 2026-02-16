# Copilot Instructions — decompile_search

This document guides AI agents to make safe, productive changes in this decompilation evaluation framework.

## Architecture Overview

**Purpose**: Benchmark decompilation quality by comparing I/O behavior of original binaries versus decompiled C code.

**Core pipeline**:
1. **Compile** binary with optimization flags (-O0, -O2, etc.)
2. **Disassemble** using objdump
3. **Decompile** using Ghidra's custom C++ exporter (function-level precision)
4. **Execute** against ExeBench test cases and compare outputs
5. **Score** using normalized edit distance metrics (C-code & ASM similarity)

**Key components**:
- [ExebenchEvaluator](src/utils/exebench.py#L576): Core orchestrator for compile/decompile/run workflow
- [VLLMSampler](src/models/vllm_sampler.py): LLM-based code generation from decompiled/ASM inputs
- [GhidraFunctionCPPExporter](src/GhidraFunctionCPPExporter): Custom Ghidra script for selective function export
- [driver.py](scripts/driver.py#L40): Config-driven evaluation harness for dataset processing
- [inference.py](scripts/inference.py): Generates C code using LLMs trained on ExeBench

## Environment Setup

**Required**:
- `GHIDRA_INSTALL_DIR`: Path to Ghidra installation (used by [export.bash](src/GhidraFunctionCPPExporter/export.bash#L70))
- `.dotenv` file: Runtime loads `/workspaces/decompile_search/.dotenv` for `TMP_ROOT`, `GHIDRA_INSTALL_DIR`, etc.
- HuggingFace dataset access: Tests use `jordiae/exebench` (splits: test_synth, test_real, valid_real, valid_synth)

**Key paths**:
- Cache root: `DEFAULT_CACHE_ROOT = "/workspaces/decompile_search/data/exebench_cache/"` (modify in [exebench.py:51](src/utils/exebench.py#L51))
- Temp files: `TMP_ROOT` from env, defaults to `/tmp/` (used for Ghidra projects)

## Critical Patterns & Invariants

**Address offsets**: Decompiler adds `+0x100000` to function addresses before passing to Ghidra ([exebench.py:1359](src/utils/exebench.py#L1359)). This makes addresses compatible with Ghidra's address space. Changing this breaks all exports.

**Exporter output validation**: Tests expect **both** a header file and a `.c` file where the first line contains `#include`. Missing either file raises runtime errors. See [GhidraFunctionCPPExporter/README.md](src/GhidraFunctionCPPExporter/README.md#L6).

**Timeouts** (in src/utils/exebench.py):
- `DEFAULT_DECOMPILE_TIMEOUT=300`: Ghidra exports can be slow; 5-min default often needed
- `DEFAULT_COMPILE_TIMEOUT=30`: C compilation timeout
- `DEFAULT_RUN_TIMEOUT=30`: Test execution timeout
Adjust carefully—timeouts propagate through driver.py's multiprocessing calls.

**Builtin function renaming**: ExebenchEvaluator renames C standard library references (printf, malloc, strlen, etc.) to avoid linker conflicts ([exebench.py:117](src/utils/exebench.py#L117)). List is in `BUILTIN_FUNCTIONS` dict ([exebench.py:85](src/utils/exebench.py#L85)).

**Cache system**: Storage cache (filesystem) and execution cache (in-memory) tracked via hit/miss counters. Clearing cache: `evaluator.clear_cache()`. Full cache reset happens per-row in driver.py ([driver.py:306](scripts/driver.py#L306)).

## Common Workflows

**Run tests**:
```bash
pytest tests/utils/test_exebench.py -v            # Full test suite
pytest tests/utils/test_exebench.py::TestExebenchEvaluator::test_decompiled_output_matches_reference -v
pytest -k synth -q                                  # Run only synthetic tests
```

**Evaluate on ExeBench dataset**:
```bash
python scripts/driver.py --config configs/eval_debug_test_synth.yaml --limit 5
```
See [eval_template.yaml](configs/eval_template.yaml) for config schema: `input_jsonl`, `output_dir`, `generations_column`, `data_type` (synthetic/real), `compiler_flags`, `limit`.

**Run Ghidra exporter directly**:
```bash
./src/GhidraFunctionCPPExporter/export.bash /path/to/binary                    # Export all
./src/GhidraFunctionCPPExporter/export.bash /path/to/binary address_set_str "0x1124c0"  # Specific function
```

**LLM inference** (from decompiled code):
```bash
python scripts/inference.py --config your_config.yaml
```
Input column options: `decompile.source` (decompiled C), `disassembly` (ASM). See [inference.py:154](scripts/inference.py#L154) for prompt formats.

## Important Code Patterns

**Test fixtures**: [test_exebench.py:25](tests/utils/test_exebench.py#L25) shows how to load ExeBench rows:
```python
dataset = load_dataset('jordiae/exebench', split='test_synth', trust_remote_code=True)
evaluator = ExebenchEvaluator(dataset[0])
ref_outputs = evaluator.get_reference_outputs(data_type='synthetic', test_case_idx=0)
```

**Parallel evaluation**: [driver.py:540](scripts/driver.py#L540) uses joblib.Parallel. Each row is processed via `process_single_row()` which returns a dict with success/error/timing info.

**Multiprocessing pattern**: Config-driven parallelism in driver.py ([driver.py:500](scripts/driver.py#L500)). Set `--num_workers` for pool size; rows are shuffled via `--shuffle`.

## Gotchas & Debugging

**Decompilation timeout failures**: Check `TMP_ROOT` for leftover Ghidra projects. ExebenchEvaluator captures export.bash stdout/stderr in result dict (`decompile_error_<opt_level>`). Inspect these for Ghidra/Java issues.

**Missing includes in .c file**: Ghidra exporter must generate `#include "header.h"` as first line of .c. If missing, `_populate_struct_from_exebench_row()` fails. Check exporter's `-preScript` args.

**Cache conflicts**: If same binary+function is evaluated twice with different flags, cache keys may collide. See [exebench.py:576](src/utils/exebench.py#L576) for cache key generation.

**Dataset splits**: `test_synth` has synthetic binaries; `test_real` has real-world binaries. Some real binaries may fail to compile or run due to libc dependencies. Use `SKIP_REAL_TESTS=True` in test imports if needed ([test_exebench.py:18](tests/utils/test_exebench.py#L18)).

## PR Checklist

- [ ] For evaluator changes: add/update tests in [tests/utils/test_exebench.py](tests/utils/test_exebench.py) covering both synthetic and real cases
- [ ] For Ghidra exporter changes: verify `.c` and header file are generated; update [src/GhidraFunctionCPPExporter/README.md](src/GhidraFunctionCPPExporter/README.md)
- [ ] For config/infrastructure changes: document env vars in `.dotenv` or README
- [ ] If timeout defaults change: note in this file and as comments in [src/utils/exebench.py:46-50](src/utils/exebench.py#L46-L50)
- [ ] For model or inference changes: test on a small config first (e.g., `--limit 2`) to catch early failures

---

**Last updated**: Feb 2026. For clarifications on architecture, refer to README.md or contact the maintainers.