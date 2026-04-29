#!/usr/bin/env python3
"""Generate per-binary YAML configs and a driver script from a manifest.jsonl.

Usage:
    python scripts/generate_corpus_configs.py \
        --manifest pipeline_output/decompilation_corpus/manifest.jsonl \
        --config-dir configs/corpus \
        --output-dir pipeline_output/corpus_results \
        --driver-script scripts/run_corpus_pipeline.sh
"""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

TEMPLATE = """\
# {comment}

binary_path: "{binary_path}"
output_dir: "{output_dir}"
stripped: true
decompile_column: "strip_decompile_-O0"
extract_original_bytes: true

model_name: "/workspaces/decompile_search/data/models/jan_experiments/stripped_unstripped_22b_unstripped_stop/checkpoint-4170"
inference_devices: "{inference_devices}"
tensor_parallel_size: {tensor_parallel_size}
max_model_len: 8192
gpu_memory_utilization: 0.9
num_samples: 32
temperature: 0.7
top_p: 0.9
max_tokens: 4096
stop_sequences: ["#", "\\n\\n\\n"]
max_batch_size: 32
add_header_to_prompt: true
opt_level: "{opt_level}"

compiler_flags: "{compiler_flags}"
eval_stripped_bytes: true
n_jobs: 4

logprob_alpha: 0.6
verifier_model_path: "/workspaces/decompile_search/data/models/verifier-late-december/O0_O2_32b_classifier_big_object_corrected_stripped/checkpoint-9200"
verifier_devices: "{verifier_devices}"

debug: false
stages:
  - prepare
  - infer
  - evaluate
  - rerank
  - merge
"""


def sanitize_name(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_-]', '_', name).strip('_').lower()


def derive_compiler_flags(entry: dict) -> str:
    flags = entry.get("flags", "").strip()
    bits = entry.get("bits", 64)
    etype = entry.get("type", "executable")

    parts = []

    if bits == 32 and "-m32" not in flags:
        parts.append("-m32")

    if flags:
        parts.append(flags)
    else:
        parts.append("-O2")

    if "-fno-inline" not in " ".join(parts):
        parts.append("-fno-inline")
    if "-fno-builtin" not in " ".join(parts):
        parts.append("-fno-builtin")

    combined = " ".join(parts)

    if etype == "relocatable" and "-c" in combined:
        combined = combined.replace(" -c", "")

    if "-lm" not in combined:
        combined += " -lm"

    return combined


def derive_opt_level(flags: str) -> str:
    if "-O3" in flags:
        return "O3"
    if "-O2" in flags:
        return "O2"
    if "-O1" in flags:
        return "O1"
    return "O0"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="Path to manifest.jsonl")
    parser.add_argument("--corpus-dir", default=None,
                        help="Root dir containing binaries (default: manifest parent dir)")
    parser.add_argument("--config-dir", default="configs/corpus",
                        help="Where to write per-binary YAML configs")
    parser.add_argument("--output-dir", default="pipeline_output/corpus_results",
                        help="Base output dir for pipeline results")
    parser.add_argument("--driver-script", default="scripts/run_corpus_pipeline.sh",
                        help="Path for the generated driver script")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of parallel GPU workers (default: 4)")
    parser.add_argument("--gpus-per-worker", type=int, default=2,
                        help="GPUs per worker (default: 2)")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else manifest_path.parent
    config_dir = Path(args.config_dir)
    output_base = Path(args.output_dir)

    config_dir.mkdir(parents=True, exist_ok=True)

    num_workers = args.num_workers
    gpus_per_worker = args.gpus_per_worker

    gpu_assignments = []
    for w in range(num_workers):
        start = w * gpus_per_worker
        gpus = ",".join(str(start + g) for g in range(gpus_per_worker))
        gpu_assignments.append(gpus)

    with open(manifest_path) as f:
        entries = [json.loads(l) for l in f if l.strip()]

    # ── Strip all binaries ──────────────────────────────────────────────
    print(f"\n=== Stripping {len(entries)} binaries ===")
    stripped_dir = corpus_dir / "stripped"
    stripped_dir.mkdir(parents=True, exist_ok=True)

    stripped_map: dict[str, Path] = {}
    for entry in entries:
        rel_binary = entry["binary"]
        original = corpus_dir / rel_binary

        if not original.exists():
            print(f"  WARNING: binary not found: {original}")
            continue

        dest_parent = stripped_dir / Path(rel_binary).parent
        dest_parent.mkdir(parents=True, exist_ok=True)

        stem = original.stem
        suffix = original.suffix
        stripped_name = f"{stem}_stripped{suffix}"
        stripped_path = dest_parent / stripped_name

        if not stripped_path.exists() or stripped_path.stat().st_mtime < original.stat().st_mtime:
            shutil.copy2(original, stripped_path)
            subprocess.run(["strip", str(stripped_path)], check=True)
            print(f"  stripped: {stripped_path}")
        else:
            print(f"  exists:   {stripped_path}")

        stripped_map[rel_binary] = stripped_path

    # ── Generate configs pointing to stripped binaries ───────────────────
    print(f"\n=== Generating configs ===")
    config_paths = []

    for idx, entry in enumerate(entries):
        rel_binary = entry["binary"]
        if rel_binary not in stripped_map:
            continue

        binary_path = stripped_map[rel_binary]

        worker_id = idx % num_workers
        gpu_str = gpu_assignments[worker_id]

        safe_name = sanitize_name(Path(rel_binary).stem)
        project = sanitize_name(entry.get("project", "unknown"))
        config_name = f"{project}__{safe_name}.yaml"

        per_output_dir = output_base / project / safe_name
        compiler_flags = derive_compiler_flags(entry)
        opt_level = derive_opt_level(entry.get("flags", ""))
        bits = entry.get("bits", 64)
        arch = entry.get("arch", "x86-64")
        etype = entry.get("type", "executable")
        comment = (f"{Path(rel_binary).name} (stripped) — {etype} {arch} {bits}-bit, "
                   f"flags: {entry.get('flags', 'default')}")

        config_text = TEMPLATE.format(
            comment=comment,
            binary_path=str(binary_path.resolve()),
            output_dir=str(per_output_dir),
            opt_level=opt_level,
            compiler_flags=compiler_flags,
            inference_devices=gpu_str,
            tensor_parallel_size=gpus_per_worker,
            verifier_devices=gpu_str,
        )

        config_path = config_dir / config_name
        config_path.write_text(config_text)
        config_paths.append((str(config_path), worker_id))
        print(f"  wrote {config_path}  [worker {worker_id}, GPUs {gpu_str}]")

    # Group configs by worker
    worker_configs: dict[int, list[str]] = {w: [] for w in range(num_workers)}
    for cp, wid in config_paths:
        worker_configs[wid].append(cp)

    # Generate per-worker scripts
    driver_dir = Path(args.driver_script).parent
    driver_dir.mkdir(parents=True, exist_ok=True)
    driver_stem = Path(args.driver_script).stem

    worker_scripts = []
    for w in range(num_workers):
        cfgs = worker_configs[w]
        if not cfgs:
            continue

        worker_path = driver_dir / f"{driver_stem}_worker{w}.sh"
        wlines = [
            "#!/usr/bin/env bash",
            f"# Worker {w}: GPUs {gpu_assignments[w]}, {len(cfgs)} binaries",
            "",
            'set -euo pipefail',
            'cd "$(dirname "$0")/.."',
            '',
            'STAGE="${1:-}"',
            'STAGE_ARG=""',
            'if [[ -n "$STAGE" ]]; then',
            '    STAGE_ARG="--stage $STAGE"',
            'fi',
            '',
            f'echo "=== Worker {w} (GPUs {gpu_assignments[w]}): {len(cfgs)} binaries ==="',
            '',
        ]

        for i, cp in enumerate(cfgs, 1):
            name = Path(cp).stem
            wlines.append(f'echo "[{i}/{len(cfgs)}] {name}"')
            wlines.append(f'python scripts/decaf_e2e_pipeline.py --config {cp} ${{STAGE_ARG:+"$STAGE_ARG"}} || echo "FAILED: {name}"')
            wlines.append('')

        wlines.append(f'echo "=== Worker {w} done ==="')
        worker_path.write_text("\n".join(wlines) + "\n")
        os.chmod(worker_path, 0o755)
        worker_scripts.append(str(worker_path))

    # Generate parallel driver that launches all workers
    driver_path = Path(args.driver_script)
    plines = [
        "#!/usr/bin/env bash",
        f"# Parallel driver: {num_workers} workers x {gpus_per_worker} GPUs each,",
        f"# {len(config_paths)} binaries total.",
        "# Re-generate with: python scripts/generate_corpus_configs.py ...",
        "#",
        "# Usage:",
        f"#   bash {driver_path}             # run all stages in parallel",
        f"#   bash {driver_path} rerank      # single stage on all, parallel",
        "",
        'set -euo pipefail',
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'STAGE="${1:-}"',
        '',
        f'echo "=== Launching {num_workers} parallel workers ({gpus_per_worker} GPUs each) ==="',
        'echo "Stage: ${STAGE:-all}"',
        'echo ""',
        '',
    ]

    pids_var = []
    for w, ws in enumerate(worker_scripts):
        ws_name = Path(ws).name
        plines.append(f'echo "Starting worker {w} (GPUs {gpu_assignments[w]})..."')
        plines.append(f'bash "$SCRIPT_DIR/{ws_name}" ${{STAGE:-}} > "$SCRIPT_DIR/../logs/corpus_worker{w}.log" 2>&1 &')
        plines.append(f'PID{w}=$!')
        plines.append(f'echo "  PID=$PID{w}"')
        plines.append('')
        pids_var.append(f'$PID{w}')

    plines.append('echo ""')
    plines.append(f'echo "Waiting for {num_workers} workers to finish..."')
    plines.append('FAIL=0')

    for w in range(len(worker_scripts)):
        plines.append(f'wait $PID{w} || {{ echo "Worker {w} FAILED (exit $?)"; FAIL=1; }}')

    plines.append('')
    plines.append('if [[ $FAIL -eq 0 ]]; then')
    plines.append('    echo "=== All workers completed successfully ==="')
    plines.append('else')
    plines.append('    echo "=== Some workers FAILED — check logs under logs/corpus_worker*.log ==="')
    plines.append('    exit 1')
    plines.append('fi')

    driver_path.write_text("\n".join(plines) + "\n")
    os.chmod(driver_path, 0o755)

    print(f"\nGenerated {len(config_paths)} configs in {config_dir}/")
    print(f"Worker scripts: {', '.join(worker_scripts)}")
    print(f"Parallel driver: {driver_path}")
    print(f"\nRun all:   bash {driver_path}")
    print(f"Run stage: bash {driver_path} rerank")


if __name__ == "__main__":
    main()
