#!/usr/bin/env python3
"""Export per-function decompiles from dataset JSON using export.bash.

Reads a dataset with top-level train/test/valid arrays, runs the Ghidra
exporter once per function via include_functions_only, embeds the resulting
.c/.h contents back into the JSON, and writes an augmented output file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

SPLITS = ("train", "test", "valid")
DEFAULT_TIMEOUT = 900


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run export.bash for each function in the dataset and embed the "
            "generated .c/.h contents into the output JSON."
        )
    )
    parser.add_argument("input_json", help="Input dataset JSON (with train/test/valid)")
    parser.add_argument("output_json", help="Path to write augmented JSON")
    parser.add_argument(
        "binary_dir",
        help=(
            "Root directory containing binaries laid out as binary_dir/<owner>/<repo>/<binary_hash>"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Timeout (seconds) per exporter invocation (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of concurrent exporter runs (default: 1)",
    )
    return parser.parse_args()


def ensure_ghidra_install_dir() -> Path:
    ghidra_dir = os.environ.get("GHIDRA_INSTALL_DIR")
    if not ghidra_dir:
        sys.exit("GHIDRA_INSTALL_DIR must be set and point to a Ghidra installation")
    support_tool = Path(ghidra_dir) / "support" / "analyzeHeadless"
    if not support_tool.exists():
        sys.exit(f"GHIDRA_INSTALL_DIR is invalid (missing {support_tool})")
    return Path(ghidra_dir)


def load_dataset(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        sys.exit("Input JSON must be an object with train/test/valid arrays")
    missing = [k for k in SPLITS if k not in data]
    if missing:
        sys.exit(f"Input JSON missing expected keys: {', '.join(missing)}")
    return data


def sanitize_base_name(binary_hash: str, func_name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", func_name).strip("_")
    safe = safe or "func"
    base = f"{binary_hash}__{safe}"
    return base[:200]


def compute_binary_path(binary_dir: Path, repo: str, binary_hash: str) -> Path:
    if "/" not in repo:
        raise ValueError("repo must be in owner/repo format")
    owner, repo_name = repo.split("/", 1)
    return binary_dir / owner / repo_name / binary_hash


def run_export(
    export_script: Path,
    binary_path: Path,
    func_name: str,
    base_name: str,
    timeout: int,
) -> Dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="export_fn_"))
    cmd = [
        str(export_script),
        str(binary_path),
        "output_dir",
        str(tmp_dir),
        "base_name",
        base_name,
        "include_functions_only",
        func_name,
        "create_header_file",
        "true",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        exit_code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "failed",
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "exit_code": None,
            "tmp_dir": str(tmp_dir),
            "error_message": f"export.bash timed out after {timeout}s",
        }

    c_path = tmp_dir / f"{base_name}.c"
    h_path = tmp_dir / f"{base_name}.h"

    if exit_code != 0:
        return {
            "status": "failed",
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "tmp_dir": str(tmp_dir),
            "error_message": "export.bash exited with non-zero status",
        }

    if not c_path.exists() or not h_path.exists():
        return {
            "status": "failed",
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "tmp_dir": str(tmp_dir),
            "error_message": "export.bash completed but .c or .h output is missing",
        }

    def read_text(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")

    return {
        "status": "success",
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": exit_code,
        "tmp_dir": str(tmp_dir),
        "c_text": read_text(c_path),
        "h_text": read_text(h_path),
    }


def process_entry(
    entry: Dict[str, Any],
    binary_dir: Path,
    export_script: Path,
    timeout: int,
) -> Dict[str, Any]:
    result = dict(entry)
    repo = entry.get("repo")
    binary_hash = entry.get("binary_hash")
    func_name = entry.get("name")

    if not repo or not binary_hash or not func_name:
        result.update(
            {
                "export_status": "failed",
                "error_message": "entry missing required fields: repo, binary_hash, or name",
            }
        )
        return result

    try:
        binary_path = compute_binary_path(binary_dir, repo, binary_hash)
    except ValueError as exc:
        result.update(
            {
                "export_status": "failed",
                "error_message": str(exc),
            }
        )
        return result

    if not binary_path.exists():
        result.update(
            {
                "export_status": "failed",
                "error_message": f"binary not found at {binary_path}",
            }
        )
        return result

    base_name = sanitize_base_name(binary_hash, func_name)
    export_outcome = run_export(export_script, binary_path, func_name, base_name, timeout)

    if export_outcome["status"] != "success":
        result.update(
            {
                "export_status": "failed",
                "error_message": export_outcome.get("error_message", "export failed"),
                "stdout": export_outcome.get("stdout", ""),
                "stderr": export_outcome.get("stderr", ""),
                "exit_code": export_outcome.get("exit_code"),
                "tmp_dir": export_outcome.get("tmp_dir"),
            }
        )
        return result

    result.update(
        {
            "new_decompile_c": export_outcome["c_text"],
            "new_decompile_h": export_outcome["h_text"],
            "export_status": "success",
            "stdout": export_outcome.get("stdout", ""),
            "stderr": export_outcome.get("stderr", ""),
            "exit_code": export_outcome.get("exit_code"),
            "tmp_dir": export_outcome.get("tmp_dir"),
        }
    )
    return result


def process_split(
    entries: List[Dict[str, Any]],
    binary_dir: Path,
    export_script: Path,
    timeout: int,
    jobs: int,
    split_name: str,
) -> List[Dict[str, Any]]:
    if jobs <= 1:
        return [
            process_entry(e, binary_dir, export_script, timeout)
            for e in tqdm(entries, desc=split_name, unit="fn")
        ]

    # ThreadPoolExecutor is sufficient since work is subprocess-bound.
    from concurrent.futures import ThreadPoolExecutor

    results: List[Dict[str, Any]] = [None] * len(entries)  # type: ignore
    progress = tqdm(total=len(entries), desc=split_name, unit="fn")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(process_entry, entry, binary_dir, export_script, timeout): idx
            for idx, entry in enumerate(entries)
        }
        for fut in futures:
            idx = futures[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:  # pragma: no cover - defensive
                fallback = dict(entries[idx])
                fallback.update(
                    {
                        "export_status": "failed",
                        "error_message": f"unexpected error: {exc}",
                    }
                )
                results[idx] = fallback
            finally:
                progress.update(1)
    progress.close()
    return results


def main() -> None:
    args = parse_args()
    ensure_ghidra_install_dir()

    input_path = Path(args.input_json)
    if not input_path.exists():
        sys.exit(f"Input file not found: {input_path}")

    binary_dir = Path(args.binary_dir)
    export_script = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "GhidraFunctionCPPExporter"
        / "export.bash"
    )
    if not export_script.exists():
        sys.exit(f"export.bash not found at expected path: {export_script}")

    data = load_dataset(input_path)
    summary = {"success": 0, "failed": 0}

    for split in SPLITS:
        entries = data.get(split, [])
        if not isinstance(entries, list):
            sys.exit(f"Expected list for split '{split}'")
        processed = process_split(
            entries, binary_dir, export_script, args.timeout, args.jobs, split
        )
        data[split] = processed
        for e in processed:
            status = e.get("export_status")
            if status == "success":
                summary["success"] += 1
            elif status == "failed":
                summary["failed"] += 1

    with Path(args.output_json).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    total = summary["success"] + summary["failed"]
    print(
        f"Done. success={summary['success']} failed={summary['failed']} total={total}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
