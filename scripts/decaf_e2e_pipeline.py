#!/usr/bin/env python
"""
End-to-end pipeline for decompiling a stripped/unstripped binary and improving
the decompilation with an LLM.

Stages (can be run individually or all at once):
  prepare  – Ghidra decompile → per-function extraction → dummy ExeBench JSONL
  infer    – VLLM inference → N candidate generations per function
  evaluate – compile each candidate, extract bytes, compute distances
  rerank   – log-prob / byte-dist / neural reranking → ranked output

Usage:
  python scripts/decaf_e2e_pipeline.py --config pipeline_config.yaml
  python scripts/decaf_e2e_pipeline.py --config pipeline_config.yaml --stage prepare
"""

import os
os.environ["MKL_THREADING_LAYER"] = "GNU"

import argparse
import copy
import json
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ── Ghidra → GCC sanitiser ──────────────────────────────────────────────────

import re as _re

_GHIDRA_CALLING_CONVENTIONS = _re.compile(
    r'\b(__regparm[0-9]+|__fastcall|__cdecl|__stdcall|__thiscall|'
    r'__usercall|__userpurge|__spoils)\b'
)
_GHIDRA_PROCESSENTRY = _re.compile(r'\bprocessEntry\s+')

_GHIDRA_UNDEFINED_PREAMBLE = """\
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#ifndef _GHIDRA_TYPES_DEFINED
#define _GHIDRA_TYPES_DEFINED
typedef uint8_t  undefined;
typedef uint16_t undefined2;
typedef uint32_t undefined4;
typedef uint64_t undefined8;
typedef uint8_t  byte;
typedef uint16_t word;
typedef uint32_t dword;
typedef uint64_t qword;
typedef int32_t  bool32;
#endif
"""


_GHIDRA_STDIO_REDECL = _re.compile(
    r'^[^\n]*\b(stderr|stdout|stdin)\b[^\n]*;\s*$',
    _re.MULTILINE,
)
_GHIDRA_IOFILE_TYPEDEF = _re.compile(
    r'^typedef\s+struct\s+_IO_FILE\b.*$', _re.MULTILINE
)
_GHIDRA_SIZE_T_TYPEDEF = _re.compile(
    r'^typedef\s+.*\bsize_t\s*;.*$', _re.MULTILINE
)
_GHIDRA_FILE_TYPEDEF = _re.compile(
    r'^typedef\s+.*\bFILE\s*;.*$', _re.MULTILINE
)


def _sanitize_ghidra_for_gcc(text: str) -> str:
    """Remove Ghidra-specific annotations that GCC cannot parse."""
    text = _GHIDRA_CALLING_CONVENTIONS.sub('', text)
    text = _GHIDRA_PROCESSENTRY.sub('', text)
    # Strip Ghidra redeclarations of standard library symbols that conflict
    # with <stdio.h> / <stddef.h> when we include them.
    text = _GHIDRA_STDIO_REDECL.sub('', text)
    text = _GHIDRA_IOFILE_TYPEDEF.sub('', text)
    text = _GHIDRA_SIZE_T_TYPEDEF.sub('', text)
    text = _GHIDRA_FILE_TYPEDEF.sub('', text)
    return text


def _prepend_ghidra_type_preamble(deps: str) -> str:
    """Prepend typedefs for Ghidra pseudo-types (undefined4, etc.) and
    standard headers (stddef.h for NULL, stdio.h for FILE/stderr) when
    Ghidra types appear in *deps* or the source uses NULL/FILE/stderr."""
    needs = any(kw in deps for kw in ("undefined", "NULL", "FILE", "stderr"))
    if needs:
        return _GHIDRA_UNDEFINED_PREAMBLE + deps
    return deps


# ── Dummy ExeBench row construction ─────────────────────────────────────────

def make_dummy_exebench_row(
    func_name: str,
    per_function_pair: Dict[str, str],
    func_signature: str = "",
    binary_path: str = "",
    original_func_bytes: Optional[List[int]] = None,
    function_range: Optional[Dict[str, Any]] = None,
    decompile_column: str = "strip_decompile_-O0",
) -> Dict[str, Any]:
    """Build a dict that looks like an ExeBench dataset row.

    The returned row is compatible with ``ExebenchEvaluator``, ``inference.py``,
    ``evaluator.py``, and ``eval_rerank.py``.  Fields that don't apply to
    arbitrary binaries (I/O pairs, exe wrappers) are set to ``None`` so the
    evaluator gracefully skips execution tests.

    Args:
        func_name: Name of the function (``FUN_XXXXXXXX`` for stripped).
        per_function_pair: ``{"header": str, "source": str}`` from
            ``per_function_header.extract_per_function_pair``.
        func_signature: Full C signature string.
        binary_path: Path to the original binary (used as cache key).
        original_func_bytes: Raw bytes of the function from the original binary
            (as a list of ints), extracted via ``function_ranges.json``.
        function_range: Ghidra function range dict with ``entry_point``,
            ``body_min``, ``body_max``, ``body_size``.
        decompile_column: Column name for the decompile dict (must contain
            ``"decompile"`` for ``inference.py`` to recognise it).
    """
    source = per_function_pair["source"]
    header = per_function_pair["header"]

    row: Dict[str, Any] = {
        # Core ExeBench fields
        "fname": func_name,
        "func_def": source,
        "func_head_types": func_signature or "",
        "path": f"decaf/{Path(binary_path).stem}/{func_name}",

        # Deps — the per-function header serves as compilation deps
        "synth_deps": header,
        "real_deps": header,

        # I/O testing — unavailable for arbitrary binaries
        "synth_io_pairs": None,
        "synth_exe_wrapper": None,
        "real_io_pairs": None,
        "real_exe_wrapper": None,

        # Decompile column (what inference.py reads)
        decompile_column: {
            "header": header,
            "source": source,
        },

        # Metadata
        "func_signature": func_signature,
        "binary_path": binary_path,
        "original_func_bytes": original_func_bytes,
        "function_range": function_range,
    }
    return row


def _is_relocatable_object(binary_path: str) -> bool:
    """Return True if the ELF is a relocatable object (ET_REL / .o file)."""
    import subprocess
    try:
        r = subprocess.run(["file", binary_path], capture_output=True, text=True, timeout=5)
        return "relocatable" in r.stdout.lower()
    except Exception:
        return False


def _get_section_file_offset(binary_path: str, section_name: str) -> Optional[int]:
    """Return the file offset of a named section using readelf -S."""
    import subprocess
    try:
        r = subprocess.run(["readelf", "-S", binary_path],
                           capture_output=True, text=True, timeout=10)
        for line in r.stdout.splitlines():
            if section_name in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == section_name:
                        hex_vals = [x for x in parts[i+1:] if all(c in "0123456789abcdef" for c in x) and len(x) >= 4]
                        if len(hex_vals) >= 3:
                            return int(hex_vals[1], 16)
                        break
    except Exception as e:
        logger.warning(f"readelf -S failed: {e}")
    return None


def _parse_elf_load_segments(readelf_output: str) -> List[Dict[str, Any]]:
    """Parse LOAD segments from ``readelf -l`` output.

    Handles both 32-bit (single-line) and 64-bit (two-line) formats::

      32-bit: LOAD  Offset   VirtAddr   PhysAddr   FileSiz MemSiz  Flg Align
      64-bit: LOAD  Offset          VirtAddr          PhysAddr
                    FileSiz         MemSiz           Flags  Align
    """
    segments: List[Dict[str, Any]] = []
    lines = readelf_output.splitlines()
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if not parts or parts[0] != "LOAD":
            i += 1
            continue

        if len(parts) >= 7:
            # 32-bit single-line: LOAD Off VAddr PAddr FSiz MSiz Flg... Align
            offset_val = int(parts[1], 16)
            vaddr = int(parts[2], 16)
            file_size = int(parts[4], 16)
            mem_size = int(parts[5], 16)
            flags = " ".join(parts[6:-1])
            segments.append({
                "file_offset": offset_val, "vaddr": vaddr,
                "file_size": file_size, "mem_size": mem_size,
                "flags": flags,
            })
            i += 1
        elif len(parts) == 4 and i + 1 < len(lines):
            # 64-bit two-line: first line has LOAD Off VAddr PAddr
            offset_val = int(parts[1], 16)
            vaddr = int(parts[2], 16)
            parts2 = lines[i + 1].split()
            if len(parts2) >= 4:
                file_size = int(parts2[0], 16)
                mem_size = int(parts2[1], 16)
                flags = " ".join(parts2[2:-1])
                segments.append({
                    "file_offset": offset_val, "vaddr": vaddr,
                    "file_size": file_size, "mem_size": mem_size,
                    "flags": flags,
                })
            i += 2
        else:
            i += 1
    return segments


def _get_section_info(binary_path: str, section_name: str) -> Optional[Dict[str, int]]:
    """Get addr, offset, and size for a named ELF section via readelf -SW."""
    import subprocess
    try:
        r = subprocess.run(["readelf", "-SW", binary_path],
                           capture_output=True, text=True, timeout=10)
        for line in r.stdout.splitlines():
            if section_name in line and "PROGBITS" in line:
                parts = line.split()
                name_idx = None
                for i, p in enumerate(parts):
                    if p == section_name:
                        name_idx = i
                        break
                if name_idx is None:
                    continue
                hex_fields = []
                for p in parts[name_idx + 1:]:
                    if not p:
                        continue
                    if p in ("PROGBITS", "NOBITS", "NULL", "NOTE", "STRTAB",
                             "SYMTAB", "RELA", "REL", "DYNAMIC", "HASH",
                             "GNU_HASH", "DYNSYM"):
                        continue
                    try:
                        hex_fields.append(int(p, 16))
                    except ValueError:
                        break
                if len(hex_fields) >= 3:
                    return {"addr": hex_fields[0], "offset": hex_fields[1],
                            "size": hex_fields[2]}
    except Exception as e:
        logger.warning(f"readelf -SW failed for section {section_name}: {e}")
    return None


def _detect_ghidra_rebase(binary_path: str, ghidra_image_base: Optional[int],
                          func_ranges_map: Dict[str, Dict[str, Any]]) -> int:
    """Return the offset Ghidra added to virtual addresses.

    For PIE executables Ghidra typically uses 0x100000 as the image base.
    We detect this by comparing Ghidra's ``entry`` function address with the
    ELF entry point, or by using the explicitly stored ``image_base``.

    Returns 0 for non-PIE executables and .o files (handled elsewhere).
    """
    if _is_relocatable_object(binary_path):
        return 0
    if ghidra_image_base is not None and ghidra_image_base > 0:
        import subprocess
        try:
            r = subprocess.run(["readelf", "-h", binary_path],
                               capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if "Entry point" in line:
                    elf_entry = int(line.split()[-1], 16)
                    # Find the Ghidra entry function
                    for fr in func_ranges_map.values():
                        if fr.get("name") in ("entry", "_start"):
                            ghidra_entry = int(fr["entry_point"], 16)
                            rebase = ghidra_entry - elf_entry
                            if rebase > 0:
                                logger.info(f"Detected Ghidra rebase offset: 0x{rebase:x}")
                                return rebase
                    # Fallback: image_base itself is the offset for PIE
                    logger.info(f"Using image_base as rebase offset: 0x{ghidra_image_base:x}")
                    return ghidra_image_base
        except Exception as e:
            logger.warning(f"Failed to detect Ghidra rebase: {e}")
        return ghidra_image_base
    # Old format without image_base: try to detect from ELF entry point
    import subprocess
    try:
        r = subprocess.run(["readelf", "-h", binary_path],
                           capture_output=True, text=True, timeout=10)
        elf_entry = None
        elf_type = None
        for line in r.stdout.splitlines():
            if "Entry point" in line:
                elf_entry = int(line.split()[-1], 16)
            if "Type:" in line:
                elf_type = line.strip()
        if elf_entry is not None:
            for fr in func_ranges_map.values():
                if fr.get("name") in ("entry", "_start"):
                    ghidra_entry = int(fr["entry_point"], 16)
                    rebase = ghidra_entry - elf_entry
                    if rebase > 0:
                        logger.info(f"Auto-detected Ghidra rebase offset: 0x{rebase:x}"
                                     f" (ghidra_entry=0x{ghidra_entry:x},"
                                     f" elf_entry=0x{elf_entry:x})")
                        return rebase
    except Exception as e:
        logger.warning(f"Failed to auto-detect Ghidra rebase: {e}")
    return 0


def parse_eh_frame_fdes(binary_path: str) -> List[Dict[str, int]]:
    """Parse .eh_frame FDEs to get function boundaries.

    Returns a list of ``{"start": int, "end": int, "size": int}`` dicts.
    Addresses are section-relative for .o files.
    """
    import subprocess
    fdes: List[Dict[str, int]] = []
    try:
        r = subprocess.run(
            ["readelf", "--debug-dump=frames", binary_path],
            capture_output=True, text=True, timeout=10,
        )
        for line in r.stdout.splitlines():
            if "FDE" not in line or "pc=" not in line:
                continue
            pc_part = line.split("pc=")[1].split()[0]
            parts = pc_part.split("..")
            if len(parts) == 2:
                start = int(parts[0], 16)
                end = int(parts[1], 16)
                if end > start and (end - start) > 1:
                    fdes.append({"start": start, "end": end, "size": end - start})
    except Exception as e:
        logger.warning(f"Failed to parse .eh_frame: {e}")
    return fdes


def _resolve_function_extent(
    func_range: Dict[str, Any],
    binary_path: str,
    eh_frame_fdes: Optional[List[Dict[str, int]]] = None,
) -> Optional[Dict[str, int]]:
    """Resolve a function's file offset and size.

    For executables with LOAD segments, uses readelf -l.
    For .o files, uses section_base from Ghidra + readelf -S, and falls back
    to .eh_frame for the actual function size when body_size is suspicious.

    Returns ``{"file_offset": int, "size": int, "section_offset": int}``
    or None on failure.
    """
    entry = int(func_range["entry_point"], 16)
    body_min = int(func_range["body_min"], 16)
    body_max = int(func_range["body_max"], 16)
    body_size = func_range.get("body_size", 0)
    section_base = int(func_range.get("section_base", "0x0"), 16)
    section_name = func_range.get("section_name", ".text")

    section_offset = entry - section_base

    if body_size <= 1 and eh_frame_fdes:
        best = None
        for fde in eh_frame_fdes:
            if fde["start"] <= section_offset < fde["end"]:
                best = fde
                break
        if best:
            section_offset = best["start"]
            body_size = best["size"]
            logger.debug(f"  .eh_frame override: offset=0x{section_offset:x} size={body_size}")
        else:
            logger.warning(f"  No .eh_frame FDE covers offset 0x{section_offset:x}")
            return None

    if body_size <= 1:
        actual_size = body_max - body_min + 1
        if actual_size > 1:
            body_size = actual_size
            section_offset = body_min - section_base
        else:
            return None

    sec_info = _get_section_info(binary_path, section_name)
    if sec_info is None:
        sec_info = _get_section_info(binary_path, ".text")
    if sec_info is None:
        return None

    file_offset = sec_info["offset"] + section_offset
    return {"file_offset": file_offset, "size": body_size, "section_offset": section_offset}


def extract_reference_disassembly(binary_path: str, body_min: int, body_max: int,
                                  func_range: Optional[Dict[str, Any]] = None,
                                  eh_frame_fdes: Optional[List[Dict[str, int]]] = None) -> str:
    """Get disassembly for a function range using objdump.

    For .o files, uses section-based addressing.
    """
    import subprocess

    if func_range and _is_relocatable_object(binary_path):
        extent = _resolve_function_extent(func_range, binary_path, eh_frame_fdes)
        if extent:
            sec_name = func_range.get("section_name", ".text")
            start_hex = f"0x{extent['section_offset']:x}"
            stop_hex = f"0x{extent['section_offset'] + extent['size']:x}"
            cmd = (f"objdump -d -j {sec_name}"
                   f" --start-address={start_hex}"
                   f" --stop-address={stop_hex} {binary_path}")
            try:
                result = subprocess.run(cmd, shell=True, capture_output=True,
                                        text=True, timeout=10)
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout
            except Exception as e:
                logger.warning(f"objdump section-based disassembly failed: {e}")

    start_hex = f"0x{body_min:x}"
    stop_hex = f"0x{body_max + 1:x}"
    cmd = f"objdump -d --start-address={start_hex} --stop-address={stop_hex} {binary_path}"
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return result.stdout
    except Exception as e:
        logger.warning(f"objdump disassembly failed: {e}")
    return ""


def extract_original_bytes(binary_path: str, body_min: int, body_max: int,
                           func_range: Optional[Dict[str, Any]] = None,
                           eh_frame_fdes: Optional[List[Dict[str, int]]] = None) -> List[int]:
    """Read raw bytes of a function from a binary file.

    For executables, uses LOAD segment virtual addresses.
    For .o files, uses section offsets (from Ghidra's section_base metadata)
    and falls back to .eh_frame for sizes when body_size is suspicious.
    """
    import subprocess

    if func_range and _is_relocatable_object(binary_path):
        extent = _resolve_function_extent(func_range, binary_path, eh_frame_fdes)
        if extent:
            try:
                with open(binary_path, "rb") as f:
                    f.seek(extent["file_offset"])
                    return list(f.read(extent["size"]))
            except Exception as e:
                logger.warning(f"Section-based byte extraction failed: {e}")
                return []
        return []

    try:
        result = subprocess.run(
            ["readelf", "-l", binary_path],
            capture_output=True, text=True, timeout=10,
        )
        segments = _parse_elf_load_segments(result.stdout)
        for seg in segments:
            if "E" not in seg["flags"]:
                continue
            vaddr = seg["vaddr"]
            if vaddr <= body_min < vaddr + seg["mem_size"]:
                start_offset = seg["file_offset"] + (body_min - vaddr)
                size = body_max - body_min + 1
                with open(binary_path, "rb") as f:
                    f.seek(start_offset)
                    return list(f.read(size))
    except Exception as e:
        logger.warning(f"readelf-based extraction failed: {e}, falling back to objcopy")

    try:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tmp:
            subprocess.run(
                ["objcopy", "-O", "binary",
                 f"--set-section-flags=.text=alloc,load",
                 binary_path, tmp.name],
                check=True, capture_output=True, timeout=10,
            )
            with open(tmp.name, "rb") as f:
                data = f.read()
            return list(data[body_min:body_max + 1])
    except Exception as e:
        logger.warning(f"objcopy extraction also failed: {e}")

    return []


# ── Stage 1: PREPARE ────────────────────────────────────────────────────────

def stage_prepare(cfg: "PipelineConfig") -> Path:
    """Ghidra decompile + per-function extraction → JSONL of dummy rows."""
    from scripts.decaf_binary_pipeline import (
        run_ghidra_export,
        get_all_functions_decompiled,
    )
    from src.utils.per_function_header import (
        parse_ghidra_header,
        extract_per_function_pair,
    )

    binary_path = cfg.binary_path
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis_dir = output_dir / "ghidra_output"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    stem = cfg.base_name or Path(binary_path).stem

    c_file = analysis_dir / f"{stem}.c"
    h_file = analysis_dir / f"{stem}.h"
    ranges_file = analysis_dir / f"{stem}_function_ranges.json"

    if c_file.exists() and h_file.exists():
        logger.info(f"Reusing existing Ghidra output: {c_file}")
    else:
        # For .o files, derive function entry points from .eh_frame so Ghidra
        # can create functions in .text even without symbols/relocations.
        force_entries = None
        ghidra_addr_set = cfg.ghidra_address_set
        if _is_relocatable_object(binary_path):
            fdes = parse_eh_frame_fdes(binary_path)
            sec_info = _get_section_info(binary_path, ".text")
            if fdes and sec_info:
                text_size = sec_info["size"]
                ghidra_base = 0x10000  # Ghidra default base for .o files
                valid_entries = []
                for fde in fdes:
                    if fde["start"] < text_size:
                        valid_entries.append(f"0x{ghidra_base + fde['start']:x}")
                if valid_entries:
                    force_entries = ",".join(valid_entries)
                    logger.info(f"Derived {len(valid_entries)} function entries from .eh_frame for Ghidra")
                if not ghidra_addr_set:
                    ghidra_addr_set = f"0x{ghidra_base:x}-0x{ghidra_base + text_size - 1:x}"
                    logger.info(f"Auto-set Ghidra address set to .text: {ghidra_addr_set}")

        logger.info(f"Running Ghidra decompilation on {binary_path}...")
        c_file, h_file = run_ghidra_export(
            binary_path,
            output_dir=str(analysis_dir),
            base_name=stem,
            export_header=True,
            create_function_ranges=True,
            address_set_str=ghidra_addr_set,
            force_function_entries=force_entries,
        )

    if not ranges_file.exists():
        logger.info("Running Ghidra export for function ranges...")
        from scripts.decaf_binary_pipeline import EXPORT_SCRIPT
        import subprocess as _sp
        cmd = [
            str(EXPORT_SCRIPT), str(Path(binary_path).resolve()),
            "output_dir", str(analysis_dir),
            "base_name", stem,
            "create_header_file", "true",
            "create_function_ranges_file", "true",
        ]
        _sp.run(cmd, capture_output=True, text=True, timeout=600)

    # Load function ranges (supports old flat-list and new {image_base, functions} format)
    func_ranges_map: Dict[str, Dict[str, Any]] = {}
    ghidra_image_base: Optional[int] = None
    if ranges_file.exists():
        with open(ranges_file) as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "functions" in raw:
            ranges_list = raw["functions"]
            ghidra_image_base = int(raw.get("image_base", "0x0"), 16)
        else:
            ranges_list = raw
        for entry in ranges_list:
            func_ranges_map[entry["name"]] = entry
        logger.info(f"Loaded ranges for {len(func_ranges_map)} functions"
                     f" (image_base={'0x{:x}'.format(ghidra_image_base) if ghidra_image_base is not None else 'unknown'})")
    else:
        logger.warning("No function_ranges.json found; byte extraction will be skipped")

    # Detect Ghidra address rebase (PIE executables get 0x100000 offset)
    ghidra_rebase = _detect_ghidra_rebase(binary_path, ghidra_image_base, func_ranges_map)

    # Parse functions
    logger.info("Parsing decompiled functions...")
    functions = get_all_functions_decompiled(str(c_file), stripped=cfg.stripped)
    logger.info(f"Found {len(functions)} useful functions")

    # Parse header
    header_text = Path(h_file).read_text(errors="replace")
    parsed_header = parse_ghidra_header(header_text)

    # Pre-parse .eh_frame for .o files where Ghidra body sizes may be wrong
    eh_frame_fdes = None
    if _is_relocatable_object(binary_path):
        eh_frame_fdes = parse_eh_frame_fdes(binary_path)
        if eh_frame_fdes:
            logger.info(f"Parsed {len(eh_frame_fdes)} FDEs from .eh_frame")

    # Build dummy rows
    rows = []
    for func in functions:
        pair = extract_per_function_pair(func.name, func, parsed_header)

        func_range = func_ranges_map.get(func.name)
        original_bytes = None
        ref_disassembly = ""
        if func_range and cfg.extract_original_bytes:
            body_min = int(func_range["body_min"], 16) - ghidra_rebase
            body_max = int(func_range["body_max"], 16) - ghidra_rebase
            original_bytes = extract_original_bytes(
                binary_path, body_min, body_max,
                func_range=func_range, eh_frame_fdes=eh_frame_fdes,
            )
            ref_disassembly = extract_reference_disassembly(
                binary_path, body_min, body_max,
                func_range=func_range, eh_frame_fdes=eh_frame_fdes,
            )
            if original_bytes:
                logger.debug(f"  {func.name}: extracted {len(original_bytes)} bytes")

        row = make_dummy_exebench_row(
            func_name=func.name,
            per_function_pair=pair,
            func_signature=func.signature,
            binary_path=binary_path,
            original_func_bytes=original_bytes,
            function_range=func_range,
            decompile_column=cfg.decompile_column,
        )
        row["reference_disassembly"] = ref_disassembly
        rows.append(row)

    # Save JSONL
    prepared_jsonl = output_dir / "prepared.jsonl"
    with open(prepared_jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    logger.info(f"Saved {len(rows)} prepared rows to {prepared_jsonl}")
    return prepared_jsonl


# ── Stage 2: INFER ──────────────────────────────────────────────────────────

def stage_infer(cfg: "PipelineConfig") -> Path:
    """Run VLLM inference with N generations per function."""
    from src.models.vllm_sampler import VLLMSampler
    from scripts.inference import (
        prepare_batch_inputs,
        run_batch_inference,
        run_batch_inference_iterative,
    )

    output_dir = Path(cfg.output_dir)
    prepared_jsonl = output_dir / "prepared.jsonl"

    if not prepared_jsonl.exists():
        raise FileNotFoundError(
            f"{prepared_jsonl} not found. Run 'prepare' stage first."
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.inference_devices

    logger.info("Loading prepared samples...")
    samples = []
    with open(prepared_jsonl) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    if cfg.limit:
        samples = samples[: cfg.limit]
    logger.info(f"Loaded {len(samples)} samples")

    logger.info(f"Loading VLLM model: {cfg.model_name}")
    llm = VLLMSampler(
        model_name=cfg.model_name,
        tensor_parallel_size=cfg.tensor_parallel_size,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        trust_remote_code=True,
        n=cfg.num_samples,
        top_p=cfg.top_p,
        temperature=cfg.temperature,
        stop_sequences=cfg.stop_sequences,
        max_tokens=cfg.max_tokens,
    )

    logger.info("Preparing batch inputs...")
    batch_inputs = prepare_batch_inputs(
        samples,
        cfg.decompile_column + ".source",
        cfg.opt_level,
    )
    logger.info(f"Prepared {len(batch_inputs)} valid inputs")

    if not batch_inputs:
        raise RuntimeError("No valid inputs after preparation")

    input_type = batch_inputs[0]["input_type"]

    if cfg.max_batch_size and cfg.num_samples > cfg.max_batch_size:
        infer_fn = run_batch_inference_iterative
    else:
        infer_fn = run_batch_inference

    logger.info(f"Running inference ({cfg.num_samples} samples per function)...")
    results = infer_fn(
        llm,
        batch_inputs,
        input_type=input_type,
        opt_level=cfg.opt_level,
        stop_sequences=cfg.stop_sequences,
        num_samples=cfg.num_samples,
        max_batch_size=cfg.max_batch_size,
        add_header_to_prompt=cfg.add_header_to_prompt,
        output_column=cfg.output_column,
        cleaned_output_column=cfg.cleaned_output_column,
    )

    inference_jsonl = output_dir / "inference_results.jsonl"
    with open(inference_jsonl, "w") as f:
        for result in results:
            f.write(json.dumps(result, default=str) + "\n")

    logger.info(f"Saved {len(results)} inference results to {inference_jsonl}")

    # Save config snapshot
    with open(output_dir / "inference_config.yaml", "w") as f:
        yaml.dump({
            "model_name": cfg.model_name,
            "num_samples": cfg.num_samples,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "timestamp": datetime.now().isoformat(),
        }, f)

    return inference_jsonl


# ── Stage 3: EVALUATE ───────────────────────────────────────────────────────

def evaluate_single_row(row: Dict[str, Any], cfg: "PipelineConfig") -> Dict[str, Any]:
    """Evaluate all generations for a single row.

    For each candidate generation:
      1. Compile with gcc using the per-function header as deps
      2. Extract function bytes from compiled .o
      3. Compare against original binary bytes (if available)
      4. Compute assembly edit distance
    """
    from src.utils.exebench import ExebenchEvaluator
    from src.utils.prompt import extract_c_function, split_header_source_pair
    from src.utils import byte_dist

    fname = row.get("fname", "unknown")

    # Sanitise path for cache compatibility (legacy rows may have absolute paths)
    raw_path = row.get("path", "")
    if raw_path.startswith("/") or "::" in raw_path:
        binary_stem = Path(row.get("binary_path", "unknown")).stem
        row["path"] = f"decaf/{binary_stem}/{fname}"
    generations = row.get(cfg.output_column, [])
    if isinstance(generations, str):
        generations = [generations]

    if cfg.max_generations:
        generations = generations[: cfg.max_generations]

    row_results: Dict[str, Any] = {}
    original_bytes = row.get("original_func_bytes")

    for gen_idx, gen_text in enumerate(generations):
        idx_result: Dict[str, Any] = {}
        try:
            evaluator = ExebenchEvaluator(row, save_cache=False)

            # The model outputs "// Deps\n...\n// Source\n..." format.
            # Split to get generated deps and source separately.
            gen_deps, gen_source = split_header_source_pair(
                gen_text, strategy="deps_first", verbose=False
            )
            if not gen_source or len(gen_source.strip()) < 5:
                gen_source = gen_text
                gen_deps = ""

            # Extract the actual function name from the generated source
            gen_func_name = byte_dist.get_full_function_name(gen_source.encode("utf-8"))
            if not gen_func_name:
                gen_func_name = fname

            # Prefer LLM-generated deps: they are type-consistent with the
            # LLM source (both produced in the same generation).  The Ghidra
            # header (synth_deps) has "correct" C types but they often
            # mismatch the LLM output, and merging both causes conflicting-
            # type errors after __bench renaming.
            synth_deps = row.get("synth_deps", "")
            if gen_deps.strip():
                all_deps = gen_deps
            elif synth_deps.strip():
                all_deps = synth_deps
            else:
                all_deps = ""

            # Strip Ghidra-specific annotations that GCC doesn't understand
            all_deps = _sanitize_ghidra_for_gcc(all_deps)
            gen_source = _sanitize_ghidra_for_gcc(gen_source)

            # Provide typedefs for Ghidra pseudo-types and standard headers
            # (check both deps and source for references to undefined*/NULL/FILE)
            if any(kw in all_deps or kw in gen_source
                   for kw in ("undefined", "NULL", "FILE", "stderr")):
                all_deps = _GHIDRA_UNDEFINED_PREAMBLE + all_deps

            result = evaluator.obtain_object_bytes(
                decompiled_func=gen_source,
                compiler_flags=cfg.compiler_flags,
                compiler_type="gcc",
                eval_stripped_bytes=cfg.eval_stripped_bytes,
                decompiled_deps=all_deps,
                use_exebench_deps=False,
                override_func_name=gen_func_name,
                return_disassembly=True,
            )

            idx_result["compilation_failed"] = result.get("compilation_failed", True)
            idx_result["compilation_errors"] = result.get("compilation_errors")
            idx_result["decompiled_object_disassembly"] = result.get("disassembly")
            idx_result["stripped_decompiled_object_disassembly"] = result.get("stripped_disassembly")

            if not result.get("compilation_failed"):
                candidate_bytes = result.get("bytes", b"")

                # Byte distance against original binary
                if original_bytes and candidate_bytes:
                    from src.utils import byte_dist
                    orig = bytes(original_bytes)
                    cand = bytes(candidate_bytes) if isinstance(candidate_bytes, (list, bytes)) else candidate_bytes

                    wildcard_offsets = byte_dist._compute_relocs_byte_range(
                        result.get("reloc_dict", {})
                    )
                    reloc_dist = byte_dist.levenshtein_with_wildcard(
                        list(orig), list(cand), [], list(wildcard_offsets),
                    )
                    norm_dist = reloc_dist / max(len(orig), len(cand), 1)
                    raw_dist = byte_dist.levenshtein_with_wildcard(
                        list(orig), list(cand), [], []
                    )
                    raw_norm = raw_dist / max(len(orig), len(cand), 1)

                    idx_result["asm_dist"] = norm_dist
                    idx_result["reloc_norm_dist"] = norm_dist
                    idx_result["raw_norm_dist"] = raw_norm
                    idx_result["reloc_exact_match"] = norm_dist == 0.0
                    idx_result["raw_exact_match"] = raw_norm == 0.0
                else:
                    idx_result["asm_dist"] = float("inf")
                    idx_result["reloc_norm_dist"] = float("inf")
                    idx_result["raw_norm_dist"] = float("inf")
                    idx_result["reloc_exact_match"] = False
                    idx_result["raw_exact_match"] = False

                idx_result["reference_func_asm"] = row.get("reference_disassembly", "")
            else:
                idx_result["asm_dist"] = float("inf")
                idx_result["reloc_norm_dist"] = float("inf")
                idx_result["raw_norm_dist"] = float("inf")
                idx_result["reloc_exact_match"] = False
                idx_result["raw_exact_match"] = False

            idx_result["io_correct"] = False
            idx_result["io_percentage"] = 0.0
            idx_result["run_failed"] = True
            idx_result["c_dist"] = float("inf")

        except Exception as e:
            logger.error(f"Error evaluating {fname} gen {gen_idx}: {e}")
            idx_result["compilation_failed"] = True
            idx_result["compilation_errors"] = str(e)
            idx_result["asm_dist"] = float("inf")
            idx_result["reloc_norm_dist"] = float("inf")
            idx_result["io_correct"] = False
            idx_result["run_failed"] = True
        finally:
            try:
                evaluator.clear_cache()
            except Exception:
                pass

        row_results[str(gen_idx)] = idx_result

    return row_results


def stage_evaluate(cfg: "PipelineConfig") -> Path:
    """Compile candidates, extract bytes, compute distances."""
    from joblib import Parallel, delayed

    output_dir = Path(cfg.output_dir)
    inference_jsonl = output_dir / "inference_results.jsonl"

    if not inference_jsonl.exists():
        raise FileNotFoundError(
            f"{inference_jsonl} not found. Run 'infer' stage first."
        )

    logger.info("Loading inference results...")
    rows = []
    with open(inference_jsonl) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if cfg.limit:
        rows = rows[: cfg.limit]
    logger.info(f"Evaluating {len(rows)} rows...")

    def _process(row):
        results = evaluate_single_row(row, cfg)
        out = copy.deepcopy(row)
        out["results"] = results
        return out

    if cfg.n_jobs > 1:
        evaluated = Parallel(n_jobs=cfg.n_jobs, backend="loky")(
            delayed(_process)(row) for row in tqdm(rows, desc="Evaluating")
        )
    else:
        evaluated = [_process(row) for row in tqdm(rows, desc="Evaluating")]

    eval_jsonl = output_dir / "evaluated_results.jsonl"
    with open(eval_jsonl, "w") as f:
        for row in evaluated:
            f.write(json.dumps(row, default=str) + "\n")

    # Summary
    n_compiled = 0
    n_total = 0
    all_dists: List[float] = []
    per_func_min: List[float] = []
    per_func_compiled: Dict[str, Dict[str, int]] = {}

    for row in evaluated:
        fname = row.get("fname", "unknown")
        results = row.get("results", {})
        func_dists: List[float] = []
        func_compiled = 0
        func_total = 0
        for r in results.values():
            n_total += 1
            func_total += 1
            if not r.get("compilation_failed", True):
                n_compiled += 1
                func_compiled += 1
                dist = r.get("asm_dist", float("inf"))
                if dist != float("inf"):
                    all_dists.append(dist)
                    func_dists.append(dist)
        per_func_compiled[fname] = {
            "compiled": func_compiled,
            "total": func_total,
            "compile_pct": round(100 * func_compiled / max(func_total, 1), 2),
        }
        if func_dists:
            per_func_min.append(min(func_dists))

    compile_pct = 100 * n_compiled / max(n_total, 1)
    avg_dist = sum(all_dists) / len(all_dists) if all_dists else float("nan")
    avg_min_dist = sum(per_func_min) / len(per_func_min) if per_func_min else float("nan")
    global_min = min(all_dists) if all_dists else float("nan")

    eval_summary = {
        "binary": cfg.binary_path,
        "num_functions": len(evaluated),
        "num_samples": cfg.num_samples,
        "total_candidates": n_total,
        "compiled": n_compiled,
        "compile_pct": round(compile_pct, 2),
        "functions_with_compiled": len(per_func_min),
        "byte_dist_all_avg": round(avg_dist, 6) if all_dists else None,
        "byte_dist_all_min": round(global_min, 6) if all_dists else None,
        "byte_dist_best_per_func_avg": round(avg_min_dist, 6) if per_func_min else None,
        "per_function": {
            row["fname"]: {
                **per_func_compiled.get(row["fname"], {}),
                "byte_dist_min": round(m, 6),
            }
            for row, m in zip(evaluated, per_func_min)
        } if per_func_min else {},
    }

    summary_path = output_dir / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(eval_summary, f, indent=2)

    logger.info(f"Evaluation complete:")
    logger.info(f"  Compiled: {n_compiled}/{n_total} ({compile_pct:.1f}%)")
    logger.info(f"  Byte distance (all compiled candidates): avg={avg_dist:.4f}, min={global_min:.4f}")
    logger.info(f"  Byte distance (best per function):       avg={avg_min_dist:.4f}")
    logger.info(f"  Functions with >= 1 compiled candidate:  {len(per_func_min)}/{len(evaluated)}")
    logger.info(f"Saved eval results to {eval_jsonl}")
    logger.info(f"Saved eval summary to {summary_path}")

    return eval_jsonl


# ── Stage 4: RERANK ─────────────────────────────────────────────────────────

def rerank_logprob(row: Dict[str, Any], alpha: float = 0.6) -> List[int]:
    """Rank generations by length-penalized log-probability (best first)."""
    import numpy as np
    logprobs = row.get("logprobs", [])
    scores = []
    for lp in logprobs:
        if lp is None:
            scores.append(float("-inf"))
            continue
        cum = lp.get("cumulative_logprob", float("-inf"))
        tlen = lp.get("token_length", 1)
        penalty = np.power((5 + tlen), alpha) / np.power(6, alpha)
        scores.append(cum / penalty)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked


def rerank_byte_dist(row: Dict[str, Any], dist_field: str = "asm_dist") -> List[int]:
    """Rank generations by byte/asm distance (lowest first)."""
    results = row.get("results", {})
    scores = []
    for i in range(len(row.get("generations", []))):
        r = results.get(str(i), {})
        dist = r.get(dist_field, float("inf"))
        if r.get("compilation_failed", True):
            dist = float("inf")
        scores.append(dist)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i])
    return ranked


def rerank_vanilla(
    rows: List[Dict[str, Any]],
    cfg: "PipelineConfig",
) -> List[List[int]]:
    """Rank generations using vanilla verification (reference asm vs candidate asm).

    For each candidate whose assembly compiled, the classifier verifier scores
    how likely the candidate matches the reference.  Candidates are ranked by
    descending verifier probability.  Exact byte-matches get score 1.0 and
    compilation failures get score 0.0, matching the behaviour in
    ``eval_rerank.get_row_verification_scores``.

    Returns a list of rankings (one per row).
    """
    from scripts.eval_rerank import ClassifierVerifier, SearchConfig

    search_cfg = SearchConfig(
        results_file="",
        verifier_model_path=cfg.verifier_model_path,
        output_dir=cfg.output_dir,
        split="real",
        verifier_devices=cfg.verifier_devices.split(","),
        verification_strategy="vanilla",
        gen_asm_field="decompiled_object_disassembly",
        dist_field="asm_dist",
    )
    verifier = ClassifierVerifier(search_cfg)

    all_rankings: List[List[int]] = []
    for row in tqdm(rows, desc="Vanilla reranking"):
        results = row.get("results", {})
        gen_count = len(row.get(cfg.output_column, []))
        ref_asm = row.get("reference_disassembly", "")

        scores: Dict[int, float] = {}
        ambiguous_indices: List[int] = []
        ambiguous_gen_asms: List[str] = []

        for i in range(gen_count):
            r = results.get(str(i), {})
            if r.get("compilation_failed", True):
                scores[i] = 0.0
                continue
            gen_asm = r.get("decompiled_object_disassembly", "")
            if not gen_asm:
                scores[i] = 0.0
                continue
            if r.get("asm_dist", float("inf")) == 0.0:
                scores[i] = 1.0
                continue
            ambiguous_indices.append(i)
            ambiguous_gen_asms.append(gen_asm)

        if ambiguous_indices and ref_asm:
            ref_asm_list = [ref_asm] * len(ambiguous_gen_asms)
            probs = verifier.predict_batch(ref_asm_list, ambiguous_gen_asms, "real")
            for idx, prob in zip(ambiguous_indices, probs):
                scores[idx] = float(prob)
        elif ambiguous_indices:
            for idx in ambiguous_indices:
                scores[idx] = 0.5

        ranked = sorted(range(gen_count), key=lambda i: scores.get(i, 0.0), reverse=True)
        all_rankings.append(ranked)

    return all_rankings


def stage_rerank(cfg: "PipelineConfig") -> Path:
    """Apply reranking strategies and save final output."""
    output_dir = Path(cfg.output_dir)
    eval_jsonl = output_dir / "evaluated_results.jsonl"

    if not eval_jsonl.exists():
        raise FileNotFoundError(
            f"{eval_jsonl} not found. Run 'evaluate' stage first."
        )

    logger.info("Loading evaluated results...")
    rows = []
    with open(eval_jsonl) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if cfg.limit:
        rows = rows[: cfg.limit]

    # Log-prob reranking
    logger.info("Applying log-prob reranking...")
    for row in rows:
        row["ranking_logprob"] = rerank_logprob(row, alpha=cfg.logprob_alpha)

    # Byte-distance reranking
    logger.info("Applying byte-distance reranking...")
    for row in rows:
        row["ranking_byte_dist"] = rerank_byte_dist(row, dist_field="asm_dist")

    # Vanilla verifier reranking (optional — requires verifier model)
    if cfg.verifier_model_path:
        logger.info("Applying vanilla verifier reranking...")
        vanilla_rankings = rerank_vanilla(rows, cfg)
        for row, ranking in zip(rows, vanilla_rankings):
            row["ranking_vanilla"] = ranking
    else:
        logger.info("Skipping vanilla reranking (no verifier_model_path configured)")

    # Save reranked output
    reranked_jsonl = output_dir / "reranked_results.jsonl"
    with open(reranked_jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")

    # Print summary
    _print_rerank_summary(rows, cfg)

    logger.info(f"Saved reranked results to {reranked_jsonl}")
    return reranked_jsonl


def _print_rerank_summary(rows: List[Dict[str, Any]], cfg: "PipelineConfig"):
    """Print a summary table of reranking results."""
    for strategy in ["logprob", "byte_dist", "vanilla"]:
        key = f"ranking_{strategy}"
        if not any(key in row for row in rows):
            continue

        exact_at_1 = 0
        compiled_at_1 = 0
        for row in rows:
            ranking = row.get(key, [])
            if not ranking:
                continue
            best_idx = ranking[0]
            results = row.get("results", {})
            r = results.get(str(best_idx), {})
            if not r.get("compilation_failed", True):
                compiled_at_1 += 1
            if r.get("reloc_exact_match", False):
                exact_at_1 += 1

        total = len(rows)
        logger.info(
            f"  {strategy}: compiled@1={compiled_at_1}/{total} "
            f"({100*compiled_at_1/max(total,1):.1f}%), "
            f"exact@1={exact_at_1}/{total} "
            f"({100*exact_at_1/max(total,1):.1f}%)"
        )


# ── Stage 5: merge ──────────────────────────────────────────────────────────

STDLIB_FUNCTIONS = {
    "printf", "fprintf", "sprintf", "snprintf", "scanf", "sscanf",
    "puts", "fputs", "gets", "fgets", "putchar", "getchar",
    "malloc", "calloc", "realloc", "free",
    "memcpy", "memmove", "memset", "memcmp",
    "strcpy", "strncpy", "strcat", "strncat", "strcmp", "strncmp",
    "strlen", "strstr", "strchr", "strrchr", "strtok", "strdup",
    "atoi", "atof", "atol", "strtol", "strtoul", "strtod",
    "fopen", "fclose", "fread", "fwrite", "fseek", "ftell", "rewind",
    "exit", "abort", "atexit", "system",
    "syscall", "ioctl", "open", "close", "read", "write",
    "perror", "strerror", "errno",
    "assert", "sizeof", "offsetof",
    "__stack_chk_fail", "__gmon_start__", "__cxa_finalize",
    "__libc_start_main", "halt_baddata",
    "_ITM_registerTMCloneTable", "_ITM_deregisterTMCloneTable",
}


def _parse_ghidra_function_blocks(ghidra_source: str) -> Dict[str, str]:
    """Parse Ghidra .c file into {function_name: full_block_text}."""
    import re
    blocks = re.split(r'\n{3,}', ghidra_source)
    functions: Dict[str, str] = {}
    for block in blocks:
        block = block.strip()
        if not block or block.startswith("#include"):
            continue
        if block.startswith("//==="):
            continue
        match = re.search(r'\b([A-Za-z_]\w*)\s*\(', block)
        if match:
            name = match.group(1)
            if name in functions:
                if len(block) > len(functions[name]):
                    functions[name] = block
            else:
                functions[name] = block
    return functions


def _extract_fun_callees(code: str) -> List[str]:
    """Return unique FUN_xxx names referenced in code."""
    import re
    return list(set(re.findall(r'\bFUN_[0-9a-f]+', code)))


def _get_callee_mapping_via_llm(
    ghidra_code: str,
    llm_code: str,
    fun_callees: List[str],
    current_fname: str,
) -> Dict[str, str]:
    """Use OpenAI to map FUN_xxx callees to the names the LLM used.

    Returns {llm_callee_name: FUN_xxx_name} for callees that were renamed.
    """
    import re
    try:
        import openai
    except ImportError:
        logger.warning("openai package not installed — skipping LLM callee mapping")
        return {}

    from dotenv import dotenv_values
    env = dotenv_values(Path(__file__).resolve().parent.parent / ".dotenv")
    # Prefer PERSONAL_API_KEY/ORG if present (fallback to OPENAI_API_KEY/ORG)
    api_key = (env.get("PERSONAL_API_KEY") or os.environ.get("PERSONAL_API_KEY")
               or env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    api_org = (env.get("PERSONAL_API_ORG") or os.environ.get("PERSONAL_API_ORG")
               or env.get("OPENAI_API_ORG") or os.environ.get("OPENAI_API_ORG"))
    if not api_key:
        logger.warning("No OPENAI_API_KEY found — skipping LLM callee mapping")
        return {}

    client = openai.OpenAI(api_key=api_key, organization=api_org)

    prompt = f"""I have two versions of the same function. The Ghidra decompilation uses placeholder names like FUN_xxx for called functions. The improved rewrite renames them.

Ghidra decompilation of {current_fname}:
```c
{ghidra_code}
```

Improved rewrite:
```c
{llm_code}
```

The Ghidra code calls these internal functions: {fun_callees}

For EACH FUN_xxx callee listed above, tell me what name the rewrite used for it.
If the rewrite inlined the call or replaced it with a standard library call (like syscall, printf, etc.), say "STDLIB_OR_INLINED".

Return ONLY a JSON object like:
{{"FUN_00101209": "rewrite_name_or_STDLIB_OR_INLINED", "FUN_00101541": "help"}}
"""

    import time as _time
    max_retries, base_delay = 6, 2.0
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-5.4-mini-2026-03-17",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=256,
            )
            break
        except Exception as e:
            if attempt == max_retries - 1:
                logger.warning(f"LLM callee mapping failed for {current_fname} after {max_retries} attempts: {e}")
                return {}
            wait = base_delay * (2 ** attempt)
            logger.debug(f"  OpenAI error ({e}), retrying in {wait:.1f}s (attempt {attempt+1}/{max_retries})")
            _time.sleep(wait)
    try:
        content = response.choices[0].message.content.strip()
        json_match = re.search(r'\{[^}]+\}', content, re.DOTALL)
        if not json_match:
            logger.warning(f"Could not parse LLM mapping response: {content}")
            return {}
        raw_mapping = json.loads(json_match.group())
    except Exception as e:
        logger.warning(f"LLM callee mapping response parse failed for {current_fname}: {e}")
        return {}

    inverted: Dict[str, str] = {}
    for ghidra_name, llm_name in raw_mapping.items():
        if llm_name in ("STDLIB_OR_INLINED", "INLINED"):
            continue
        if llm_name == ghidra_name:
            continue
        if llm_name in STDLIB_FUNCTIONS:
            logger.info(f"    Skipping callee mapping {llm_name} → {ghidra_name} (stdlib name)")
            continue
        inverted[llm_name] = ghidra_name

    logger.info(f"  LLM callee mapping for {current_fname}: {raw_mapping} → inverted: {inverted}")
    return inverted


def _extract_defined_function_names(source: str) -> set:
    """Collect all function names *defined* (with a body) in ``source``.

    Scans for lines that look like a function signature followed (possibly
    after whitespace/newlines) by an opening brace, which is the reliable
    C marker of a definition vs a forward declaration.
    """
    import re
    names = set()
    # Match: return-type + name + (params) + {   (body follows)
    # Tolerates qualifiers and multi-line signatures.
    for m in re.finditer(
        r'(?:^|\n)\s*'
        r'(?:static\s+|inline\s+|extern\s+|const\s+)*'
        r'[A-Za-z_][\w\s\*]*?'
        r'([A-Za-z_]\w*)'
        r'\s*\([^{;]*?\)\s*\{',
        source,
    ):
        name = m.group(1)
        if name not in _NOISE_IDENTS:
            names.add(name)
    return names


def _extract_function_signature(source: str) -> Optional[str]:
    """Extract the full function signature from a definition.

    Given ``int foo(int x, char *y) { ... }``, returns
    ``int foo(int x, char *y)``.
    """
    import re
    # Match: optional qualifiers, return type, name, params — everything
    # up to the opening brace (handling multi-line signatures).
    # Note: LLM outputs often begin with leading whitespace (e.g.
    # " void print_string(...)\n{..."), so we allow optional leading
    # whitespace after the start-of-line anchor.
    m = re.search(
        r'^[ \t]*'                                         # leading ws
        r'((?:static\s+|inline\s+|extern\s+|const\s+)*'    # qualifiers
        r'[A-Za-z_][\w\s\*]*?'                             # return type
        r'[A-Za-z_]\w*'                                    # function name
        r'\s*\([^)]*\))',                                   # params
        source, re.MULTILINE | re.DOTALL,
    )
    if m:
        sig = m.group(1)
        sig = " ".join(sig.split())
        return sig
    return None


def _rename_function_in_source(source: str, old_name: str, new_name: str) -> str:
    """Rename a function definition and self-recursive calls."""
    import re
    if not old_name or old_name == new_name:
        return source
    return re.sub(r'\b' + re.escape(old_name) + r'\b', new_name, source)


def _apply_callee_mapping(source: str, mapping: Dict[str, str]) -> str:
    """Replace callee names according to the mapping."""
    import re
    for old_name, new_name in mapping.items():
        if old_name and old_name != new_name:
            source = re.sub(r'\b' + re.escape(old_name) + r'\b', new_name, source)
    return source


def _replace_forward_decls(
    deps_text: str,
    canonical_signatures: Dict[str, str],
    crossref_map: Dict[str, str],
) -> str:
    """Replace old Ghidra forward declarations with LLM-derived signatures.

    ``canonical_signatures`` maps canonical_name → full signature string.
    ``crossref_map`` maps FUN_xxx → canonical_name.
    """
    import re
    lines = deps_text.split("\n")
    new_lines: List[str] = []
    replaced_names: set = set()
    all_canonical = set(canonical_signatures.keys())
    all_ghidra = set(crossref_map.keys())

    for line in lines:
        stripped = line.strip()
        # Check if this line is a forward decl for a function we decompiled
        skip = False
        for name in (all_canonical | all_ghidra):
            pattern = r'\b' + re.escape(name) + r'\s*\('
            if re.search(pattern, stripped) and stripped.rstrip().endswith(';'):
                canonical = crossref_map.get(name, name)
                if canonical in canonical_signatures and canonical not in replaced_names:
                    new_lines.append(canonical_signatures[canonical] + ";")
                    replaced_names.add(canonical)
                skip = True
                break
        if not skip:
            new_lines.append(line)

    return "\n".join(new_lines)


_ORPHAN_MARKER = "/*<<< orphan*/"

# Function declaration: identifier immediately before '('
_FUNC_DECL_RE = _re.compile(r'([A-Za-z_]\w*)\s*\(')
# Variable declaration: identifier immediately before ';' (last word before ;)
_VAR_DECL_RE = _re.compile(r'([A-Za-z_]\w*)\s*;')

_NOISE_IDENTS = frozenset({
    "int", "char", "void", "long", "short", "unsigned", "signed",
    "float", "double", "const", "static", "extern", "struct", "union",
    "enum", "typedef", "size_t", "ssize_t", "bool", "return", "if",
    "else", "for", "while", "do", "switch", "case", "break", "continue",
    "inline", "volatile", "register", "__attribute__", "defined",
})

# Standard library / POSIX function names whose Ghidra-generated forward
# declarations conflict with system headers (e.g. `int puts(char *)` vs
# `int puts(const char *)`).  When we prepend real #include lines, these
# system headers provide the canonical declarations, so we drop any
# Ghidra-style forward decls.
_STDLIB_FUNCS = frozenset({
    # stdio
    "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf",
    "vsprintf", "vsnprintf",
    "scanf", "fscanf", "sscanf", "vscanf", "vfscanf", "vsscanf",
    "puts", "fputs", "putc", "fputc", "putchar",
    "gets", "fgets", "getc", "fgetc", "getchar",
    "fopen", "fclose", "freopen", "fflush", "fread", "fwrite",
    "fseek", "ftell", "rewind", "fsetpos", "fgetpos",
    "feof", "ferror", "clearerr", "perror", "remove", "rename", "tmpfile",
    "tmpnam", "setbuf", "setvbuf", "ungetc",
    "__isoc99_fread", "__isoc99_fscanf", "__isoc99_scanf", "__isoc99_sscanf",
    "__isoc99_fwscanf", "__isoc99_swscanf", "__isoc99_wscanf",
    # wchar
    "wprintf", "fwprintf", "swprintf", "vwprintf", "vfwprintf", "vswprintf",
    "wscanf", "fwscanf", "swscanf",
    "putwc", "fputwc", "putwchar", "fputws",
    "getwc", "fgetwc", "getwchar", "fgetws", "ungetwc",
    "wcslen", "wcscpy", "wcsncpy", "wcscat", "wcsncat", "wcscmp", "wcsncmp",
    "wcschr", "wcsrchr", "wcsstr", "wcstol", "wcstoul", "wcstod",
    "mbstowcs", "wcstombs", "mbtowc", "wctomb", "btowc", "wctob",
    "iswalpha", "iswdigit", "iswspace", "iswalnum", "towlower", "towupper",
    # stdlib
    "malloc", "calloc", "realloc", "free", "abort", "exit", "atexit",
    "atoi", "atol", "atoll", "atof", "strtol", "strtoul", "strtod",
    "strtoll", "strtoull", "strtof", "strtold",
    "rand", "srand", "qsort", "bsearch", "getenv", "setenv", "system",
    # string
    "strlen", "strcpy", "strncpy", "strcat", "strncat", "strcmp", "strncmp",
    "strchr", "strrchr", "strstr", "strtok", "strspn", "strcspn", "strpbrk",
    "strdup", "strndup", "strerror",
    "memcpy", "memmove", "memset", "memcmp", "memchr",
    # ctype
    "isalpha", "isdigit", "isspace", "isalnum", "isupper", "islower",
    "ispunct", "isprint", "isxdigit", "tolower", "toupper",
    # time
    "time", "clock", "difftime", "mktime", "localtime", "gmtime",
    "asctime", "ctime", "strftime",
    # math (non-builtin versions)
    "sqrt", "pow", "exp", "log", "log2", "log10", "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2", "ceil", "floor", "fabs", "fmod",
    # POSIX / unistd
    "read", "write", "open", "close", "lseek", "access", "unlink",
    "chdir", "getcwd", "fork", "execv", "execl", "execvp", "execlp",
    "waitpid", "wait", "pipe", "dup", "dup2", "getpid", "getppid",
    "sleep", "usleep", "alarm", "kill", "signal",
    # sockets
    "socket", "bind", "listen", "accept", "connect", "send", "recv",
    "sendto", "recvfrom", "setsockopt", "getsockopt", "inet_addr",
    "inet_ntoa", "htons", "ntohs", "htonl", "ntohl",
    # pthread
    "pthread_create", "pthread_join", "pthread_detach", "pthread_exit",
    "pthread_mutex_init", "pthread_mutex_lock", "pthread_mutex_unlock",
    "pthread_mutex_destroy",
    # alloca
    "alloca",
})

# System-provided typedefs that will conflict if Ghidra re-typedefs them.
# After we include <stdbool.h>, <wchar.h>, <stddef.h> etc., these are
# already defined and any re-typedef triggers a compile error.
_SYSTEM_TYPEDEFS = frozenset({
    "bool", "wchar_t", "size_t", "ssize_t", "ptrdiff_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "intptr_t", "uintptr_t",
    "FILE", "fpos_t", "time_t", "clock_t", "div_t", "ldiv_t", "lldiv_t",
    "va_list", "mbstate_t", "wint_t",
    "__time_t",
    # pthread types — defined in <pthread.h>
    "pthread_mutex_t", "pthread_t", "pthread_cond_t", "pthread_attr_t",
    "pthread_mutexattr_t", "pthread_condattr_t", "pthread_rwlock_t",
    "pthread_rwlockattr_t", "pthread_key_t", "pthread_once_t",
    # sockets
    "socklen_t", "in_addr_t", "in_port_t", "sa_family_t",
})

# Stdio/errno globals that Ghidra sometimes re-declares with opaque
# types.  `stdin`, `stdout`, `stderr` are already declared by <stdio.h>,
# and any Ghidra redeclaration like `undefined8 stdin;` causes a
# "conflicting types" error.
_STDLIB_GLOBALS = frozenset({
    "stdin", "stdout", "stderr", "errno",
    "optarg", "optind", "opterr", "optopt",
    "environ", "__environ",
    "sys_errlist", "sys_nerr",
})

# Standard headers prepended to every merged output so stdlib functions
# and types are always declared correctly.
_MERGE_STD_INCLUDES = """#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <time.h>
#include <ctype.h>
#include <math.h>
#include <unistd.h>
"""


def _extract_declared_ident(line: str) -> Optional[str]:
    """Best-effort extraction of the primary identifier from a declaration.

    For function declarations, extracts the name before '('.
    For variable declarations, extracts the name before ';'.
    Skips C keywords and type names.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
        return None
    if stripped.startswith("#") or stripped.startswith("typedef"):
        return None

    # Strip orphan comments for cleaner matching
    clean = stripped.replace("/*<<< orphan*/", "")

    # Try function declaration first (has parens)
    if "(" in clean:
        for m in _FUNC_DECL_RE.finditer(clean):
            name = m.group(1)
            if name not in _NOISE_IDENTS:
                return name

    # Variable declaration
    for m in _VAR_DECL_RE.finditer(clean):
        name = m.group(1)
        if name not in _NOISE_IDENTS:
            return name

    return None


# Ghidra-only opaque type names that reliably identify a line as a
# Ghidra-generated forward declaration.  If a forward decl mentions any
# of these, it cannot possibly match a system header's signature (which
# uses concrete C types), so dropping it is always safe — the system
# header or the function's own body provides the canonical declaration.
_GHIDRA_OPAQUE_TYPES = frozenset({
    "undefined", "undefined1", "undefined2", "undefined3", "undefined4",
    "undefined5", "undefined6", "undefined7", "undefined8",
    "byte", "word", "dword", "qword", "dwfenc",
    "uint", "ushort", "ulong",
    "unkbyte9", "unkbyte10", "unkbyte11", "unkbyte12", "unkbyte13",
    "unkbyte14", "unkbyte15", "unkbyte16",
    "code",
})

_OPAQUE_TOKEN_RE = _re.compile(r'\b(' + '|'.join(_GHIDRA_OPAQUE_TYPES) + r')\b')


def _has_ghidra_opaque_type(line: str) -> bool:
    """True if ``line`` references a Ghidra-only opaque type name."""
    return bool(_OPAQUE_TOKEN_RE.search(line))


def _filter_stale_forward_decls(deps_text: str, skip_functions: set) -> str:
    """Drop forward declarations that would conflict with the final TU.

    Removes a forward decl line when any of:
      - its identifier is a function defined in this TU (body wins)
      - its identifier is a libc / POSIX function (system headers win)
      - it references a Ghidra opaque type (``undefined8`` etc.) and is
        therefore guaranteed to clash with real declarations

    Intended to run *after* callee renaming so ``skip_functions`` uses
    canonical names.
    """
    new_lines: List[str] = []
    for line in deps_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            new_lines.append(line)
            continue

        is_decl = stripped.rstrip().endswith(";")
        ident = _extract_declared_ident(stripped)

        if is_decl and ident and \
                (ident in skip_functions or ident in _STDLIB_FUNCS):
            continue
        # Drop any decl that mentions Ghidra opaque types — it cannot
        # match any real signature from a system header or LLM body.
        # Skip typedefs of the opaque names themselves (we need those
        # upstream typedefs so the rest of the deps/functions parse).
        if is_decl and not stripped.startswith("typedef") \
                and _has_ghidra_opaque_type(stripped):
            continue
        new_lines.append(line)
    return "\n".join(new_lines)


def _is_system_typedef_line(line: str) -> bool:
    """True if this line looks like a typedef for a system-provided type."""
    stripped = line.strip()
    if not stripped.startswith("typedef"):
        return False
    # The declared name is the last identifier before ; (or before [ for arrays)
    m = _re.search(r'([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*;?\s*$', stripped)
    return bool(m and m.group(1) in _SYSTEM_TYPEDEFS)


def _deduplicate_deps(
    dep_blocks: List[str],
    skip_functions: Optional[set] = None,
) -> str:
    """Merge multiple dep blocks, deduplicating by declared identifier.

    When two blocks declare the same identifier (e.g. ``strstr``), the
    version WITHOUT ``/*<<< orphan*/`` markers wins.  Synth_deps (Ghidra
    header, appended second) therefore naturally overrides LLM orphan deps.

    Forward decls are dropped when the identifier is:
      - a standard-library function (``puts``, ``printf``, ...) — real
        headers prepended later provide canonical declarations
      - a function defined in the same TU (``skip_functions``) — the
        body's signature wins implicitly; a stale Ghidra forward decl
        with opaque types (``undefined8``) would cause a conflict
    Also drops broken ``__attribute__((...);`` lines and typedef
    re-definitions of system types.
    """
    skip_functions = skip_functions or set()

    seen_includes: set = set()
    result_includes: List[str] = []

    # ident → (line, has_orphan)
    decl_map: Dict[str, tuple] = {}
    decl_order: List[str] = []
    seen_full_lines: set = set()

    for block in dep_blocks:
        if not block:
            continue
        for line in block.split("\n"):
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            if stripped.startswith("#include"):
                if stripped not in seen_includes:
                    seen_includes.add(stripped)
                    result_includes.append(stripped)
                continue
            if stripped.startswith("# ") or stripped.startswith("/*"):
                continue

            # Drop broken Ghidra __attribute__ fragments like
            # `__attribute__ ((noinline);` (missing closing paren).
            if stripped.startswith("__attribute__"):
                continue

            # Drop re-typedefs of system-provided types.
            if _is_system_typedef_line(stripped):
                continue

            # Skip lines with Ghidra symbol names containing characters
            # that are invalid in C (e.g. PTR_s_/g"_config.h_>_tmpconf).
            # An unmatched " breaks the entire file.
            quote_count = stripped.count('"')
            if quote_count % 2 != 0:
                continue
            if not stripped.startswith("#") and \
                    _re.search(r'[A-Za-z_]\w*[/><]', stripped):
                continue

            norm = " ".join(stripped.split())
            ident = _extract_declared_ident(stripped)
            has_orphan = _ORPHAN_MARKER in stripped

            if ident:
                # Drop Ghidra forward decls for stdlib functions — system
                # headers already declare these with the correct signatures.
                if ident in _STDLIB_FUNCS:
                    continue
                # Drop Ghidra redeclarations of stdlib globals (stdin,
                # stdout, errno, ...) — <stdio.h>/<errno.h> declare them.
                if ident in _STDLIB_GLOBALS:
                    continue
                # Drop forward decls for functions defined in this TU — the
                # body provides an implicit declaration; the Ghidra forward
                # decl likely uses opaque types (undefined8, uint) that
                # conflict with the neural/LLM body's real C types.
                if ident in skip_functions:
                    continue

                prev = decl_map.get(ident)
                if prev is None:
                    decl_map[ident] = (line, has_orphan)
                    decl_order.append(ident)
                elif prev[1] and not has_orphan:
                    # Only replace an orphan version with a non-orphan
                    # one.  Otherwise keep the first (LLM) version since
                    # the LLM source is written against its own types.
                    decl_map[ident] = (line, has_orphan)
            else:
                # No identifiable name — deduplicate by full text
                if norm not in seen_full_lines:
                    seen_full_lines.add(norm)
                    decl_order.append(f"__raw__{norm}")
                    decl_map[f"__raw__{norm}"] = (line, False)

    parts = []
    if result_includes:
        parts.append("\n".join(sorted(result_includes)))

    result_decls = []
    for key in decl_order:
        if key in decl_map:
            result_decls.append(decl_map[key][0])
    if result_decls:
        parts.append("\n".join(result_decls))

    return "\n\n".join(parts)


def merge_binary(
    rows: List[Dict[str, Any]],
    ghidra_c_path: Path,
    ghidra_h_path: Optional[Path],
    strategy_output_paths: Dict[str, Path],
) -> List[str]:
    """Merge reranked rows into .c files, one per ranking strategy.

    Args:
        rows: Reranked rows for a single binary (all must share the same binary).
        ghidra_c_path: Ghidra-exported .c file for that binary.
        ghidra_h_path: Ghidra-exported .h file (may be None or missing).
        strategy_output_paths: Maps strategy_short (e.g. "logprob") to the
            desired output .c path.  Only strategies present in this dict AND
            present in the rows are written.

    Returns:
        List of paths that were actually written.
    """
    from src.utils.prompt import split_header_source_pair
    from src.utils import byte_dist

    with open(ghidra_c_path) as f:
        ghidra_full_source = f.read()
    ghidra_blocks = _parse_ghidra_function_blocks(ghidra_full_source)
    logger.info(f"Parsed {len(ghidra_blocks)} function blocks from {ghidra_c_path.name}")

    strategies = [
        s for s in ["ranking_logprob", "ranking_byte_dist", "ranking_vanilla"]
        if any(s in r for r in rows)
    ]

    output_paths_written: List[str] = []

    for strategy in strategies:
        strategy_short = strategy.replace("ranking_", "")
        out_path = strategy_output_paths.get(strategy_short)
        if out_path is None:
            continue

        logger.info(f"\n--- Merging for strategy: {strategy_short} ---")

        best_per_func: Dict[str, Dict[str, Any]] = {}
        all_dep_blocks: List[str] = []

        for row in rows:
            ranking = row.get(strategy, [])
            if not ranking:
                continue
            best_idx = ranking[0]
            gen = row["generations"][best_idx]

            deps, source = split_header_source_pair(gen, "deps_first")
            if not source or len(source.strip()) < 5:
                source = gen
                deps = ""

            fname = row["fname"]
            llm_name = byte_dist.get_full_function_name(source.encode("utf-8"))

            best_per_func[fname] = {
                "source": source,
                "deps": deps,
                "llm_name": llm_name or fname,
                "synth_deps": row.get("synth_deps", ""),
            }
            all_dep_blocks.append(deps)
            all_dep_blocks.append(row.get("synth_deps", ""))

        # ── Phase 1: build the canonical name table ──
        # ghidra_to_canonical: FUN_xxx → LLM-chosen name (the "real" name)
        # Disambiguate when multiple FUN_xxx get the same LLM name.
        ghidra_to_canonical: Dict[str, str] = {}
        _seen_canonical: Dict[str, List[str]] = {}
        for fname, info in best_per_func.items():
            canonical = info["llm_name"]
            _seen_canonical.setdefault(canonical, []).append(fname)

        for canonical, fnames in _seen_canonical.items():
            if len(fnames) == 1:
                ghidra_to_canonical[fnames[0]] = canonical
            else:
                for fn in fnames:
                    addr_suffix = fn.replace("FUN_", "")
                    disambiguated = f"{canonical}_{addr_suffix}"
                    ghidra_to_canonical[fn] = disambiguated
                    # Also rename in the stored source so the function
                    # definition matches the canonical name.
                    old_source = best_per_func[fn]["source"]
                    best_per_func[fn]["source"] = _rename_function_in_source(
                        old_source, canonical, disambiguated
                    )
                    best_per_func[fn]["llm_name"] = disambiguated
                    logger.info(f"  Disambiguated duplicate '{canonical}': "
                                f"{fn} → {disambiguated}")

        for fname, canonical in ghidra_to_canonical.items():
            logger.info(f"  Canonical: {fname} → {canonical}")

        # ── Phase 2: ask the LLM for callee cross-ref mapping ──
        # For each function, the LLM may have used a *different* name for a
        # callee than that callee's canonical name.  We need:
        #   wrong_llm_callee_name → canonical_llm_name
        crossref_map: Dict[str, str] = {}

        for fname, info in best_per_func.items():
            ghidra_code = ghidra_blocks.get(fname, "")
            if not ghidra_code:
                continue
            fun_callees = [c for c in _extract_fun_callees(ghidra_code) if c != fname]
            if not fun_callees:
                continue

            logger.info(f"  {fname}: Ghidra calls {fun_callees}, asking LLM for mapping...")
            # Returns {wrong_llm_name: FUN_xxx}
            raw_map = _get_callee_mapping_via_llm(
                ghidra_code, info["source"], fun_callees, fname
            )
            # Convert to {wrong_llm_name: canonical_llm_name}
            for wrong_name, ghidra_name in raw_map.items():
                canonical = ghidra_to_canonical.get(ghidra_name)
                if canonical and wrong_name != canonical:
                    crossref_map[wrong_name] = canonical
                    logger.info(f"    Cross-ref fix: {wrong_name} → {canonical}")

        # Also map any remaining FUN_xxx references → canonical names
        # (e.g. in deps/forward declarations)
        for ghidra_name, canonical in ghidra_to_canonical.items():
            if ghidra_name != canonical:
                crossref_map[ghidra_name] = canonical

        logger.info(f"  Full cross-ref mapping: {crossref_map}")

        # ── Phase 3: apply mappings to function bodies + extract signatures ──
        merged_functions: List[str] = []
        canonical_signatures: Dict[str, str] = {}

        for fname, info in best_per_func.items():
            source = info["source"]
            source = _apply_callee_mapping(source, crossref_map)
            merged_functions.append(source.rstrip())

            canonical = ghidra_to_canonical[fname]
            sig = _extract_function_signature(source)
            if sig:
                canonical_signatures[canonical] = sig
                logger.info(f"  Signature for {canonical}: {sig}")

        # ── Phase 4: include Ghidra versions of prepared-but-not-improved funcs ──
        # Only include Ghidra fallback for functions that were in prepared.jsonl
        # (i.e. passed quality filters) but the LLM didn't produce a usable
        # decompilation for.  Functions that prepare already rejected (junk,
        # bad analysis, boilerplate) are intentionally excluded.
        prepared_fnames = {r["fname"] for r in rows}
        remaining_funs = prepared_fnames - set(best_per_func.keys())
        for fun_name in sorted(remaining_funs):
            if fun_name in ghidra_blocks:
                logger.info(f"  Including Ghidra version of {fun_name}")
                block = ghidra_blocks[fun_name].rstrip()
                block = _apply_callee_mapping(block, crossref_map)
                merged_functions.append(
                    f"/* Original Ghidra decompilation (not LLM-improved) */\n" + block
                )

        # ── Phase 5: deduplicate deps, rewrite names, fix forward decls ──
        # Collect every function that has a body in this TU.  Their forward
        # decls in the Ghidra-generated deps block use opaque types
        # (undefined8, uint, ...) that conflict with the body's real C
        # types — drop those forward decls entirely.
        defined_fn_names: set = set()
        for fn_src in merged_functions:
            defined_fn_names |= _extract_defined_function_names(fn_src)

        merged_deps = _deduplicate_deps(
            all_dep_blocks, skip_functions=defined_fn_names
        )
        merged_deps = _apply_callee_mapping(merged_deps, crossref_map)
        # After callee renaming FUN_xxx → canonical, filter again: a
        # Ghidra forward decl `void FUN_xxx(char *param_1);` will have
        # just been renamed to `void print_string(char *param_1);` and
        # still conflicts with the LLM body's real signature.
        merged_deps = _filter_stale_forward_decls(
            merged_deps, skip_functions=defined_fn_names
        )
        merged_deps = _replace_forward_decls(
            merged_deps, canonical_signatures, crossref_map
        )

        # NOTE: We experimented with two fixes for bodies that shadow
        # stdlib names (getwchar, printf, ...).  Neither was a net win:
        #   (a) Rename body+calls to `name__bench` — fixed compile but
        #       CodeQL rules (e.g. CWE-134) key on the real name and
        #       stopped firing (F1 dropped).
        #   (b) Drop the body entirely — doubled compile rate but lost
        #       2/5 TPs on bytewise because the LLM had *wrapped* the
        #       actual buggy call in a helper of the stdlib name, so
        #       deleting the wrapper deleted the bug-site too.
        # Leaving these shadowing bodies in place is the best trade: we
        # lose ~40pp of compile rate but keep ~40pp more of the TPs
        # CodeQL would otherwise have found on those files.

        # ── Phase 6: write output ──
        # Always prepend standard headers so stdlib symbols (NULL, FILE,
        # size_t, printf, ...) resolve and we don't rely on Ghidra-style
        # typedef shims that would conflict.
        out_lines = [_MERGE_STD_INCLUDES, ""]
        if merged_deps:
            out_lines.append("/* === Merged Dependencies === */\n")
            out_lines.append(merged_deps)
            out_lines.append("\n\n")
        out_lines.append("/* === Decompiled Functions === */\n")
        out_lines.append("\n\n\n".join(merged_functions))
        out_lines.append("\n")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write("\n".join(out_lines))
        output_paths_written.append(str(out_path))
        logger.info(f"  Wrote {out_path} ({len(merged_functions)} functions)")

    return output_paths_written


def stage_merge(cfg) -> str:
    """Stage 5: Merge top-ranked decompiled functions into .c files.

    For each ranking strategy, produces a single .c file containing:
    - The best LLM-decompiled version of each function (keeping LLM names)
    - Any remaining FUN_ functions from the Ghidra output that weren't decompiled
    - Cross-references unified: every reference uses the canonical LLM name
    - Forward declarations updated to match new signatures
    - Deduplicated deps/includes
    """
    output_dir = Path(cfg.output_dir)
    reranked_path = output_dir / "reranked_results.jsonl"
    ghidra_dir = output_dir / "ghidra_output"
    base_name = cfg.base_name or Path(cfg.binary_path).stem

    with open(reranked_path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    logger.info(f"Loaded {len(rows)} functions from {reranked_path}")

    ghidra_c_path = ghidra_dir / f"{base_name}.c"
    ghidra_h_path = ghidra_dir / f"{base_name}.h"

    strategy_output_paths = {
        "logprob": output_dir / "merged_logprob.c",
        "byte_dist": output_dir / "merged_byte_dist.c",
        "vanilla": output_dir / "merged_vanilla.c",
    }

    written = merge_binary(rows, ghidra_c_path, ghidra_h_path, strategy_output_paths)
    return ", ".join(written)


# ── Config ──────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    # Stage 1: prepare
    binary_path: str = ""
    output_dir: str = "pipeline_output"
    base_name: Optional[str] = None
    stripped: Optional[bool] = None
    decompile_column: str = "strip_decompile_-O0"
    extract_original_bytes: bool = True
    ghidra_address_set: Optional[str] = None

    # Stage 2: infer
    model_name: str = ""
    inference_devices: str = "0"
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    num_samples: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024
    stop_sequences: List[str] = field(default_factory=lambda: ["#", "\n\n\n"])
    max_batch_size: Optional[int] = None
    add_header_to_prompt: bool = True
    opt_level: str = "O2"
    output_column: str = "generations"
    cleaned_output_column: str = "cleaned_generations"

    # Stage 3: evaluate
    compiler_flags: str = "-O2 -fno-inline -fno-builtin -lm"
    eval_stripped_bytes: bool = True
    n_jobs: int = 4
    max_generations: Optional[int] = None

    # Stage 4: rerank
    logprob_alpha: float = 0.6
    verifier_model_path: Optional[str] = None
    verifier_devices: str = "0,1"  # len(devices) determines tensor_parallel_size

    # Stage 5: merge
    merge_model: str = "gpt-4o-mini"

    # General
    limit: Optional[int] = None
    debug: bool = False
    stages: List[str] = field(
        default_factory=lambda: ["prepare", "infer", "evaluate", "rerank", "merge"]
    )


# ── CLI ─────────────────────────────────────────────────────────────────────

def setup_logging(debug=False, log_file=None):
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    root.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, mode="w")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        root.addHandler(fh)


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end decompilation improvement pipeline"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=["prepare", "infer", "evaluate", "rerank", "merge"],
        help="Run only a specific stage (default: run all configured stages)",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        raw_cfg = yaml.safe_load(f)

    cfg = PipelineConfig(**{
        k: v for k, v in raw_cfg.items()
        if k in PipelineConfig.__dataclass_fields__
    })

    if args.stage:
        cfg.stages = [args.stage]

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(debug=cfg.debug, log_file=str(Path(cfg.output_dir) / "pipeline.log"))

    logger.info("=" * 60)
    logger.info("DECAF End-to-End Pipeline")
    logger.info("=" * 60)
    logger.info(f"Binary: {cfg.binary_path}")
    logger.info(f"Output: {cfg.output_dir}")
    logger.info(f"Stages: {cfg.stages}")
    logger.info(f"Model: {cfg.model_name}")

    stage_map = {
        "prepare": stage_prepare,
        "infer": stage_infer,
        "evaluate": stage_evaluate,
        "rerank": stage_rerank,
        "merge": stage_merge,
    }

    for stage_name in cfg.stages:
        logger.info(f"\n{'='*60}")
        logger.info(f"Stage: {stage_name.upper()}")
        logger.info(f"{'='*60}")
        start = time.time()
        try:
            output_path = stage_map[stage_name](cfg)
            elapsed = time.time() - start
            logger.info(f"Stage {stage_name} completed in {elapsed:.1f}s → {output_path}")
        except Exception as e:
            logger.error(f"Stage {stage_name} failed: {e}")
            logger.debug(traceback.format_exc())
            sys.exit(1)

    logger.info("\nPipeline complete!")


if __name__ == "__main__":
    main()
