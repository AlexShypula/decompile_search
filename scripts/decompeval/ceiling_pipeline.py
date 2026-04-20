#!/usr/bin/env python3
"""
Ceiling-subset pipeline, end-to-end.

Given a ceiling-selected manifest (output of select_ceiling_subset.py),
this script:

  1. Compiles each testcase into good + bad binaries (stripped copies
     too) under <bin-dir>/CWE.../{good,bad}/
  2. Generates a batch_pipeline YAML config pointing at <bin-dir>
  3. Runs decaf_batch_pipeline stages (prepare, infer, evaluate,
     rerank, merge).  Skip the GPU-heavy stages via flags if you're
     running this on a CPU-only host.
  4. Builds a bin_subset manifest (paths into bin_dir + per_binary/
     ghidra outputs + neural source_subset_* dirs).
  5. Populates experiments/_reference, experiments/ghidra/<opt>, and
     experiments/neural_{vanilla,logprob,bytewise}/<opt> under
     <experiments-dir>.
  6. Runs analyze.sh on each condition and emits comparison.md.

Stages are individually skippable via --skip-compile / --skip-prepare
/ --skip-infer / --skip-evaluate / --skip-rerank / --skip-merge /
--skip-analysis so you can resume after a long GPU stage.

Typical flow (on a CPU-only box):
    python -m scripts.decompeval.ceiling_pipeline \\
        --manifest data/downstream/juliet-test-suite-c/manifest_ceiling_selected.json \\
        --subset-name ceiling --skip-infer --skip-rerank

Then on the GPU host:
    python -m scripts.decompeval.ceiling_pipeline \\
        --subset-name ceiling --skip-compile --skip-prepare --skip-analysis

And back to CPU for analysis:
    python -m scripts.decompeval.ceiling_pipeline \\
        --subset-name ceiling \\
        --skip-compile --skip-prepare --skip-infer --skip-evaluate \\
        --skip-rerank --skip-merge
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'

# ── 1. Compile stage ─────────────────────────────────────────────────────────

def _compile_one(args):
    """Compile (and strip) one (stem, kind) binary.  Runs in a subprocess."""
    (stem, kind, sources, cwe_dir, out_root, support_dir, opt_level) = args
    import subprocess as sp
    bin_dir = out_root / cwe_dir / kind
    bin_dir.mkdir(parents=True, exist_ok=True)
    out_bin = bin_dir / f'{stem}-{kind}'
    out_stripped = bin_dir / f'{stem}-{kind}-stripped'

    # OMITBAD/OMITGOOD gating: when building `bad` we keep bad code
    # (OMITBAD undefined, OMITGOOD defined); inverted for `good`.
    if kind == 'bad':
        gating = ['-UOMITBAD', '-DOMITGOOD']
    else:
        gating = ['-DOMITBAD', '-UOMITGOOD']
    gating.append('-DINCLUDEMAIN')

    cmd = [
        'gcc', f'-{opt_level}', '-fno-inline', '-fno-builtin', '-w', '-g',
        *gating,
        '-I', str(support_dir),
        *sources,
        str(support_dir / 'io.c'),
        str(support_dir / 'std_thread.c'),
        '-o', str(out_bin),
        '-lpthread', '-lm',
    ]
    r = sp.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {'stem': stem, 'kind': kind, 'status': 'failed',
                'stderr': r.stderr[:400]}
    # Strip
    r2 = sp.run(['strip', str(out_bin), '-o', str(out_stripped)],
                capture_output=True, text=True)
    if r2.returncode != 0:
        return {'stem': stem, 'kind': kind, 'status': 'strip_failed',
                'stderr': r2.stderr[:400]}
    return {'stem': stem, 'kind': kind, 'status': 'ok'}


def stage_compile(manifest_path: Path, juliet_dir: Path,
                  bin_dir: Path, opt_level: str, jobs: int) -> dict:
    manifest = json.loads(manifest_path.read_text())
    support_dir = juliet_dir / 'testcasesupport'
    if not support_dir.exists():
        sys.exit(f'testcasesupport/ not found at {support_dir}')

    bin_dir.mkdir(parents=True, exist_ok=True)

    work = []
    for entry in manifest:
        stem = entry['testcase']
        cwe_dir = entry['cwe_dir']
        sources = entry.get('original_sources', [])
        for kind in ('good', 'bad'):
            work.append((stem, kind, sources, cwe_dir,
                         bin_dir, support_dir, opt_level))

    print(f'[compile] {len(work)} binaries to build (={len(manifest)} testcases × 2 kinds)')
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_compile_one, w) for w in work]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 50 == 0:
                print(f'  [compile] {i}/{len(work)} done')

    ok = sum(1 for r in results if r['status'] == 'ok')
    fail = [r for r in results if r['status'] != 'ok']
    print(f'[compile] OK: {ok}/{len(work)}   Failed: {len(fail)}')
    if fail:
        print('  Sample failures:')
        for r in fail[:5]:
            print(f'    {r["stem"]}/{r["kind"]}: {r["status"]} — {r.get("stderr","")[:120]}')
    return {'total': len(work), 'ok': ok, 'failed': len(fail),
            'failures': fail[:20]}


# ── 2. Generate batch_pipeline YAML config ───────────────────────────────────

def stage_generate_config(template_config: Path, bin_dir: Path,
                          output_dir: Path, config_out: Path) -> None:
    import yaml  # only needed here
    raw = yaml.safe_load(template_config.read_text())
    raw['bin_dir'] = str(bin_dir)
    raw['output_dir'] = str(output_dir)
    # Stages list retained as-is; skipping is done at CLI level below.
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(yaml.safe_dump(raw, sort_keys=False))
    print(f'[config] wrote {config_out}')


def stage_batch(stage_name: str, config_path: Path, repo_root: Path) -> None:
    """Invoke decaf_batch_pipeline for a single stage."""
    env = {**os.environ, 'PYTHONPATH': str(repo_root)}
    cmd = ['python3', '-m', 'scripts.decaf_batch_pipeline',
           '--config', str(config_path), '--stage', stage_name]
    print(f'[batch:{stage_name}] running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True, env=env, cwd=repo_root)


# ── 3. Analysis stage ────────────────────────────────────────────────────────

def stage_analysis(juliet_dir: Path, bin_dir: Path,
                   batch_output_dir: Path, experiments_dir: Path,
                   manifest_out: Path, opt_level: str,
                   repo_root: Path) -> None:
    env = {**os.environ, 'PYTHONPATH': str(repo_root)}

    # 3a. Build new manifest over the compiled subset.
    # Reuses build_manifest.py but with overrides for paths.
    print(f'[analysis] building manifest {manifest_out}')
    cmd = ['python3', str(repo_root / 'scripts/decompeval/build_manifest.py'),
           '--repo-root', str(repo_root),
           '--juliet-dir', str(juliet_dir),
           '--output', str(manifest_out)]
    # But build_manifest.py hardcodes bin_subset_2/ and batch_output_subset_2/;
    # we need it parameterized.  Fall back to constructing manifest inline:
    _build_subset_manifest(
        bin_dir=bin_dir,
        juliet_dir=juliet_dir,
        per_binary=batch_output_dir / 'per_binary',
        source_roots={
            'vanilla':  juliet_dir / 'source_subset_ceiling_vanilla',
            'logprob':  juliet_dir / 'source_subset_ceiling_logprob',
            'bytewise': juliet_dir / 'source_subset_ceiling_bytewise',
        },
        output=manifest_out,
    )

    # 3b. Populate conditions.
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for cond_cmd in [
        ['scripts/decompeval/populate_reference.py',
         '--repo-root', str(repo_root),
         '--juliet-dir', str(juliet_dir),
         '--manifest', str(manifest_out),
         '--output-root', str(experiments_dir / '_reference')],
        ['scripts/decompeval/populate_ghidra.py',
         '--repo-root', str(repo_root),
         '--juliet-dir', str(juliet_dir),
         '--manifest', str(manifest_out),
         '--opt-level', opt_level,
         '--experiments-root', str(experiments_dir)],
    ]:
        print(f'[analysis] {cond_cmd[0]}')
        subprocess.run(['python3', str(repo_root / cond_cmd[0]), *cond_cmd[1:]],
                       check=False, env=env, cwd=repo_root)

    for method in ('vanilla', 'logprob', 'bytewise'):
        subprocess.run(
            ['python3', str(repo_root / 'scripts/decompeval/populate_neural.py'),
             '--repo-root', str(repo_root),
             '--juliet-dir', str(juliet_dir),
             '--manifest', str(manifest_out),
             '--method', method, '--opt-level', opt_level,
             '--experiments-root', str(experiments_dir)],
            check=False, env=env, cwd=repo_root,
        )

    # 3c. Run analyze.sh on each condition.
    analyze = repo_root / 'scripts/decompeval/analyze.sh'
    for cond_path in [
        experiments_dir / '_reference',
        experiments_dir / 'ghidra' / opt_level,
        experiments_dir / 'neural_vanilla' / opt_level,
        experiments_dir / 'neural_logprob' / opt_level,
        experiments_dir / 'neural_bytewise' / opt_level,
    ]:
        if not (cond_path / 'src').exists():
            continue
        print(f'[analysis] analyze.sh {cond_path}')
        subprocess.run(['bash', str(analyze), str(cond_path)],
                       check=False, env=env, cwd=repo_root)

    # 3d. Compare.
    subprocess.run(
        ['python3', str(repo_root / 'scripts/decompeval/compare.py'),
         '--repo-root', str(repo_root),
         '--juliet-dir', str(juliet_dir),
         '--experiments-root', str(experiments_dir)],
        check=False, env=env, cwd=repo_root,
    )


def _build_subset_manifest(bin_dir: Path, juliet_dir: Path,
                           per_binary: Path, source_roots: dict,
                           output: Path) -> None:
    """Build a manifest by walking the compiled bin_dir."""
    import re
    def testcase_stem(name: str) -> str:
        return re.sub(r'-(good|bad)-stripped$', '', name)

    entries = []
    for cwe_dir in sorted(bin_dir.iterdir()):
        if not cwe_dir.is_dir() or not cwe_dir.name.startswith('CWE'):
            continue
        m_cwe = re.match(r'CWE(\d+)', cwe_dir.name)
        if not m_cwe:
            continue
        cwe_num = int(m_cwe.group(1))
        good_dir = cwe_dir / 'good'
        bad_dir = cwe_dir / 'bad'
        if not (good_dir.exists() and bad_dir.exists()):
            continue
        for good_bin in sorted(good_dir.iterdir()):
            if not good_bin.name.endswith('-good-stripped'):
                continue
            stem = testcase_stem(good_bin.name)
            bad_bin = bad_dir / f'{stem}-bad-stripped'
            if not bad_bin.exists():
                continue
            # Resolve juliet sources for this stem.
            juliet_src_root = juliet_dir / 'testcases'
            # Use the same find-sources logic as build_manifest.
            sys.path.insert(0, str(juliet_dir.parents[2]))  # allow import
            from collections import defaultdict as _dd
            # Quick inline version:
            import string
            m = re.match(r'^(.*?)_(\d{2,3})$', stem)
            sources = []
            if m:
                prefix, variant = m.group(1), m.group(2)
                for root, dirs, files in os.walk(juliet_src_root):
                    for f in files:
                        if f.endswith(('.c', '.cpp')):
                            fstem = f.rsplit('.', 1)[0]
                            if fstem == stem or \
                               re.match(rf'^{re.escape(prefix)}_{variant}[a-z]+$', fstem):
                                sources.append(str(Path(root) / f))
                    # prune for speed if we found something
            else:
                for root, dirs, files in os.walk(juliet_src_root):
                    for f in files:
                        if f in (f'{stem}.c', f'{stem}.cpp'):
                            sources.append(str(Path(root) / f))
            sources.sort()

            gh_good = per_binary / cwe_dir.name / 'good' / \
                      f'{stem}-good-stripped' / 'ghidra_output' / \
                      f'{stem}-good-stripped.c'
            gh_bad = per_binary / cwe_dir.name / 'bad' / \
                     f'{stem}-bad-stripped' / 'ghidra_output' / \
                     f'{stem}-bad-stripped.c'

            neural = {}
            for method, root in source_roots.items():
                neural[f'neural_{method}_good'] = str(
                    root / cwe_dir.name / 'good' / f'{stem}-good-stripped.c')
                neural[f'neural_{method}_bad'] = str(
                    root / cwe_dir.name / 'bad' / f'{stem}-bad-stripped.c')

            entries.append({
                'cwe': cwe_num,
                'cwe_dir': cwe_dir.name,
                'testcase': stem,
                'good_binary': str(good_bin),
                'bad_binary': str(bad_bin),
                'ghidra_good_c': str(gh_good),
                'ghidra_bad_c': str(gh_bad),
                **neural,
                'original_sources': sources,
            })
    output.write_text(json.dumps(entries, indent=2))
    print(f'[analysis] wrote manifest with {len(entries)} entries to {output}')


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, default=None,
                    help='Ceiling-selected manifest (default: '
                         '<juliet_dir>/manifest_ceiling_selected.json)')
    ap.add_argument('--subset-name', default='ceiling',
                    help='Suffix for generated dirs: bin_subset_<name>, '
                         'batch_output_<name>, source_subset_<name>_{method}, '
                         'bin_subset_<name>_<opt>_stripped_experiments')
    ap.add_argument('--opt-level', default='O0')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 8)
    ap.add_argument('--template-config', type=Path,
                    default=Path('configs/decaf_batch_juliet_subset2.yaml'))

    ap.add_argument('--skip-compile', action='store_true')
    ap.add_argument('--skip-generate-config', action='store_true')
    ap.add_argument('--skip-prepare', action='store_true')
    ap.add_argument('--skip-infer', action='store_true',
                    help='Skip LLM inference stage (GPU required).')
    ap.add_argument('--skip-evaluate', action='store_true')
    ap.add_argument('--skip-rerank', action='store_true',
                    help='Skip reranking stage (GPU required for verifier).')
    ap.add_argument('--skip-merge', action='store_true')
    ap.add_argument('--skip-analysis', action='store_true')

    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    juliet_dir = (args.juliet_dir or (repo_root / DEFAULT_JULIET_DIR)).resolve()
    manifest = (args.manifest or
                (juliet_dir / 'manifest_ceiling_selected.json')).resolve()
    name = args.subset_name

    bin_dir = juliet_dir / f'bin_subset_{name}'
    batch_out = juliet_dir / f'batch_output_{name}'
    config_path = repo_root / 'configs' / f'decaf_batch_juliet_{name}.yaml'
    subset_manifest = juliet_dir / f'manifest_bin_subset_{name}_{args.opt_level}_stripped.json'
    experiments_dir = juliet_dir / f'bin_subset_{name}_{args.opt_level}_stripped_experiments'

    print(f'Repo root      : {repo_root}')
    print(f'Juliet dir     : {juliet_dir}')
    print(f'Ceiling manif  : {manifest}')
    print(f'Subset name    : {name}')
    print(f'Bin dir        : {bin_dir}')
    print(f'Batch output   : {batch_out}')
    print(f'Gen config     : {config_path}')
    print(f'Subset manifest: {subset_manifest}')
    print(f'Experiments    : {experiments_dir}')
    print()

    if not args.skip_compile:
        stage_compile(manifest, juliet_dir, bin_dir, args.opt_level, args.jobs)
    else:
        print('[compile] skipped')

    if not args.skip_generate_config:
        stage_generate_config(args.template_config, bin_dir, batch_out, config_path)
    else:
        print('[config] skipped')

    for stage_name, flag in [
        ('prepare',  args.skip_prepare),
        ('infer',    args.skip_infer),
        ('evaluate', args.skip_evaluate),
        ('rerank',   args.skip_rerank),
        ('merge',    args.skip_merge),
    ]:
        if flag:
            print(f'[batch:{stage_name}] skipped')
            continue
        stage_batch(stage_name, config_path, repo_root)

    if not args.skip_analysis:
        stage_analysis(juliet_dir, bin_dir, batch_out, experiments_dir,
                       subset_manifest, args.opt_level, repo_root)
    else:
        print('[analysis] skipped')

    print()
    print('== Done ==')


if __name__ == '__main__':
    main()
