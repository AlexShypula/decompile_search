#!/usr/bin/env python3
"""
Populate experiments/neural_<method>/<opt>/src/ from source_subset_2_<method>/.

Usage:
    python -m scripts.decompeval.populate_neural --method vanilla --opt-level O0
    python -m scripts.decompeval.populate_neural --method logprob --opt-level O0
    python -m scripts.decompeval.populate_neural --method bytewise --opt-level O0
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'
METHODS = ('vanilla', 'logprob', 'bytewise')


def copy_one(entry: dict, method: str, src_root: Path) -> dict:
    testcase = entry['testcase']
    dest = src_root / testcase
    dest.mkdir(parents=True, exist_ok=True)
    bad_src  = Path(entry[f'neural_{method}_bad'])
    good_src = Path(entry[f'neural_{method}_good'])
    status = {'testcase': testcase,
              'bad_exists': bad_src.exists(),
              'good_exists': good_src.exists()}
    if bad_src.exists():
        shutil.copy(bad_src,  dest / 'bad.c')
    if good_src.exists():
        shutil.copy(good_src, dest / 'good.c')
    status['status'] = 'ok' if (bad_src.exists() and good_src.exists()) else 'partial'
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, default=None,
                    help='Default: <juliet_dir>/manifest_bin_subset_2_O0_stripped.json')
    ap.add_argument('--method', required=True, choices=METHODS)
    ap.add_argument('--opt-level', default='O0')
    ap.add_argument('--experiments-root', type=Path, default=None,
                    help='Default: <juliet_dir>/bin_subset_2_O0_stripped_experiments')
    args = ap.parse_args()

    juliet_dir       = args.juliet_dir       or (args.repo_root / DEFAULT_JULIET_DIR)
    manifest_path    = args.manifest         or (juliet_dir / 'manifest_bin_subset_2_O0_stripped.json')
    experiments_root = args.experiments_root or (juliet_dir / 'bin_subset_2_O0_stripped_experiments')

    manifest  = json.loads(manifest_path.read_text())
    cond_name = f'neural_{args.method}'
    cond      = experiments_root / cond_name / args.opt_level
    src_root  = cond / 'src'
    src_root.mkdir(parents=True, exist_ok=True)

    statuses = [copy_one(e, args.method, src_root) for e in manifest]
    ok      = sum(1 for s in statuses if s['status'] == 'ok')
    partial = [s for s in statuses if s['status'] == 'partial']
    mb      = sum(1 for s in statuses if not s['bad_exists'])
    mg      = sum(1 for s in statuses if not s['good_exists'])

    print(f'Populated {ok}/{len(manifest)} {cond_name}/{args.opt_level} testcases')
    print(f'  partial: {len(partial)}  (missing_bad={mb}, missing_good={mg})')
    if partial:
        print('  first 5 partials:')
        for s in partial[:5]:
            print(f'    {s["testcase"]}: bad={s["bad_exists"]} good={s["good_exists"]}')

    (cond / 'meta.json').write_text(json.dumps({
        'method':          cond_name,
        'opt_level':       args.opt_level,
        'description':     f'Neural decompiler, {args.method} reranking',
        'source_of_src':   str(manifest_path.parent.name) + f' → neural_{args.method}',
        'populated_at':    datetime.now().isoformat(),
        'total_testcases': len(manifest),
        'populated_ok':    ok,
        'partial':         len(partial),
    }, indent=2))


if __name__ == '__main__':
    main()
