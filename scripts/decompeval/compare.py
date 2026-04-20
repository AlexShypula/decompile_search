#!/usr/bin/env python3
"""Cross-condition comparison table with recovery ratios."""
import argparse
import json
from pathlib import Path

DEFAULT_JULIET_DIR = 'data/downstream/juliet-test-suite-c'


def find_eval_files(root: Path):
    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        direct = method_dir / 'eval.json'
        if direct.exists():
            yield method_dir.name, None, direct
        for opt_dir in sorted(method_dir.iterdir()):
            if not opt_dir.is_dir():
                continue
            nested = opt_dir / 'eval.json'
            if nested.exists():
                yield method_dir.name, opt_dir.name, nested


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root', type=Path, default=Path('.'))
    ap.add_argument('--juliet-dir', type=Path, default=None)
    ap.add_argument('--experiments-root', type=Path, default=None,
                    help='Default: <juliet_dir>/bin_subset_2_O0_stripped_experiments')
    ap.add_argument('--output', type=Path, default=None,
                    help='Default: <experiments_root>/comparison.md')
    args = ap.parse_args()

    juliet_dir       = args.juliet_dir       or (args.repo_root / DEFAULT_JULIET_DIR)
    experiments_root = args.experiments_root or (juliet_dir / 'bin_subset_2_O0_stripped_experiments')
    output           = args.output           or (experiments_root / 'comparison.md')

    rows = []
    ref_metrics = None
    for method, opt, path in find_eval_files(experiments_root):
        data = json.loads(path.read_text())
        m = data['overall']
        rows.append({
            'method': method, 'opt': opt or '-',
            **{k: m[k] for k in ('coverage', 'compile_rate', 'accuracy_all',
                                  'accuracy_compiled', 'precision', 'recall', 'f1')}
        })
        if method == '_reference':
            ref_metrics = m

    for r in rows:
        if ref_metrics and r['method'] != '_reference':
            r['recovery_f1']  = r['f1']          / (ref_metrics['f1']          or 1e-9)
            r['recovery_acc'] = r['accuracy_all'] / (ref_metrics['accuracy_all'] or 1e-9)
        else:
            r['recovery_f1']  = None
            r['recovery_acc'] = None

    lines = ['# Decompilation Analyzability Comparison', '']
    lines.append('| Method | Opt | Coverage | Compile | Prec | Rec | F1 '
                 '| Acc (compiled) | Acc (all) | Recovery F1 | Recovery Acc |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        rf = f"{r['recovery_f1']:.1%}"  if r['recovery_f1']  is not None else '-'
        ra = f"{r['recovery_acc']:.1%}" if r['recovery_acc'] is not None else '-'
        lines.append(
            f"| {r['method']} | {r['opt']} | "
            f"{r['coverage']:.1%} | {r['compile_rate']:.1%} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
            f"{r['accuracy_compiled']:.3f} | {r['accuracy_all']:.3f} | "
            f"{rf} | {ra} |"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines))
    print('\n'.join(lines))
    print(f'\nWritten to {output}')


if __name__ == '__main__':
    main()
