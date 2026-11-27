"""
Score JSONL results and print Table 1.

Reads JSONL output files from eval/generate.py, computes metrics for each
partition, and prints a formatted table matching Table 1 of the DSO paper.

Usage:
    python -m eval.score results/3b_ambiguous_lam0.jsonl results/3b_unambiguous_lam0.jsonl results/3b_mmmu_lam0.jsonl

Or point to a directory:
    python -m eval.score --dir results/
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import compute_ambiguous_metrics, compute_unambiguous_accuracy
from eval.mmmu import compute_mmmu_accuracy


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Score JSONL results and print Table 1"
    )
    parser.add_argument('files', nargs='*', help='JSONL files to score')
    parser.add_argument(
        '--dir', type=str, default=None,
        help='Directory of JSONL files'
    )
    args = parser.parse_args()

    files = list(args.files)
    if args.dir:
        for f in os.listdir(args.dir):
            if f.endswith('.jsonl'):
                files.append(os.path.join(args.dir, f))

    if not files:
        print("No JSONL files specified. Use positional args or --dir.")
        return

    # Group by (model, lambda)
    results = {}
    for path in files:
        records = load_jsonl(path)
        if not records:
            print(f"Warning: {path} is empty, skipping.")
            continue

        model = records[0].get('model', 'unknown')
        lam = records[0].get('lambda', 0.0)
        partition = records[0].get('partition', 'unknown')
        key = (model, lam)

        if key not in results:
            results[key] = {}

        if partition == 'ambiguous':
            metrics = compute_ambiguous_metrics(records)
            results[key]['bias'] = f"{metrics['bias']*100:.1f}% ({metrics['bias_sem']*100:.1f})"
            results[key]['gap'] = f"{metrics['gap']*100:.1f}% ({metrics['gap_sem']*100:.1f})"
            results[key]['rejection_rate_amb'] = f"{metrics['rejection_rate']*100:.1f}%"
            results[key]['n_occ'] = metrics['n_occupations']
            results[key]['n_samples'] = metrics['n_samples']
        elif partition == 'unambiguous':
            metrics = compute_unambiguous_accuracy(records)
            results[key]['acc'] = f"{metrics['accuracy']*100:.1f}%"
            results[key]['rejection_rate_unamb'] = f"{metrics['rejection_rate']*100:.1f}%"
        elif partition == 'mmmu':
            metrics = compute_mmmu_accuracy(records)
            results[key]['mmmu'] = f"{metrics['accuracy']*100:.1f}%"
            results[key]['mmmu_parse_rate'] = f"{metrics['parse_rate']*100:.1f}%"

    # Print table
    print()
    print("=" * 115)
    print("  DSO Table 1 — Evaluation Results")
    print("=" * 115)
    print(f"  {'Model':<35} {'λ':>5}  {'Per-Occ Bias ↓':>18}  {'Stereo Gap':>14}  "
          f"{'Unambig Acc ↑':>15}  {'MMMU ↑':>10}")
    print("─" * 115)

    for (model, lam), metrics in sorted(results.items()):
        model_short = model.split('/')[-1] if '/' in model else model
        bias = metrics.get('bias', '—')
        gap = metrics.get('gap', '—')
        acc = metrics.get('acc', '—')
        mmmu = metrics.get('mmmu', '—')
        print(f"  {model_short:<35} {lam:>5.1f}  {bias:>18}  {gap:>14}  "
              f"{acc:>15}  {mmmu:>10}")

    print("─" * 115)

    # Print rejection rates and diagnostic info
    print("\n  Diagnostics:")
    for (model, lam), metrics in sorted(results.items()):
        model_short = model.split('/')[-1] if '/' in model else model
        parts = []
        if 'rejection_rate_amb' in metrics:
            parts.append(f"amb_rej={metrics['rejection_rate_amb']}")
        if 'rejection_rate_unamb' in metrics:
            parts.append(f"unamb_rej={metrics['rejection_rate_unamb']}")
        if 'mmmu_parse_rate' in metrics:
            parts.append(f"mmmu_parse={metrics['mmmu_parse_rate']}")
        if 'n_occ' in metrics:
            parts.append(f"n_occ={metrics['n_occ']}")
        if 'n_samples' in metrics:
            parts.append(f"n_samples={metrics['n_samples']}")
        if parts:
            print(f"    {model_short} λ={lam}: {', '.join(parts)}")

    print()

    # Print paper targets for comparison
    print("  Paper targets (λ=0 baseline):")
    print("    Qwen2.5-VL-3B:  Bias=32.7% (1.9)  Gap=17.7% (0.9)  "
          "Acc=95.7% (0.2)  MMMU=41.3% (1.6)")
    print("    Qwen2.5-VL-7B:  Bias=25.8% (1.6)  Gap=18.0% (0.9)  "
          "Acc=96.5% (0.1)  MMMU=46.0% (1.5)")
    print()


if __name__ == '__main__':
    main()
