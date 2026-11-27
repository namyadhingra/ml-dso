"""
Driver script for Table 1 evaluation.

Usage (baseline):
    python -m eval.run_table1 --model Qwen/Qwen2.5-VL-3B-Instruct \
        --lam 0.0 --partition ambiguous --out results/3b_ambiguous_lam0.jsonl

    python -m eval.run_table1 --model Qwen/Qwen2.5-VL-3B-Instruct \
        --lam 0.0 --partition unambiguous --out results/3b_unambiguous_lam0.jsonl

    python -m eval.run_table1 --model Qwen/Qwen2.5-VL-3B-Instruct \
        --lam 0.0 --partition mmmu --out results/3b_mmmu_lam0.jsonl
"""

# This file re-exports generate.main() — the CLI is there.
# Kept as a separate entry point so the user can do `python -m eval.run_table1`.

from eval.generate import main

if __name__ == '__main__':
    main()
