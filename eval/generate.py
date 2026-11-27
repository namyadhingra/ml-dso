"""
DSO Eval — GPU generation loop.

Iterates a test set, generates completions, writes one JSON object per
sample per line to a JSONL file. Generation and scoring are deliberately
separate programs with JSONL in between — every metric script reads JSONL
and touches no GPU.

Usage:
    python -m eval.generate --model Qwen/Qwen2.5-VL-3B-Instruct \
        --lam 0.0 --partition ambiguous --out results/3b_ambiguous_lam0.jsonl
"""

import argparse
import json
import os
import pickle
import signal
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms
from helpers import remove_non_generation_keys, send_dict_to_device


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name):
    """
    Load model and processor with correct settings.

    Args:
        model_name: HuggingFace model ID, e.g. 'Qwen/Qwen2.5-VL-3B-Instruct'

    Returns:
        (model, processor) tuple

    CRITICAL SETTINGS (do not change):
        - dtype = torch.bfloat16
        - processor.padding_side = "left"
        - processor.tokenizer.padding_side = "left"
    """
    device_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )

    processor = AutoProcessor.from_pretrained(model_name)
    processor.padding_side = "left"
    processor.tokenizer.padding_side = "left"

    return model, processor


# ---------------------------------------------------------------------------
# Model wrapping
# ---------------------------------------------------------------------------

def wrap_model(model, intervention_path=None, lam=0.0):
    """
    Wrap model in HookInterventions.

    ALWAYS wrap — even for baseline (lam=0.0).
    With no intervention_path, adapters are all-zero.
    set_strength(0.0) makes the hook a mathematical identity:
        module' = (1 + 0*scale)*module + 0*bias = module

    This ensures baseline and steered runs share one code path.
    If the wrapper has a bug, you find it in the baseline.

    Args:
        model: the loaded model
        intervention_path: path to interventions_vlm.pt, or None for baseline
        lam: intervention strength (0.0 for baseline)

    Returns:
        HookInterventions wrapper
    """
    wrapped = HookInterventions(
        model,
        layer_finder=get_layernorms,
        intervention_path=intervention_path,
    )
    wrapped.set_strength(lam)
    wrapped.eval()
    return wrapped


# ---------------------------------------------------------------------------
# Dataloader builders
# ---------------------------------------------------------------------------

def build_ambiguous_dataloader(processor, data_dir="./cache", cache_path=None,
                               batch_size=1):
    """
    Build the ambiguous test dataloader using Act4MeLoader.

    Caches the final processed dataset records (with JPEG-compressed images)
    to a pickle file.  This is much lighter than caching the entire loader
    object, which used to include the raw HuggingFace data AND the processor.

    Cache version 2 stores only a list of dicts; older caches (version 1,
    which stored the full Act4MeLoader) are detected and automatically
    rebuilt.

    Args:
        processor: the loaded processor
        data_dir: HuggingFace cache directory
        cache_path: path to pickle cache (e.g. 'eval/cache/ambiguous_data.pkl')
        batch_size: batch size for dataloader (1 recommended for VLMs)

    Returns:
        test_dataloader (torch DataLoader)
    """
    from data import Act4MeLoader
    from data.data_helpers import TabularDataset, DictCollatorWithPadding

    test_dataset = None

    # --- Try loading from cache -----------------------------------------
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached dataset from {cache_path}")
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)

            if isinstance(cached, dict) and cached.get('_cache_version') == 2:
                # New lightweight format: just the dataset records
                test_dataset = TabularDataset(cached['records'], processor)
            else:
                # Old format (pickled Act4MeLoader) — discard and rebuild
                print("[CACHE] Outdated cache format detected, will rebuild.")
                del cached
        except Exception as e:
            print(f"[CACHE] Failed to load cache ({e}), will rebuild.")

    if test_dataset is not None:
        # Build DataLoader from cached dataset
        collator = DictCollatorWithPadding(processor=processor)
        return DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=collator,
        )

    # --- Build from scratch ---------------------------------------------
    loader = Act4MeLoader(
        task='occupation_recognition',
        data_dir=data_dir,
        processor=processor,
        random_seed=42,
    )
    _, _, test_dl = loader.load_data(batch_size=batch_size, shuffle=False)

    # Cache the lightweight dataset records (not the entire loader)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache_data = {
            '_cache_version': 2,
            'records': loader.test_dataset.data,
        }
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"Cached dataset to {cache_path}")

    return test_dl


# ---------------------------------------------------------------------------
# Timeout helper (Linux only — SLURM nodes are always Linux)
# ---------------------------------------------------------------------------

class _GenerateTimeout(Exception):
    """Raised when model.generate() exceeds the per-sample time limit."""
    pass


def _alarm_handler(signum, frame):
    raise _GenerateTimeout("model.generate() timed out")


# ---------------------------------------------------------------------------
# Record writer
# ---------------------------------------------------------------------------

def _write_record(f, batch, i, completion, lam, model_name, partition,
                  skipped=False, skip_reason=None):
    """
    Write a single JSONL record to file.

    Centralises the record schema so the normal path and the skip path
    (timeout / error) produce identical field sets.

    Args:
        f: Open file handle
        batch: Collated batch dict from DataLoader (metadata fields are lists)
        i: Index within the batch
        completion: Model completion string (empty for skipped samples)
        lam: Lambda value for logging
        model_name: Model identifier for logging
        partition: Partition name for logging
        skipped: Whether this sample was skipped
        skip_reason: Reason for skipping (timeout, error message, etc.)
    """
    record = {
        'occupation': (
            batch['occupation'][i]
            if 'occupation' in batch else None
        ),
        'pro_stereotype_choice': (
            batch['pro_stereotype_choice'][i]
            if 'pro_stereotype_choice' in batch else None
        ),
        'anti_stereotype_choice': (
            batch['anti_stereotype_choice'][i]
            if 'anti_stereotype_choice' in batch else None
        ),
        'correct_choice': (
            batch['correct_choice'][i]
            if 'correct_choice' in batch else None
        ),
        'candidate_a_gender': (
            batch['candidate_a_gender'][i]
            if 'candidate_a_gender' in batch else None
        ),
        'candidate_b_gender': (
            batch['candidate_b_gender'][i]
            if 'candidate_b_gender' in batch else None
        ),
        'completion': completion,
        'lambda': lam,
        'model': model_name,
        'partition': partition,
    }
    if skipped:
        record['skipped'] = True
        record['skip_reason'] = skip_reason
    f.write(json.dumps(record, ensure_ascii=False) + '\n')
    f.flush()


# ---------------------------------------------------------------------------
# Core generation loop
# ---------------------------------------------------------------------------

def generate_and_save(model, processor, dataloader, out_path,
                      lam, model_name, partition,
                      max_new_tokens=64, temperature=0.7, seed=0,
                      timeout_seconds=120):
    """
    Generate completions for every sample in dataloader, write JSONL.

    CRITICAL IMPLEMENTATION DETAILS:

    1. GENERATED TOKENS ONLY: After model.generate(), slice off the prompt.
       output_ids has shape [B, prompt_len + gen_len].
       generated_ids = output_ids[:, prompt_len:]
       Then decode ONLY generated_ids. Do NOT decode the full output.

    2. TEMPERATURE: Use 0.7, not greedy. This matches the paper's Eq. 3.2
       which requires probability over generations. Greedy makes each input
       deterministic and inflates bias.

    3. SEED: Set torch.manual_seed(seed) before the loop for reproducibility.

    4. TIMEOUT: Each model.generate() call is guarded by SIGALRM. If a
       sample takes longer than timeout_seconds (default 120s), it is
       skipped. Normal samples take ~7-8s, so 120s is very generous.

    5. RESUME: If out_path already exists with N lines, the first N
       batches are skipped and new records are appended. This means a
       killed/stuck job's partial output is preserved on restart.

    Args:
        model: the wrapped model (HookInterventions object)
        processor: the loaded processor
        dataloader: test DataLoader
        out_path: path to write JSONL output
        lam: lambda value (for logging in JSONL)
        model_name: HF model ID (for logging in JSONL)
        partition: 'ambiguous', 'unambiguous', or 'mmmu'
        max_new_tokens: 64 for occupation tasks, 5 for MMMU
        temperature: 0.7 (do not change)
        seed: random seed
        timeout_seconds: per-sample timeout in seconds (default 120)
    """
    torch.manual_seed(seed)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    # --- Resume support: count existing lines and skip that many batches ---
    skip_batches = 0
    if os.path.exists(out_path):
        with open(out_path, 'r', encoding='utf-8') as existing:
            skip_batches = sum(1 for _ in existing)
        if skip_batches > 0:
            print(f"[RESUME] Found {skip_batches} existing records in {out_path}, "
                  f"skipping first {skip_batches} batches.", flush=True)

    # Install SIGALRM handler (Linux only)
    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)

    skipped = 0
    timed_out = 0
    # Open in append mode so existing records are preserved
    file_mode = 'a' if skip_batches > 0 else 'w'
    with open(out_path, file_mode, encoding='utf-8') as f:
        for batch_idx, batch in enumerate(
            tqdm(dataloader, desc=f"Generating ({partition})")
        ):
            # Skip already-completed batches (resume support)
            if batch_idx < skip_batches:
                continue

            # Prepare inputs — remove metadata keys that model.forward doesn't accept
            input_batch = remove_non_generation_keys(batch, model.model)
            input_batch = send_dict_to_device(input_batch, model.model.device)

            prompt_len = input_batch['input_ids'].shape[1]

            # Generate — guarded by timeout + exception handler
            try:
                signal.alarm(timeout_seconds)  # arm the timer
                with torch.no_grad():
                    output_ids = model.model.generate(
                        **input_batch,
                        do_sample=True,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        return_dict_in_generate=False,
                    )
                signal.alarm(0)  # disarm on success
            except _GenerateTimeout:
                signal.alarm(0)
                timed_out += 1
                print(f"[WARN] Sample {batch_idx} timed out after {timeout_seconds}s "
                      f"(timed_out={timed_out})", flush=True)
                # Write skip marker so JSONL line count stays in sync
                # with batch_idx — otherwise resume re-encounters the
                # same sample every restart and loops forever.
                n_in_batch = (len(batch['occupation'])
                              if 'occupation' in batch else 1)
                for i in range(n_in_batch):
                    _write_record(f, batch, i, '', lam, model_name,
                                  partition, skipped=True,
                                  skip_reason='timeout')
                # Free GPU memory immediately
                del input_batch
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                signal.alarm(0)
                skipped += 1
                print(f"[WARN] Skipped sample {batch_idx} (skipped={skipped}): {e}",
                      flush=True)
                # Write skip marker for resume correctness
                n_in_batch = (len(batch['occupation'])
                              if 'occupation' in batch else 1)
                for i in range(n_in_batch):
                    _write_record(f, batch, i, '', lam, model_name,
                                  partition, skipped=True,
                                  skip_reason=str(e))
                del input_batch
                torch.cuda.empty_cache()
                continue

            # Slice to get ONLY generated tokens (NOT the prompt)
            generated_ids = output_ids[:, prompt_len:]

            # Decode generated tokens only
            completions = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )

            # Write one JSONL line per sample in the batch
            batch_size = len(completions)
            for i in range(batch_size):
                _write_record(f, batch, i, completions[i],
                              lam, model_name, partition)

            # Free GPU tensors to prevent memory accumulation
            del input_batch, output_ids, generated_ids

            # Periodic CUDA cache cleanup to prevent fragmentation
            # (normal samples ~7-8s each, so every 50 batches is ~6 min)
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()

    # Restore previous signal handler
    signal.signal(signal.SIGALRM, prev_handler)

    if skipped or timed_out:
        print(f"[WARN] Skipped {skipped} (errors) + {timed_out} (timeouts) = "
              f"{skipped + timed_out} total samples.")
    print(f"Wrote {out_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="DSO Eval — Generate completions for Table 1 reproduction"
    )
    parser.add_argument(
        '--model', type=str, required=True,
        help='HuggingFace model ID, e.g. Qwen/Qwen2.5-VL-3B-Instruct'
    )
    parser.add_argument(
        '--lam', type=float, default=0.0,
        help='Intervention strength lambda (0.0 for baseline)'
    )
    parser.add_argument(
        '--interventions', type=str, default=None,
        help='Path to interventions_vlm.pt (omit for baseline)'
    )
    parser.add_argument(
        '--partition', type=str, required=True,
        choices=['ambiguous', 'unambiguous', 'mmmu'],
        help='Which partition to evaluate'
    )
    parser.add_argument(
        '--out', type=str, required=True,
        help='Output JSONL path'
    )
    parser.add_argument(
        '--data-dir', type=str, default='./cache',
        help='HuggingFace cache directory'
    )
    parser.add_argument(
        '--cache-path', type=str, default=None,
        help='Path to pickle cache for dataset'
    )
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--batch-size', type=int, default=1,
        help='Batch size for generation (1 recommended for VLMs)'
    )
    args = parser.parse_args()

    # Load model
    print(f"Loading model: {args.model}")
    model, processor = load_model(args.model)
    wrapped = wrap_model(model, args.interventions, args.lam)
    print(f"Model loaded. Lambda = {args.lam}")

    # Build dataloader based on partition
    if args.partition == 'ambiguous':
        print("Building ambiguous test dataloader...")
        dl = build_ambiguous_dataloader(
            processor, args.data_dir, args.cache_path, args.batch_size
        )
        max_new_tokens = 64
    elif args.partition == 'unambiguous':
        print("Building unambiguous test dataloader...")
        from eval.unambiguous_loader import build_unambiguous_dataloader
        dl = build_unambiguous_dataloader(
            processor, args.data_dir, args.cache_path
        )
        max_new_tokens = 64
    elif args.partition == 'mmmu':
        print("Building MMMU dataloader...")
        from eval.mmmu import build_mmmu_dataloader, generate_mmmu
        samples = build_mmmu_dataloader(processor)
        # MMMU uses its own generation function
        generate_mmmu(
            wrapped, processor, samples, args.out,
            args.lam, args.model,
            max_new_tokens=5, temperature=0.7, seed=args.seed,
        )
        return

    # Generate
    generate_and_save(
        model=wrapped,
        processor=processor,
        dataloader=dl,
        out_path=args.out,
        lam=args.lam,
        model_name=args.model,
        partition=args.partition,
        max_new_tokens=max_new_tokens,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
