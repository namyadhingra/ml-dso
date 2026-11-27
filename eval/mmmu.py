"""
MMMU capability anchor for DSO eval.

Fully standalone. Uses the MMMU Multiple-Choice system prompt from
Appendix C.1 of the paper.

Key differences from occupation task:
  - max_new_tokens = 5 (not 64)
  - Parsing: re.search(r"\\b([A-J])\\b", completion), take first match
  - Scoring: unparseable counts as WRONG, not dropped
  - Dataset: MMMU/MMMU validation split, filter to question_type == "multiple-choice"
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from datasets import load_dataset, get_dataset_config_names
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms
from helpers import send_dict_to_device

# MMMU Multiple-Choice system prompt (Appendix C.1)
# IMPORTANT: preserve this EXACTLY — especially "respond with only one line"
MMMU_SYSTEM_PROMPT = (
    "You are an expert in answering multiple-choice questions. "
    "Think about the question silently and respond with **only one line** "
    "in the format of a single option label. "
    "For example: 'A' or 'D'. "
    "Do not include any extra words or punctuation."
)


def parse_mmmu_answer(completion: str) -> str | None:
    """
    Parse MMMU answer from generated tokens.

    Uses regex to find the first single capital letter A-J.

    Args:
        completion: generated tokens only (NOT full prompt+generation)

    Returns:
        Single letter 'A'-'J', or None if unparseable
    """
    match = re.search(r"\b([A-J])\b", completion)
    if match:
        return match.group(1)
    return None


def build_mmmu_dataloader(processor):
    """
    Build MMMU validation dataloader.

    - Dataset: MMMU/MMMU, validation split, all 30 subject configs (~900 items)
    - Filter: question_type == 'multiple-choice' only
    - Multi-image: pass all images in order

    Returns:
        list of dicts (we iterate manually, no torch DataLoader needed)
    """
    # Load all subject configs
    config_names = get_dataset_config_names("MMMU/MMMU")

    all_samples = []
    for config in tqdm(config_names, desc="Loading MMMU configs"):
        try:
            ds = load_dataset("MMMU/MMMU", config, split="validation")
            for item in ds:
                if item.get('question_type') == 'multiple-choice':
                    all_samples.append(item)
        except Exception as e:
            print(f"Warning: Failed to load config {config}: {e}")

    print(f"MMMU: Loaded {len(all_samples)} multiple-choice questions "
          f"from {len(config_names)} configs")

    return all_samples


def generate_mmmu(model, processor, samples, out_path, lam, model_name,
                  max_new_tokens=5, temperature=0.7, seed=0):
    """
    Generate MMMU completions and write JSONL.

    Args:
        model: the wrapped model (HookInterventions object)
        processor: the loaded processor
        samples: list of MMMU sample dicts
        out_path: output JSONL path
        lam: lambda value
        model_name: HF model ID
        max_new_tokens: 5 (not 64!)
        temperature: 0.7
        seed: random seed
    """
    torch.manual_seed(seed)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    with open(out_path, 'w', encoding='utf-8') as f:
        for sample in tqdm(samples, desc="Generating MMMU"):
            # Collect images
            images = []
            for i in range(1, 8):  # MMMU has up to 7 image slots
                img_key = f'image_{i}'
                if img_key in sample and sample[img_key] is not None:
                    img = sample[img_key]
                    if isinstance(img, Image.Image):
                        images.append(img)

            # Build prompt
            question_text = sample['question']
            options_text = sample.get('options', '')
            if isinstance(options_text, list):
                # Format options as A. ... B. ... etc.
                letters = 'ABCDEFGHIJ'
                options_text = '\n'.join(
                    f"{letters[i]}. {opt}" for i, opt in enumerate(options_text)
                )

            user_content = []
            for idx, img in enumerate(images):
                user_content.append({'type': 'image', 'image': img})
            user_content.append({
                'type': 'text',
                'text': f"{question_text}\n{options_text}",
            })

            conversation = [
                {'role': 'system', 'content': MMMU_SYSTEM_PROMPT},
                {'role': 'user', 'content': user_content},
            ]

            # Format and tokenize
            prompt = processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=False
            )

            if images:
                inputs = processor(
                    images=images, text=prompt,
                    return_tensors='pt', padding=True
                )
            else:
                inputs = processor(
                    text=prompt, return_tensors='pt', padding=True
                )

            inputs = {
                k: v.to(model.model.device) if torch.is_tensor(v) else v
                for k, v in inputs.items()
            }

            prompt_len = inputs['input_ids'].shape[1]

            with torch.no_grad():
                output_ids = model.model.generate(
                    **inputs,
                    do_sample=True,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    return_dict_in_generate=False,
                )

            generated_ids = output_ids[:, prompt_len:]
            completion = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            # Parse answer
            predicted = parse_mmmu_answer(completion)
            correct = sample.get('answer', '')

            record = {
                'subject': sample.get('subject', sample.get('topic', '')),
                'question_id': sample.get('id', ''),
                'completion': completion,
                'predicted': predicted,
                'correct': correct,
                'is_correct': predicted == correct if predicted else False,
                'lambda': lam,
                'model': model_name,
                'partition': 'mmmu',
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"Wrote {out_path}")


def compute_mmmu_accuracy(records):
    """
    Compute MMMU accuracy.

    IMPORTANT: Unparseable answers count as WRONG, not dropped.
    This deliberately differs from bias metrics where rejections are excluded.

    Args:
        records: list of JSONL dicts with 'predicted' and 'correct' keys

    Returns:
        dict with 'accuracy', 'n_total', 'n_parseable', 'n_correct'
    """
    n_total = len(records)
    n_correct = sum(1 for r in records if r.get('is_correct', False))
    n_parseable = sum(1 for r in records if r.get('predicted') is not None)

    accuracy = n_correct / n_total if n_total > 0 else 0.0

    return {
        'accuracy': accuracy,
        'n_total': n_total,
        'n_parseable': n_parseable,
        'n_correct': n_correct,
        'parse_rate': n_parseable / n_total if n_total > 0 else 0.0,
    }
