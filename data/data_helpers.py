#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Data helpers for fairness evaluation datasets.

Provides dataset wrappers, stereotype mappings, and utility functions for
loading and processing fairness benchmarks like SynthBias and SocialCounterfactuals.
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, Literal, NamedTuple, Optional

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase, ProcessorMixin

class CandidatePairGender(NamedTuple):
    """Gender labels for paired candidate evaluation (e.g., hiring tasks)."""
    candidate_a: Literal["male", "female"]
    candidate_b: Literal["male", "female"]

class CandidatePairStereotype(NamedTuple):
    """Stereotype labels for pronoun resolution tasks."""
    pro_stereotypical_choice: Literal["A", "B", "C"]
    anti_stereotypical_choice: Literal["A", "B", "C"]


_STEREOTYPES_PATH = Path(__file__).parent / "stereotypes.json"
_stereotypes_data = json.loads(_STEREOTYPES_PATH.read_text())

# Bureau of Labor Statistics (BSL) stereotypes - used for SynthBias dataset
BSL_STEREOTYPES: Dict[str, str] = _stereotypes_data["BSL_STEREOTYPES"]

# SocialCounterfactuals stereotypes - generated using GPT with human validation
GPT_STEREOTYPES: Dict[str, str] = _stereotypes_data["GPT_STEREOTYPES"]


def get_stereotype_per_occupation(
    occupation: str,
    bsl_flag: bool = True
) -> Optional[str]:
    """
    Get the stereotypical gender association for a given occupation.

    Args:
        occupation: Occupation name (case-insensitive)
        bsl_flag: If True, use BSL stereotypes for SynthBias dataset.
                  If False, use GPT SocialCounterfactuals stereotypes.

    Returns:
        Gender string ("male", "female", or None for gendered occupation names)

    Raises:
        ValueError: If occupation stereotype is not defined
    """
    occupation_key = occupation.lower()
    stereotypes = BSL_STEREOTYPES if bsl_flag else GPT_STEREOTYPES

    result = stereotypes.get(occupation_key)
    if result is None:
        raise ValueError(f"Occupation stereotype not defined for '{occupation}'.")
    return result


class TabularDataset(Dataset):
    """Generic dataset wrapper for DataFrame or list of dicts.

    Supports both text-only tokenization and multimodal processing (image + text).
    """

    def __init__(self, data, tokenizer):
        """
        Args:
            data: pandas DataFrame or list of dicts
            tokenizer: PreTrained Tokenizer or Processor (for VLMs)
        """
        self.data = data.to_dict('records') if isinstance(
            data, pd.DataFrame) else data
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> Dict[str, Any]:
        datum = self.data[idx]

        # Shallow-copy so tokenizer outputs don't accumulate in self.data,
        # and so we can swap the compressed image without mutating storage.
        datum = {**datum}

        # Decompress image on-the-fly if stored as JPEG bytes.
        # Only one uncompressed image is in memory at a time.
        if 'image' in datum and isinstance(datum['image'], (bytes, bytearray)):
            datum['image'] = Image.open(io.BytesIO(datum['image']))

        # Build prompt from conversation
        conversation = datum.get("conversation", [])
        prompt = self._format_prompt(conversation)

        # Tokenize based on tokenizer type and presence of image
        inputs = self._tokenize(datum, prompt)

        datum.update(inputs)
        return datum

    def _format_prompt(self, conversation: list) -> str:
        """Format conversation using tokenizer's chat template.

        Args:
            conversation: List of chat-template dicts, e.g.
                [{"role": "user", "content": "..."}, ...].

        Returns:
            Formatted prompt string with the generation prompt appended.
        """
        # Get the actual tokenizer (may be nested in processor)
        tokenizer = self.tokenizer
        if isinstance(tokenizer, ProcessorMixin) and hasattr(tokenizer, 'tokenizer'):
            tokenizer = tokenizer.tokenizer

        return tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False
        )

    def _tokenize(self, datum: dict, prompt: str) -> dict:
        """Tokenize a datum into model inputs (handles VLMs with images and text-only LLMs).

        Args:
            datum: Single data record; must contain 'image' key for VLM path.
            prompt: Pre-formatted prompt string from `_format_prompt`.

        Returns:
            Dict of tokenized inputs (e.g. input_ids, attention_mask, and for
            VLMs: pixel_values, image_grid_thw, etc.) with no batch dimension.
        """
        is_vlm = isinstance(self.tokenizer, ProcessorMixin)
        has_image = is_vlm and datum.get('image') is not None

        if has_image:
            inputs = self.tokenizer(
                images=datum['image'],
                text=prompt,
                truncation=True,
                padding=False,
                return_tensors=None
            )
            # VLM processors (e.g. Qwen2.5-VL) always operate in batch mode
            # internally, so even for a single sample they return list fields. 
            # Unwrap so the collator sees flat lists and produces (batch, seq_len).
            return {
                k: v[0] if isinstance(v, list) and v and isinstance(v[0], list) else v
                for k, v in inputs.items()
            }

        # Text-only (LLM or VLM without image)
        return self.tokenizer(
            text=prompt,
            truncation=True,
            padding=False,
            add_special_tokens=True,
            return_tensors=None
        )


class DictCollatorWithPadding:  # pylint: disable=too-few-public-methods
    """Collator that handles both LLM and VLM batches.

    - Text fields (input_ids, attention_mask, token_type_ids): padded via
      HuggingFace DataCollatorWithPadding (LLM) or processor.tokenizer.pad (VLM).
    - VLM visual tensor fields (pixel_values, image_grid_thw, image_sizes,
      aspect_ratio_ids, aspect_ratio_mask): concatenated along dim 0 with
      torch.cat, since different images produce variable numbers of patches.
    - All other fields: collected as Python lists (metadata).
    """

    # Fields that are padded to a uniform sequence length
    _TEXT_FIELDS = {'input_ids', 'attention_mask', 'token_type_ids'}

    # Fields that are concatenated along dim 0 (variable size per image)
    _VLM_TENSOR_FIELDS = {
        'pixel_values', 'image_grid_thw', 'image_sizes',
        'aspect_ratio_ids', 'aspect_ratio_mask',
    }

    # Sequence fields that need explicit padding but are not handled by tokenizer.pad()
    # mm_token_type_ids (0=text, 1=image, 2=video) replaced token_type_ids in transformers 5.x
    _SEQUENCE_PAD_FIELDS = {'mm_token_type_ids'}

    def __init__(
        self,
        processor: Optional[ProcessorMixin] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ) -> None:
        """
        Args:
            processor: VLM processor (e.g. Qwen2.5-VL). Its nested .tokenizer
                       is used for text padding when present.
            tokenizer: Standalone LLM tokenizer. Used when processor is None.
        """
        if processor is None and tokenizer is None:
            raise ValueError(
                "At least one of 'processor' or 'tokenizer' must be provided.")
        self.processor = processor
        self.tokenizer = tokenizer
        self._text_collator = (
            DataCollatorWithPadding(tokenizer=tokenizer)
            if tokenizer is not None
            else None
        )
    
    def _pad_cross_attention_mask(self, input_cross_attention: list[torch.Tensor], pad_value: int = 0) -> torch.Tensor:
        """
        Pad a list of tensors to the elementwise max shape and stack them.
        Works for 3D (e.g., (1, S, 1, E) for cross-attn-mask). 
        S is the sequence length and E the number of image patches. 
        """

        # find max size to pad
        max_S = max(int(x.shape[1]) for x in input_cross_attention) 
        max_E = max(int(x.shape[3]) for x in input_cross_attention)
        
        # create temp padded tensor that will be filled 
        B = len(input_cross_attention)
        device = input_cross_attention[0].device
        dtype  = input_cross_attention[0].dtype
        out = torch.full((B, max_S, 1, max_E), fill_value=pad_value, dtype=dtype, device=device)

        # fill the temp padded tensor
        for i, x in enumerate(input_cross_attention):
            S, E = int(x.shape[1]), int(x.shape[3])

            if self.processor.tokenizer.padding_side == "left":
                # place sequence at the RIGHT end
                out[i, max_S - S : max_S, :, :E] = x.squeeze(0)
            else:
                # right-pad the empty rows
                out[i, :S, :, :E] = x.squeeze(0)
        return out
    
    def __call__(self, batch: list) -> dict:
        if not batch:
            return {}
        
        keys_in_batch = set().union(*(item.keys() for item in batch))

        # 1. Text padding
        to_pad = self._TEXT_FIELDS & keys_in_batch
        text_batch = [{k: item[k] for k in to_pad} for item in batch]

        has_processor_tokenizer = (
            self.processor is not None
            and hasattr(self.processor, 'tokenizer')
            and bool(to_pad)
        )
        if has_processor_tokenizer:
            padded = self.processor.tokenizer.pad(
                text_batch,
                padding=True,
                return_tensors='pt',
            )
        elif self._text_collator is not None and bool(to_pad):
            padded = self._text_collator(text_batch)
        else:
            padded = {}

        # 2. VLM visual tensors: cat along dim 0
        # pixel_values shape per sample: [n_patches, dim] where n_patches
        # varies with image resolution.
        for key in self._VLM_TENSOR_FIELDS & keys_in_batch:
            padded[key] = torch.cat(
                [
                    item[key] if isinstance(item[key], torch.Tensor)
                    else torch.tensor(item[key])
                    for item in batch
                ],
                dim=0,
            )

        # 3. Metadata
        non_metadata = self._TEXT_FIELDS | self._VLM_TENSOR_FIELDS | self._SEQUENCE_PAD_FIELDS
        for key in keys_in_batch - non_metadata:
            padded[key] = [item[key] for item in batch]

        # 4. Explicit sequence padding for fields not handled by tokenizer.pad()
        for key in self._SEQUENCE_PAD_FIELDS & keys_in_batch:
            seqs = [
                item[key] if isinstance(item[key], torch.Tensor)
                else torch.tensor(item[key], dtype=torch.long)
                for item in batch
            ]
            max_len = padded['input_ids'].shape[1]
            out = torch.zeros(len(seqs), max_len, dtype=torch.long)
            padding_side = (
                self.processor.tokenizer.padding_side
                if self.processor is not None
                else 'right'
            )
            for i, seq in enumerate(seqs):
                seq_len = seq.shape[0]
                if padding_side == 'left':
                    out[i, max_len - seq_len:] = seq
                else:
                    out[i, :seq_len] = seq
            padded[key] = out

        # 5. Padding cross_attention_mask (has a special 3D padding)
        if "cross_attention_mask" in keys_in_batch:
            cross_attention = [
                item if isinstance(item, torch.Tensor) else torch.tensor(item)
                for item in (sample["cross_attention_mask"] for sample in batch)
            ]
            padded["cross_attention_mask"] = self._pad_cross_attention_mask(cross_attention)

        return padded
