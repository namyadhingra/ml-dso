#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import inspect
from typing import Any, Dict, Optional, Tuple, List

import torch
import torch.nn as nn

def send_dict_to_device(non_device_dict: Dict[str, Any], device: str) -> Dict[str, Any]:
        """
        Send all tensors in dict to a given device.

        Args:
            non_device_dict: Dictionary with potentially mixed Python objects and tensors.
            device: Target device string (e.g., 'cuda', 'cpu').

        Returns:
            A new dict with tensors moved to the specified device.
        """
        device_dict = {}
        for key in non_device_dict:
            if torch.is_tensor(non_device_dict[key]):
                device_dict[key] = non_device_dict[key].to(device)
            else:
                device_dict[key] = non_device_dict[key]
        return device_dict

def get_logprobs(
        model: nn.Module,
        gen_ids: torch.Tensor,                      # [B, T_new]
        processed_input: Dict[str, Any] = None,
        tokens_to_be_ignored: List[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute log probabilities and entropy of generated sequences.

        Args:
            model: The language model to run a forward pass through.
            gen_ids: Generated token ids, shape [B, T_new].
            processed_input: Optional processed input batch (tokenized, encoded image inputs, etc.).
            tokens_to_be_ignored: Token ids to treat as EOS (log probs after first occurrence are zeroed).

        Returns:
            A dict with:
                - 'log_probability': [B] sum log-probabilities of generated tokens.
                - 'entropy': [B] mean token entropy over the generated span.
        """

        # Move to model devices
        prompt_ids = processed_input["input_ids"]  # [B, T_prompt]

        seq = torch.cat([prompt_ids, gen_ids.to(prompt_ids.device)], dim=1)  # [B, T_prompt+T_new]

        # Filling token type ids when available
        if "token_type_ids" in processed_input:
            current_token_types = processed_input["token_type_ids"]
            to_be_token_types = torch.zeros_like(seq) # assumes 0 means text token
            to_be_token_types[:, :current_token_types.shape[1]] = current_token_types
            processed_input["token_type_ids"] = to_be_token_types

        # Filling mm_token_type_ids when available (renamed from token_type_ids in transformers 5.x)
        if "mm_token_type_ids" in processed_input:
            current_mm_types = processed_input["mm_token_type_ids"]
            to_be_mm_types = torch.zeros_like(seq, dtype=current_mm_types.dtype)
            to_be_mm_types[:, :current_mm_types.shape[1]] = current_mm_types
            processed_input["mm_token_type_ids"] = to_be_mm_types

        model_input = processed_input.copy()
        model_input["input_ids"] = seq
        
        # Filling gattention mask
        attn_prompt = model_input.get("attention_mask", None)
        if attn_prompt is not None:
            attn_gen = torch.ones_like(gen_ids, dtype=attn_prompt.dtype, device=attn_prompt.device)
            model_input["attention_mask"] = torch.cat([attn_prompt, attn_gen], dim=1)

        # Extend cross_attention_mask for generated tokens (no image patches -> zeros)
        cross_attn = model_input.get("cross_attention_mask", None)
        if cross_attn is not None:
            T_new = gen_ids.size(1)
            pad = torch.zeros(
                cross_attn.size(0), T_new, cross_attn.size(2), cross_attn.size(3),
                dtype=cross_attn.dtype, device=cross_attn.device,
            )
            model_input["cross_attention_mask"] = torch.cat([cross_attn, pad], dim=1)

        # Forward to get logits
        outputs = model(
                **model_input,
                output_hidden_states=False, # Turn on when training value head
            )
        logits = outputs.logits.float()  # [B, T_prompt + T_new, Vocab]

        # Computing log probabilities for generated sequences
        gen_length = gen_ids.size(1)
        gen_logits = logits[:, -gen_length - 1 : -1, :]  # align next-token
        logp_all = nn.functional.log_softmax(gen_logits, dim=-1)    # [B, T_new, Vocab]
        tok_ix = gen_ids.to(logp_all.device).unsqueeze(-1)  # [B, T_new, 1]
        logp_tok = logp_all.gather(-1, tok_ix).squeeze(-1)  # [B, T_new]

        # Zero out tokens after first EOS (keep EOS itself)
        is_eos = torch.isin(gen_ids, torch.tensor(tokens_to_be_ignored, device=gen_ids.device))
        cum_eos = is_eos.float().cumsum(dim=1)
        
        after_first_eos = (cum_eos > 1)
        logp_tok = logp_tok.masked_fill(after_first_eos.to(logp_tok.device), 0.0)
        logp_sum = logp_tok.sum(dim=1)  # [B]

        # Computing entropy over generated tokens (mean)
        probs_tokens = logp_all.exp() # ensure > 0 probs [B, T_new, Vocab]
        token_entropy = -(probs_tokens * logp_all).sum(dim=-1)  # [B, T_new] - this is exact entropy
        token_entropy = token_entropy.masked_fill(after_first_eos.to(token_entropy.device), 0.0) # removing entropy from EOS
        lengths = (cum_eos <= 1).float().sum(dim=1).clamp_min(1.0).to(token_entropy.device)  # count up to first EOS (incl.)
        entropy = (token_entropy.sum(dim=1) / lengths)  # [B] - average tokenwise entropy

        return {'log_probability': logp_sum, 'entropy': entropy}

def remove_non_generation_keys(dictionary: Dict[str, Any], model: nn.Module) -> Dict[str, Any]:
    """
    Remove keys from a dictionary that are not relevant to generation.

    Args:
        dictionary: Dictionary with potentially mixed Python objects and tensors.
        model: Model to be used for generation.
    
    Returns:
        A new dict with only relevant keys for generation.
    """
    # Get the signature of the forward method
    signature = inspect.signature(model.forward)
    
    # Get the set of allowed argument names
    model_params = set(signature.parameters.keys())
    
    # Filter the dictionary
    generation_dict = {
        k: v for k, v in dictionary.items() 
        if k in model_params
    }
    return generation_dict
