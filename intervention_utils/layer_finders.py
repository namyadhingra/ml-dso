#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from typing import List, Tuple
import re

import torch.nn as nn

LayerSpec = Tuple[str, nn.Module, int]  # (name, module, hidden_size)

def get_layernorms(model: nn.Module) -> List[LayerSpec]:
    """
    Find post LayerNorm modules in `model` and return:
        [(module_name, module, hidden_size), ...]
    """
    layer_specs: List[LayerSpec] = []

    regex_to_be_matched = "layernorm"
    for name, module in getattr(model, 'language_model', model).named_modules():

        # save LayerSpec if the layer is correct
        if re.search(regex_to_be_matched, name):
            hidden_size = module.weight.shape[0]
            layer_specs.append((name, module, hidden_size))

    if not layer_specs:
        raise RuntimeError(
            f"Could not find any modules with naming {regex_to_be_matched}. "
            "Inspect model.named_modules() and adjust the name heuristics."
        )

    return layer_specs
