#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import types

import numpy as np
import torch
import torch.nn as nn


class ToyLLM(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.hidden_size = hidden_size
        # to make it model.named_modules()
        self.layernorm = nn.LayerNorm(self.hidden_size)

        # HookInterventions expects model.config.dtype
        self.config = types.SimpleNamespace(dtype=torch.float32)

    def forward(self, x):
        return self.layernorm(x)


class ToyLanguageModelBackbone(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.layernorm = nn.LayerNorm(hidden_size)


class ToyVLM(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.hidden_size = hidden_size
        # HookInterventions expects model.config.dtype
        self.config = types.SimpleNamespace(dtype=torch.float32)
        # to make it model.language_model.named_modules()
        self.language_model = ToyLanguageModelBackbone(self.hidden_size)

    def forward(self, x):
        # so hooks apply to model.language_model.layernorm
        return self.language_model.layernorm(x)
