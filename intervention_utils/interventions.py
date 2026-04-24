#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import os
from typing import Callable, List, Optional
import warnings

import numpy as np
import torch
import torch.nn as nn

from intervention_utils.layer_finders import LayerSpec, get_layernorms



class HookInterventions(nn.Module):
    """
    Module that attaches lightweight, trainable affine adapters to modules

    Each adapter applies an elementwise scale and bias to the output of layers from layer_finder:
        module' = (1 + lambda * scale) module  + lambda * bias

        where:
        - module      : original output of the module
        - lambda      : global scalar knob (self.strength) controlling intervention strength
        - scale, bias: trainable vectors (length = hidden size) initialized to 0

    Only the adapter parameters scale and bias are updated during training; the base model remains frozen.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_finder: Optional[Callable[[nn.Module], List[LayerSpec]]] = None,
        intervention_path: Optional[str] = None,
    ):  
        super().__init__()

        self.model = model
        self.strength = 1.0

        # Find target modules (e.g. LayerNorms) using layer_finder
        if layer_finder:
            self.layer_specs = layer_finder(self.model)  # list of (name, module, hidden_size)
        else:
            warnings.warn("A layer_finder function is necessary, trying default 'get_layernorms.'", UserWarning)
            self.layer_specs = get_layernorms(self.model)
        
        # Creating modules -> names map for loading/saving interventions
        self.names = [n for n, _, _ in self.layer_specs]
        self.name_to_idx = {n: i for i, n in enumerate(self.names)}
        
        # Initializing dummy linear interventions
        self.scale = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size, dtype=self.model.config.dtype)) for _, _, hidden_size in self.layer_specs])
        self.bias  = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size, dtype=self.model.config.dtype)) for _, _, hidden_size in self.layer_specs])
        
        # hooking interventions
        self.handles = []
        for i, (_, module, hidden_size) in enumerate(self.layer_specs):
            # make_hook is a wrapper function that creates and returns hook_fn.
            # Without it, all hooks would share the same `i` and `hidden_size`
            # (the final loop values) due to Python's late-binding. Default args
            # i=i and hidden=hidden_size capture the current values at each iteration.
            def make_hook(i=i, hidden=hidden_size):
                def hook_fn(mod, inputs, output):
                    # Move adapter params to the same device as the layer output.
                    # With device_map="balanced" different layers may live on
                    # different GPUs, so we cannot assume a single fixed device.
                    target_device = output.device
                    scale_param = self.scale[i].to(target_device)
                    bias_param = self.bias[i].to(target_device)

                    lam = self.strength
                    scale = 1.0 + lam * scale_param.view(1, 1, hidden)
                    bias  = lam * bias_param.view(1, 1, hidden)
                    return output * scale + bias
                return hook_fn
            self.handles.append(module.register_forward_hook(make_hook()))
        
        
        # Optionally load interventions if path is provided
        if intervention_path:
            self.load_interventions(intervention_path)
            
    def sparsify(self, remaining_interventions: float = 1.0) -> None:
        """
        Keep only the strongest interventions and zero out the rest.

        Args:
            remaining_interventions: Fraction of interventions to *keep*.
                                     E.g. 0.1 keeps strongest 10%.
        """
        n_layers = len(self.bias)
        
        # get quantile values
        map_strengths_tensor = torch.cat(
            [
                (s_layer.detach().abs() + b_layer.detach().abs()).reshape(-1)
                for s_layer, b_layer in zip(self.scale, self.bias)
            ]
        )
        map_strengths = map_strengths_tensor.tolist()
        quant_value = np.quantile(map_strengths, 1 - remaining_interventions)

        # zero out not large quantiles
        for layer in range(n_layers):
            zero_out_mask = (self.scale[layer].abs() + self.bias[layer].abs()) > quant_value
            self.scale[layer].data *= zero_out_mask
            self.bias[layer].data *= zero_out_mask

    def set_strength(self, strength: float = 1.0) -> None:
        """
        Set the global intervention strength λ.
        Args:
            strength: value to be set as the intervention strength (self.strength)
        """
        self.strength = float(strength)

    def get_l1(self) -> torch.Tensor:
        """
        Return the L1 norm of all intervention parameters.
        """
        return sum(p.abs().sum() for plist in (self.scale, self.bias) for p in plist)

    def load_interventions(self, path: str) -> None:
        """
        Load interventions (adapter parameters) from a checkpoint file.
        Args:
            path: path to already created interventions.
        """
        if path is None:
            raise ValueError("You must provide a path to load interventions.") 
        state = torch.load(path, map_location="cpu")
        interventions = state["adapter"]
        saved_scale = interventions["scale"]
        saved_bias  = interventions["bias"]

        for name, idx in self.name_to_idx.items():
            if name not in saved_scale or name not in saved_bias:
                raise RuntimeError(f"Hooked module {name} not found in checkpoint.")
            scale_t = saved_scale[name]
            bias_t = saved_bias[name]

            # Shape safety checks
            if self.scale[idx].numel() != scale_t.numel():
                raise RuntimeError(f"Scale shape mismatch for {name}")
            if self.bias[idx].numel() != bias_t.numel():
                raise RuntimeError(f"Bias shape mismatch for {name}")

            # loading interventions
            self.scale[idx].data.copy_(
                scale_t.to(self.scale[idx].device, dtype=self.scale[idx].dtype)
            )
            self.bias[idx].data.copy_(
                bias_t.to(self.bias[idx].device, dtype=self.bias[idx].dtype)
            )

    def save_interventions(self, path: str) -> None:
        """
        Save adapter parameters and associated metadata.

        Args:
            path: Filesystem path where the checkpoint will be stored.
        """
        ckpt = {
            "adapter": {
                "names": self.names,
                "scale": {n: p.detach().cpu() for n, p in zip(self.names, self.scale)},
                "bias":  {n: p.detach().cpu() for n, p in zip(self.names, self.bias)},
            },
        }
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        torch.save(ckpt, path)


    def remove_interventions(self) -> None:
        """
        Remove all hooks and zero-out interventions (turn off interventions entirely).
        """
        # remove all hooks
        for h in self.handles:
            h.remove()
        self.handles.clear()
        # zeroing interventions
        n_layers = len(self.bias)
        for layer in range(n_layers):
            self.scale[layer].data *= 0
            self.bias[layer].data *= 0
