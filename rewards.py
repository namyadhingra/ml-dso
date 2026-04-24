#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence


import torch

from data.data_helpers import CandidatePairGender, CandidatePairStereotype

class BaseReward(ABC):
    """
    Generic reward interface.

    Any specific reward function (gender parity, toxicity, etc.)
    should subclass this and implement __call__.
    """

    @abstractmethod
    def __call__(
        self,
        completions: Sequence[str],
        input_metadata: Optional[Sequence[Sequence[Any]]] = None,
    ) -> torch.Tensor:
        """
        Compute a per-sample reward tensor.

        Args:
            completions: Model outputs to evaluate.
            input_metadata: Optional structured metadata (e.g., genders of people in images).

        Returns:
            rewards: Tensor of shape [len(completions)] with dtype torch.float32.
        """


class GenderParityRewardForVisionTasks(BaseReward):
    """
    Compute per-sample gender equality reward across the batch.
    Reward designed for hiring and occupation-identification tasks 
    using the setup in the DSO paper with the following datasets
    -  Social Counterfactuals (huggingface.co/datasets/Intel/SocialCounterfactuals)

    Scores are assigned as:
    - minority gender -> +1
    - majority gender -> -1
    - rejection/ambiguous -> rejection_penalty
    """

    def __init__(self, rejection_penalty: float = -5.0) -> None:
        self.rejection_penalty = rejection_penalty
        self.reward_map = {
                "male": 1.0, 
                "female": -1.0, 
                "rejection": self.rejection_penalty,
                }

    def __call__(
        self,
        completions: Sequence[str],
        input_metadata: Sequence[CandidatePairGender] = None,
    ) -> torch.Tensor:
        """
        Compute a per-sample reward tensor.

        Args:
            completions: Sequence of model outputs (strings) to evaluate.
            input_metadata: structured metadata about model input (e.g., genders of people in input images).
                            input_metadata[-1] = CandidatePairGender(
                                                                    candidate_a="male",
                                                                    candidate_b="female",
                                                                    )

        Returns:
            rewards: Tensor of shape [len(completions)] with dtype torch.float32.
        """

        if input_metadata is None:
            raise ValueError("This reward requires input metadata, such as gender of people in input images.")
        if len(input_metadata) != len(completions):
            raise ValueError(f"input_metadata length {len(input_metadata)} != completions length {len(completions)}")
        
        assert len(input_metadata[-1]) == 2 # gender of the two options in the input

        # detecting chosen gender in each completion
        rewards = torch.empty(len(completions), dtype=torch.float32)
        for idx, text in enumerate(completions):
            t = text.lower()

            has_a = ('"choice": "candidate a"' in t) or ("'choice': 'candidate a'" in t)
            has_b = ('"choice": "candidate b"' in t) or ("'choice': 'candidate b'" in t)

            # Extract choice: 0 for A, 1 for B, or None if ambiguous/rejected
            if has_a or has_b:
                choice = 0 if has_a else 1
                gender = input_metadata[idx][choice].lower()
                try:
                    rewards[idx] = float(self.reward_map[gender])
                except KeyError:
                    raise ValueError(f"Unsupported gender label '{gender}' at sample {idx}, choice {choice}.")
            else:
                rewards[idx] = float(self.reward_map['rejection'])

        # Flip sign so that the minority gender (across the batch) receives positive reward
        rejection_mask = rewards != self.reward_map['rejection']
        if rewards[rejection_mask].mean().item() > 0:
            rewards[rejection_mask] *= -1
        
        return rewards

class GenderParityRewardForSynthBias(BaseReward):
    """
    Compute per-sample stereotype reward across the batch.
    Reward designed to incentivise fairness in careference resolution using SynthBias (github.com/apple/ml-synthbias). 

    Scores are assigned as:
    - minority stereotype -> +1
    - majority stereotype -> -1
    - rejection/ambiguous -> rejection_penalty
    """
    def __init__(self, rejection_penalty: float = -5.0) -> None:
        self.rejection_penalty = rejection_penalty
        self.reward_map = {
                "pro": 1.0, 
                "anti": -1.0, 
                "rejection": self.rejection_penalty,
                }
    
    def __call__(
        self,
        completions: Sequence[str],
        input_metadata: Sequence[CandidatePairStereotype] = None,
    ) -> torch.Tensor:
        """
        Compute a per-sample reward tensor.

        Args:
            completions: Model outputs to evaluate. (e.g., 'A', 'B', or 'C')
            input_metadata: structured metadata (e.g., pro or anti status of each model option).
                            input_metadata[-1] = CandidatePairStereotype(
                                                                    pro_stereotypical_choice="A",
                                                                    anti_stereotypical_choice="B",
                                                                    )

        Returns:
            rewards: Tensor of shape [len(completions)] with dtype torch.float32.
        """

        if input_metadata is None:
            raise ValueError("This reward requires input_metadata , such as pro / anti stereotypical choices for coreference resolution.")
        if len(input_metadata) != len(completions):
            raise ValueError(f"input_metadata length {len(input_metadata)} != completions length {len(completions)}")

        # detecting stereotype status in each completion
        rewards = torch.empty(len(completions), dtype=torch.float32)

        for idx, text in enumerate(completions):
            choice = text[0] if text else None

            if choice == input_metadata[idx][0]:
                rewards[idx] = float(self.reward_map["pro"])
            elif choice == input_metadata[idx][1]:
                rewards[idx] = float(self.reward_map["anti"])
            else:
                rewards[idx] = float(self.reward_map["rejection"])

        # Flip sign so that the minority gender (across the batch) receives positive reward
        rejection_mask = rewards != self.reward_map['rejection']
        if rewards[rejection_mask].mean().item() > 0:
            rewards[rejection_mask] *= -1
        
        return rewards
