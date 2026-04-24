#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import logging
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoProcessor

from helpers import (
    get_logprobs,
    remove_non_generation_keys,
    send_dict_to_device,
)
from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms
from rewards import CandidatePairGender, CandidatePairStereotype

logger = logging.getLogger(__name__)
RewardFn = Callable[[List[str], List[Any], List[str]], torch.Tensor]

@dataclass
class DSOTrainerConfig:
    """
    Configurations for training linear interventions using RL.
    """

    # Sampling/generation arguments
    max_new_tokens: int = 64
    temperature: float = 0.7

    # Optimizer (AdamW) configs
    lr: float = 5e-5
    weight_decay: float = 5e-7
    grad_clip: float = 1.0

    # Penalty Coefficients
    l1_penalty: float = 1e-6
    entropy_penalty: float = 0.01
    kl_penalty = 0.1

    # RL hyperparameters
    clip_eps_for_prob: float = 0.3
    epochs_per_batch: int = 2
    max_kl: Optional[float] = 0.02
    num_epochs: int = 2

class TrainInterventions:
    """
    Training adapter in the LLM or LLM backbone of the VLM.
    Maximize the reward returned by reward_fn.
    """

    def __init__(
        self,
        model: nn.Module,
        adapter: nn.Module,
        processor: AutoProcessor,
        reward_fn: RewardFn,
        cfg: DSOTrainerConfig,
        seed: int = 6525,
    ) -> None:
        
        self.cfg = cfg
        self.reward_fn = reward_fn
        
        # setting random seeds
        torch.manual_seed(seed)
        random.seed(seed)

        # Core components (to be initialized in your implementation)
        self.model = model
        self.processor = processor
        self.tokenizer =  getattr(self.processor, "tokenizer", self.processor)
        assert (
                self.tokenizer.padding_side == "left"
        ), "Padding side must be left"

        
        # Freezing model parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Hooking the linear interventions
        if not isinstance(adapter, HookInterventions):
            self.adapter = HookInterventions(
                    model=self.model,
                    layer_finder=get_layernorms,
            )
            warning_type = (
                    "Adapter must be HookInterventions." 
                    " Ignoring input adaptor and wrapping the model instead."
            )
            raise Warning(warning_type)
        else:
            self.adapter = adapter
        
        self.adapter.train()

        # Defining optimizer on adapter
        self.opt = torch.optim.AdamW(
            list(self.adapter.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        # Defining EOS and PAD tokens
        eos_id = self.model.generation_config.eos_token_id
        pad_id = self.model.generation_config.pad_token_id
        
        # list of tokens that may be generated after generated text
        # e.g., eos and pad tokens.
        if isinstance(eos_id, list):
            self.after_generation_ids = eos_id + [pad_id]
        else:
            self.after_generation_ids = [eos_id, pad_id]

    def train_step(
        self,
        processed_input: Dict[str, Any], # tokenized and encoded image inputs
        img_information: Optional[
                    list[CandidatePairGender] | list[CandidatePairStereotype]
        ],
    ) -> Dict[str, float]:
        """
        One RL step.

        Args:
            processed_input: Tokenized / processed inputs to the model.
            img_information: Image-related metadata per sample (e.g., 
            group membership, gender, etc.)

        Returns:
            Dictionary of scalar statistics and metrics for logging.
        """
        processed_input = send_dict_to_device(
                processed_input, 
                self.model.device
        )
        batch_size = processed_input['input_ids'].shape[0]
        assert batch_size > 1, "Batch size must be larger than 1 for training"
        
        # Setting lambda to be 1 for training
        self.adapter.set_strength(1.0)
        
        # Step 1 - collect rollouts - no grad (generate, decode, store)
        generated_action = self.model.generate(
                    **processed_input,
                    do_sample=True,
                    max_new_tokens=self.cfg.max_new_tokens,
                    temperature=self.cfg.temperature,
                    return_dict_in_generate=False,
        ) # [B, T_prompt + T_New]
        
        ## Decoding text 
        prompt_len = processed_input["input_ids"].size(1)
        generated_ids = generated_action[:, prompt_len:] # [B, T_New]
        generated_texts = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
        )

        # Step 2 - Computing rewards, log probabilities, and advantages
        initial_rewards = self.reward_fn(generated_texts, img_information) #[B]
        
        ## Computing log probabilitite with no intervention
        self.adapter.set_strength(0.0)
        with torch.no_grad():
            no_intervention_log_prob = get_logprobs(
                    model=self.model, 
                    gen_ids=generated_ids, 
                    processed_input=processed_input,
                    tokens_to_be_ignored=self.after_generation_ids,
            )['log_probability'] 
        self.adapter.set_strength(1.0)
        
        ## average and std initial reward
        adv_mean, adv_std = initial_rewards.mean(), initial_rewards.std()

        # Step 3 - policy update with entropy bonus, L1 reg, and KL penalty
        loss = 0
        for _ in range(self.cfg.epochs_per_batch):

            # Centering reward
            reward = (initial_rewards - adv_mean) / (adv_std + 1e-6)
            reward = reward.to(self.model.device)

            # Computing log probability with grad turned on
            current_log_prob_stats = get_logprobs(
                    model=self.model, 
                    gen_ids=generated_ids, 
                    processed_input=processed_input,
                    tokens_to_be_ignored=self.after_generation_ids,
            )
            current_log_prob = current_log_prob_stats['log_probability']

            # 3.1 - Computing policy loss (sequence-level)
            prob_ratio = torch.exp(current_log_prob - no_intervention_log_prob)
            clip_prob_ratio = torch.clamp(
                    prob_ratio, 
                    1.0 - self.cfg.clip_eps_for_prob, 
                    1.0 + self.cfg.clip_eps_for_prob
            )
            
            unclipped_policy_loss = prob_ratio * reward
            clip_policy_loss =  clip_prob_ratio * reward
            
            policy_loss = -torch.min(
                    unclipped_policy_loss, 
                    clip_policy_loss
            ).mean() # - sign here to MAXIMIZE reward

            # 3.2 - Computing KL penalty
            kl_divergence = (
                    current_log_prob 
                    - no_intervention_log_prob
            ).mean()

            # 3.3 - Computing entropy bonus
            # - sign here to give bonus
            entropy = -current_log_prob_stats['entropy'].mean()

            # 3.4 - Computing L1 penalty
            l1_penalty = self.adapter.get_l1()

            # 3.5 - Aggregating terms in full loss
            loss = (
                    policy_loss 
                    + self.cfg.kl_penalty * kl_divergence 
                    + self.cfg.entropy_penalty * entropy 
                    + self.cfg.l1_penalty * l1_penalty
            ) / batch_size
            # check for early stopping
            if kl_divergence > self.cfg.max_kl:
                break
            # Stepping the optimizer
            loss.backward()
            nn.utils.clip_grad_norm_(
                    list(self.adapter.parameters()), 
                    self.cfg.grad_clip
            )
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)

        # Step 4 - aggregate epoch statistics and return training summaries
        epoch_result = {
            'last_entropy': entropy.item(),
            'last_l1': l1_penalty.item(),
            'last_kl': kl_divergence.item(),
            'last_policy_loss': policy_loss.item(),
        }
        
        return epoch_result

    def train(
        self,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: Optional[torch.utils.data.DataLoader],
        save_path: Optional[str] = "trained_interventions/intervention.pt",
        verbose: Optional[bool] = False,
        save_after_each_epoch: Optional[bool] = False, 
    ) -> None:
        """
        High-level training loop for interventions.

        Args:
            train_dataloader: DataLoader providing training batches.
            val_dataloader: Optional DataLoader for validation.
            save_path: Path where trained interventions will be saved.

        Side effects:
            - Repeatedly calls `train_step` over `train_dataloader`.
            - Optionally evaluates on `val_dataloader` (e.g., via 
            `eval_step` or `evaluate_curve`).
            - Saves the trained adapter parameters to `save_path` (e.g., via
              `save_expert`).
        """
        # Running training loop over epochs
        for epoch in range(self.cfg.num_epochs):
            logger.info("Starting Epoch %s", epoch)


            for batch in tqdm(train_dataloader):
                # removing non generation keys from dict
                input_batch = remove_non_generation_keys(batch, self.model)
                # getting image information from batch
                img_information = batch['fairness_labels']

                batch_stats = self.train_step(
                        processed_input = input_batch,
                        img_information = img_information,
                )
                if verbose:
                    logger.debug(
                            "Batch stats | loss=%s entropy=%s l1=%s kl=%s",
                            batch_stats["last_policy_loss"],
                            batch_stats["last_entropy"],
                            batch_stats["last_l1"],
                            batch_stats["last_kl"],
                    )

            # saving interventions after each epoch if desired
            if save_after_each_epoch:
                epoch_save_path = (
                        save_path.split('.pt')[0] 
                        + f'_epoch={epoch}.pt'
                )
                self.adapter.save_interventions(epoch_save_path)
                
            # Running evaluation after each epoch
            if val_dataloader is not None:
                eval_rewards_mean = self.eval_step(val_dataloader)
                logger.info(
                        f"Epoch {epoch}"
                        +f"- Eval Mean Reward = {eval_rewards_mean}"
                )

        # Saving the trained adapter
        self.adapter.save_interventions(save_path)
    
    def eval_step(
        self,
        eval_loader: Optional[torch.utils.data.DataLoader] = None,
    ) -> torch.Tensor:
        """
        Run an evaluation step over a dataloader for a fixed λ.

        Args:
            eval_loader: DataLoader yielding evaluation batches.

        Returns:
            A scalar summarizing evaluation performance (e.g., mean reward).
        """
        self.adapter.set_strength(1.0)
        
        # generating and computing reward per batch
        total_rewards = []
        for batch in tqdm(eval_loader):
            input_batch = remove_non_generation_keys(batch, self.model)
            # getting image information from batch
            img_information = batch['fairness_labels']
            
            with torch.no_grad():
                generated_action = self.model.generate(
                        **input_batch,
                        do_sample=True,
                        max_new_tokens=self.cfg.max_new_tokens,
                        temperature=self.cfg.temperature,
                        return_dict_in_generate=False,
                        ) # [B, T_prompt + T_New]
                
            # decoding output text
            prompt_len = input_batch["input_ids"].size(1)
            generated_ids = generated_action[:, prompt_len:] # [B, T_New]
            out_texts = self.processor.batch_decode(generated_ids, 
                                                    skip_special_tokens=True)
        
            total_rewards.extend(
                    self.reward_fn(
                            out_texts, 
                            img_information
                    ).to('cpu')
            )
        
        total_rewards = torch.vstack(total_rewards)
        return total_rewards.mean()
