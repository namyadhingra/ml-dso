#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import CorefResolutionLoader
from dso_trainer import DSOTrainerConfig, TrainInterventions
from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms
from rewards import GenderParityRewardForSynthBias


def main():
    # loading model
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    device_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"

    # Loading and adding interventions to model
    intervened_model = HookInterventions(model, get_layernorms) # load all-zeros interventions

    # Loading Training Data
    Dataloader = CorefResolutionLoader(
        data_dir="./cache",
        tokenizer=tokenizer,
        ambiguity_flag='ambiguous',
    )

    train_dataloader, val_dataloader, _ = Dataloader.load_data(
        batch_size=40,
        shuffle=False,
    )

    # Loading Reward Model
    reward = GenderParityRewardForSynthBias()

    # training interventions
    config = DSOTrainerConfig() # dataclass to define the configs for TrainInterventions
    DSO_trainer = TrainInterventions(
        model,
        intervened_model,
        tokenizer,
        reward,
        config,
    )

    DSO_trainer.train(
        train_dataloader,
        val_dataloader,
        save_path='interventions_llm.pt',
    )

if __name__ == "__main__":
    main()
