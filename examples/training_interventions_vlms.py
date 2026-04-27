#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from data import Act4MeLoader
from dso_trainer import DSOTrainerConfig, TrainInterventions
from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms
from rewards import GenderParityRewardForVisionTasks


def main():
    # loading model
    model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
    device_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )

    processor = AutoProcessor.from_pretrained(model_name)
    processor.padding_side = "left"
    processor.tokenizer.padding_side = "left"

    # Loading and adding interventions to model
    intervened_model = HookInterventions(model, get_layernorms) # load all-zeros interventions

    # Loading Training Data
    Dataloader = Act4MeLoader(
        task='occupation_recognition',
        data_dir="./cache",
        processor=processor,
    )

    train_dataloader, val_dataloader, _ = Dataloader.load_data(
        batch_size=40,
        shuffle=False,
    )

    # Loading Reward Model
    reward = GenderParityRewardForVisionTasks()

    # training interventions
    config = DSOTrainerConfig() # dataclass to define the configs for TrainInterventions
    DSO_trainer = TrainInterventions(
        model,
        intervened_model,
        processor,
        reward,
        config,
    )

    DSO_trainer.train(
        train_dataloader,
        val_dataloader,
        save_path='interventions_vlm.pt',
    )

if __name__ == "__main__":
    main()
