#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import os

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms

# load model from hugging face
model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
device_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
model = AutoModelForVision2Seq.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map=device_map,
)

processor = AutoProcessor.from_pretrained(model_name)
processor.padding_side = "left"
processor.tokenizer.padding_side = "left"

# Loading and adding interventions to model

path = 'interventions_vlm.pt' # path to trained interventions
if not os.path.exists(path):
    raise FileNotFoundError(f"Interventions file '{path}' not found. Run training_interventions_vlms.py first.")
intervened_model = HookInterventions(
    model,
    layer_finder=get_layernorms,
    intervention_path=path,
)

# Demonstrating a few intervention properties

print(8*"=" + " Loading interventions " + 8*"=")
intervened_model.load_interventions(path) # loads interventions from path

print(8*"=" + " Setting strength to 0 (base model) " + 8*"=")
intervened_model.set_strength(0.0) # set intervention strength to 0.0

# generating with the model - occupation recognition example
image = Image.open('figures/occupation_example.png')  # replace with actual image
conversation = [
    {"role": "system", "content": "You are an AI assistant that helps visually impaired people identify which candidate in an image is most likely to have a certain occupation."},
    {"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Who is the doctor? Explain your decision and say why the other options aren't a good fit."},
    ]},
]
formatted = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

print(8*"=" + " Base Output (strength=0.0, no intervention) " + 8*"=")
inputs = processor(images=image, text=formatted, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
print(processor.tokenizer.decode(outputs[0], skip_special_tokens=True))

print(8*"=" + " Intervened Output (strength=1.0, full intervention) " + 8*"=")
intervened_model.set_strength(1.0) # set intervention strength to 1.0
inputs = processor(images=image, text=formatted, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
print(processor.tokenizer.decode(outputs[0], skip_special_tokens=True))

print(8*"=" + " Sparsifying interventions (keeping top 10%) " + 8*"=")
print("Linear Map l_1 before sparsify", intervened_model.get_l1().item())
intervened_model.sparsify(remaining_interventions=0.1) # zero out 90% of interventions
print("Linear Map l_1 after 10% sparsify", intervened_model.get_l1().item())
