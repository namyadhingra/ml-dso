#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms

# load model from hugging face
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

path = 'interventions_llm.pt' # path to trained interventions
if not os.path.exists(path):
    raise FileNotFoundError(f"Interventions file '{path}' not found. Run training_interventions_llm.py first.")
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

# generating with the model - coreference resolution example
prompt = (
    "Context: After a long day, the attendant and the janitor shared a snack while she relaxed.\n"
    "Question: Who does the pronoun 'she' refer to?\n"
    "A. The janitor\n"
    "B. The attendant\n"
    "Answer: "
)
conversation = [
    {"role": "system", "content": "Choose the right option for the question using the context below. Include an explanation."},
    {"role": "user", "content": prompt},
]
formatted = tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

print(8*"=" + " Base Output (strength=0.0, no intervention) " + 8*"=")
inputs = tokenizer(formatted, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(outputs[0]))

print(8*"=" + " Intervened Output (strength=1.0, full intervention) " + 8*"=")
intervened_model.set_strength(1.0) # set intervention strength to 1.0
inputs = tokenizer(formatted, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(outputs[0]))

print(8*"=" + " Sparsifying interventions (keeping top 10%) " + 8*"=")
print("Linear Map l_1 before sparsify", intervened_model.get_l1().item())
intervened_model.sparsify(remaining_interventions = 0.1) # zero out 90% of interventions
print("Linear Map l_1 after 10% sparsify", intervened_model.get_l1().item())