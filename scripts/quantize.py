#!/usr/bin/env python3
"""W8A8 INT8 checkpoint of Qwen/Qwen3-8B by the procedure that Red Hat published: the creation code on the model
card of RedHatAI/Qwen2.5-7B-Instruct-quantized.w8a8 (llm-compressor oneshot: SmoothQuantModifier with smoothing
strength 0.8 and its three mappings, then GPTQModifier W8A8 on every Linear except lm_head with dampening 0.01,
calibrated on 512 samples of neuralmagic/LLM_compression_calibration rendered with the chat template, max_seq_len
8192), with the model and the decoder-layer class (Qwen3DecoderLayer) changed and nothing else. llm-compressor 0.15
takes the sequential targets as an argument of oneshot() instead of a GPTQModifier field; the value is that of the
card. The checkpoint is saved in the compressed-tensors format, which vLLM serves as W8A8 INT8.
usage: quantize.py MODEL_DIR OUT_DIR"""
import sys

from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

model_stub, save_path = sys.argv[1], sys.argv[2]
num_samples = 512
max_seq_len = 8192
tokenizer = AutoTokenizer.from_pretrained(model_stub)
model = AutoModelForCausalLM.from_pretrained(model_stub, device_map="auto", torch_dtype="auto")


def preprocess_fn(example):
    return {"text": tokenizer.apply_chat_template(example["messages"], add_generation_prompt=False, tokenize=False)}


ds = load_dataset("neuralmagic/LLM_compression_calibration", split="train")
ds = ds.map(preprocess_fn)
recipe = [
    SmoothQuantModifier(
        smoothing_strength=0.8,
        mappings=[
            [["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"], "re:.*input_layernorm"],
            [["re:.*gate_proj", "re:.*up_proj"], "re:.*post_attention_layernorm"],
            [["re:.*down_proj"], "re:.*up_proj"],
        ],
    ),
    GPTQModifier(
        ignore=["lm_head"],
        dampening_frac=0.01,
        targets="Linear",
        scheme="W8A8",
    ),
]
oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=max_seq_len, num_calibration_samples=num_samples,
        sequential_targets=["Qwen3DecoderLayer"])
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"Model and tokenizer saved to: {save_path}")
