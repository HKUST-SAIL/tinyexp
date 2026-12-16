"""MiniMind pretraining texts, SFT labels, DPO pairs and RLAIF prompts under Apache-2.0.

Upstream: https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/dataset/lm_dataset.py
Adapted for TinyExp by retaining pretraining, SFT, DPO and RLAIF and formatting the source.
"""

# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001, S311

import json
import os
import random

import torch
from datasets import Features, Value, load_dataset
from torch.utils.data import Dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_length: int):
        if max_length < 3:
            raise ValueError("Pretraining requires room for BOS, text and EOS")  # noqa: TRY003
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset("json", data_files=jsonl_path, split="train")
        if "text" not in self.samples.column_names:
            raise ValueError("Pretraining JSONL requires a text column")  # noqa: TRY003

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        text = self.samples[index]["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Expected non-empty text at index {index}")  # noqa: TRY003
        tokens = self.tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=self.max_length - 2
        ).input_ids
        ids = [self.tokenizer.bos_token_id, *tokens, self.tokenizer.eos_token_id]
        ids.extend([self.tokenizer.pad_token_id] * (self.max_length - len(ids)))
        inputs = torch.tensor(ids, dtype=torch.long)
        labels = inputs.masked_fill(inputs == self.tokenizer.pad_token_id, -100)
        return inputs, labels


def pre_processing_chat(conversations, add_system_ratio=0.2):
    # Tool-use conversations already have their own system prompt.
    if any(conv.get("tools") for conv in conversations):
        return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model.",
    ]
    if conversations[0].get("role") != "system" and random.random() < add_system_ratio:
        return [{"role": "system", "content": random.choice(SYSTEM_PROMPTS)}, *conversations]
    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    # Match the upstream 80% chance of removing an empty thinking block.
    if "<think>\n\n</think>\n\n" in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace("<think>\n\n</think>\n\n", "")
    return prompt_content


def _assistant_labels(input_ids: list[int], bos_id: list[int], eos_id: list[int]) -> list[int]:
    labels = [-100] * len(input_ids)
    i = 0
    while i < len(input_ids):
        if input_ids[i : i + len(bos_id)] == bos_id:
            start = i + len(bos_id)
            end = start
            while end < len(input_ids) and input_ids[end : end + len(eos_id)] != eos_id:
                end += 1
            i = min(end + len(eos_id), len(input_ids))
            labels[start:i] = input_ids[start:i]
        else:
            i += 1
    return labels


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features(
            {
                "conversations": [
                    {
                        "role": Value("string"),
                        "content": Value("string"),
                        "reasoning_content": Value("string"),
                        "tools": Value("string"),
                        "tool_calls": Value("string"),
                    }
                ]
            }
        )
        self.samples = load_dataset("json", data_files=jsonl_path, split="train", features=features)
        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, tools=tools)

    def generate_labels(self, input_ids):
        return _assistant_labels(input_ids, self.bos_id, self.eos_id)

    def __getitem__(self, index):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample["conversations"])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[: self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DPODataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids
        self.samples = load_dataset("json", data_files=jsonl_path, split="train")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.samples[index]
        # Apply the same template augmentation to both answers in the pair.
        remove_empty_think = random.random() > 0.2
        tokens, masks = [], []
        for key in ("chosen", "rejected"):
            prompt = self.tokenizer.apply_chat_template(pair[key], tokenize=False, add_generation_prompt=False)
            prompt = post_processing_chat(prompt, remove_empty_think=remove_empty_think)
            input_ids = self.tokenizer(prompt, truncation=True, max_length=self.max_length, padding="max_length")
            tokens.append(input_ids.input_ids)
            labels = _assistant_labels(input_ids.input_ids, self.bos_id, self.eos_id)
            masks.append([label != -100 for label in labels])
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(masks, dtype=torch.long)


class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, thinking_ratio: float):
        self.tokenizer = tokenizer
        self.thinking_ratio = thinking_ratio
        self.samples = load_dataset("json", data_files=jsonl_path, split="train")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        conversations = pre_processing_chat(self.samples[index]["conversations"])
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=random.random() < self.thinking_ratio,
            add_generation_prompt=True,
        )
