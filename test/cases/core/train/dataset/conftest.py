#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import json

import pytest


class CharTokenizer:
    """Deterministic character-level tokenizer used across dataset tests."""

    vocab_size = 256
    model_max_length = 1024
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = 3
    name_or_path = "fake-char-tokenizer"

    def __init__(self):
        self.calls = 0

    def __call__(self, text, **kwargs):
        self.calls += 1
        if isinstance(text, str):
            return self._encode_one(text, kwargs)
        return {
            "input_ids": [[ord(char) for char in item] for item in text],
            "attention_mask": [[1] * len(item) for item in text],
            **(
                {"offset_mapping": [[(index, index + 1) for index in range(len(item))] for item in text]}
                if kwargs.get("return_offsets_mapping")
                else {}
            ),
        }

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        rendered = "".join(f"<{message['role']}>{message['content']}</{message['role']}>" for message in messages)
        if tokenize:
            return self(rendered, return_offsets_mapping=True)
        return rendered

    @staticmethod
    def _encode_one(text, kwargs):
        encoded = {
            "input_ids": [ord(char) for char in text],
            "attention_mask": [1] * len(text),
        }
        if kwargs.get("return_offsets_mapping"):
            encoded["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return encoded


class AssistantMaskTokenizer(CharTokenizer):
    def __init__(self):
        super().__init__()
        self.batch_template_calls = 0
        self.encode_calls = 0

    def __call__(self, text, **kwargs):
        self.encode_calls += 1
        return super().__call__(text, **kwargs)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        if not tokenize:
            return super().apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        self.batch_template_calls += 1
        conversations = messages if messages and isinstance(messages[0], list) else [messages]
        rows = []
        for conversation in conversations:
            user = conversation[0]["content"]
            assistant = conversation[1]["content"]
            prefix = f"<user>{user}</user><assistant>"
            suffix = "</assistant>"
            rendered = prefix + assistant + suffix
            rows.append(
                {
                    "input_ids": [ord(char) for char in rendered],
                    "attention_mask": [1] * len(rendered),
                    "assistant_masks": [0] * len(prefix) + [1] * len(assistant) + [0] * len(suffix),
                }
            )
        return {key: [row[key] for row in rows] for key in rows[0]}


class ZeroAssistantMaskTokenizer(AssistantMaskTokenizer):
    chat_template = "<no generation markers>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        encoded = super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if tokenize:
            encoded["assistant_masks"] = [[0] * len(ids) for ids in encoded["input_ids"]]
        return encoded


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _make_row(question, cot, answer, *, answer_text=True):
    row = {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"{cot}\nanswer:{answer}"},
        ]
    }
    if answer_text:
        row["answer_text"] = f"answer:{answer}"
    return row


@pytest.fixture
def char_tokenizer():
    return CharTokenizer()


@pytest.fixture
def assistant_mask_tokenizer():
    return AssistantMaskTokenizer()


@pytest.fixture
def zero_assistant_mask_tokenizer():
    return ZeroAssistantMaskTokenizer()


@pytest.fixture
def write_jsonl():
    return _write_jsonl


@pytest.fixture
def make_row():
    return _make_row
