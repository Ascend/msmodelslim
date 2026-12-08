#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from msmodelslim.core.train.dataset.assistant_label_policy import AssistantLabelPolicy


def _ids(text):
    return [ord(char) for char in text]


def _offsets(text):
    return [(index, index + 1) for index in range(len(text))]


def _supervised(input_ids, labels):
    return "".join(chr(token) for token, label in zip(input_ids, labels) if label != -100)


def _messages(content="a"):
    return [{"role": "user", "content": "u"}, {"role": "assistant", "content": content}]


class _MaskTemplateTokenizer:
    def __init__(self, input_ids, mask):
        self.input_ids = input_ids
        self.mask = mask
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": list(self.input_ids), "assistant_masks": list(self.mask)}

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text]}


def test_AssistantLabelPolicy_keeps_all_labels_when_messages_absent(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    text = "plain"

    assert policy.build_labels({"text": text}, text, _ids(text), _offsets(text)) == _ids(text)


def test_AssistantLabelPolicy_uses_assistant_mask_directly_when_provided(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    input_ids = [1, 2, 3, 4]

    labels = policy.build_labels({"messages": _messages("b")}, "x", input_ids, assistant_mask=[0, 1, 1, 0])

    assert labels == [-100, 2, 3, -100]


def test_AssistantLabelPolicy_labels_assistant_content_from_offsets_when_spans_found(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    text = "<user>u</user><assistant>a</assistant>"
    input_ids = _ids(text)

    labels = policy.build_labels({"messages": _messages("a")}, text, input_ids, _offsets(text))

    assert _supervised(input_ids, labels) == "a"


def test_AssistantLabelPolicy_includes_trailing_im_end_token_when_present(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    text = "<user>u</user><assistant>a<|im_end|></assistant>"
    input_ids = _ids(text)

    labels = policy.build_labels({"messages": _messages("a")}, text, input_ids, _offsets(text))

    assert _supervised(input_ids, labels) == "a<|im_end|>"


def test_AssistantLabelPolicy_uses_chat_template_mask_when_offsets_absent(char_tokenizer):
    text = "<user>u</user><assistant>a</assistant>"
    input_ids = _ids(text)
    mask = [0] * len(input_ids)
    mask[-12] = 1
    tokenizer = _MaskTemplateTokenizer(input_ids, mask)
    policy = AssistantLabelPolicy(tokenizer)

    labels = policy.build_labels({"messages": _messages("a")}, text, input_ids)

    assert labels == [-100] * (len(input_ids) - 12) + [input_ids[-12]] + [-100] * 11
    assert tokenizer.calls[0]["return_assistant_tokens_mask"] is True


def test_AssistantLabelPolicy_falls_back_to_prefix_alignment_when_template_ids_mismatch(char_tokenizer):
    text = "<user>u</user><assistant>a</assistant>"
    input_ids = _ids(text)
    tokenizer = _MaskTemplateTokenizer([999], [1])
    policy = AssistantLabelPolicy(tokenizer)

    labels = policy.build_labels({"messages": _messages("a")}, text, input_ids)

    assert _supervised(input_ids, labels) == "a"


def test_AssistantLabelPolicy_returns_none_when_no_span_and_no_template_mask(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    messages = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "missing"}]

    assert policy.build_labels({"messages": messages}, "unrelated", [1, 2, 3]) is None


def test_AssistantLabelPolicy_returns_none_when_assistant_content_empty(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    messages = [{"role": "assistant", "content": ""}]

    assert policy.build_labels({"messages": messages}, "text", [1, 2, 3]) is None


def test_AssistantLabelPolicy_returns_none_when_mask_is_all_zero_and_no_span(char_tokenizer):
    policy = AssistantLabelPolicy(char_tokenizer)
    messages = [{"role": "user", "content": "u"}]

    assert policy.build_labels({"messages": messages}, "text", [1, 2, 3], assistant_mask=[0, 0, 0]) is None
