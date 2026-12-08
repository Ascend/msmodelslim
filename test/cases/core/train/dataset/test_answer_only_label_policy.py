#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from msmodelslim.core.train.dataset.answer_only_label_policy import AnswerOnlyLabelPolicy


def _ids(text):
    return [ord(char) for char in text]


def _offsets(text):
    return [(index, index + 1) for index in range(len(text))]


def _supervised(row):
    return "".join(chr(token) for token, label in zip(row[0], row[1]) if label != -100)


def _labels(policy, row, text, offset_mapping="default"):
    if offset_mapping == "default":
        offset_mapping = _offsets(text)
    return policy.build_labels(row, text, _ids(text), offset_mapping)


def test_AnswerOnlyLabelPolicy_labels_only_value_after_colon_when_offsets_present(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "question\nanswer:42"
    row = {"answer_text": "answer:42"}

    labels = _labels(policy, row, text)

    assert _supervised((_ids(text), labels)) == "42"


def test_AnswerOnlyLabelPolicy_uses_prefix_alignment_when_offsets_absent(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "question\nanswer:42"

    labels = _labels(policy, {"answer_text": "answer:42"}, text, offset_mapping=None)

    assert _supervised((_ids(text), labels)) == "42"


def test_AnswerOnlyLabelPolicy_resolves_answer_from_last_assistant_message_when_messages_present(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "cot\nanswer:7"
    row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": text},
        ]
    }

    labels = _labels(policy, row, text)

    assert _supervised((_ids(text), labels)) == "7"


def test_AnswerOnlyLabelPolicy_returns_none_when_model_answer_has_no_answer_marker(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "just reasoning"
    row = {"messages": [{"role": "assistant", "content": text}]}

    assert policy.build_labels(row, text, _ids(text), _offsets(text)) is None


def test_AnswerOnlyLabelPolicy_returns_none_when_answer_content_is_not_string(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "x"
    row = {"messages": [{"role": "assistant", "content": ["answer:1"]}]}

    assert policy.build_labels(row, text, _ids(text), _offsets(text)) is None


def test_AnswerOnlyLabelPolicy_keeps_all_labels_for_plain_text_when_no_messages(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "plain text"

    labels = _labels(policy, {"text": text}, text)

    assert labels == _ids(text)


def test_AnswerOnlyLabelPolicy_returns_none_when_answer_text_not_found_in_rendered_text(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "unrelated"

    assert policy.build_labels({"answer_text": "answer:1"}, text, _ids(text), _offsets(text)) is None


def test_AnswerOnlyLabelPolicy_returns_none_when_colon_has_no_value(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "answer:"

    assert policy.build_labels({"answer_text": "answer:"}, text, _ids(text), _offsets(text)) is None


def test_AnswerOnlyLabelPolicy_labels_whole_text_when_answer_text_has_no_colon(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "answer 42"

    labels = _labels(policy, {"answer_text": "answer 42"}, text)

    assert labels == _ids(text)


def test_AnswerOnlyLabelPolicy_includes_token_when_offset_crosses_value_boundary(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "answer:42"
    offsets = [(0, 7), (7, 9)]

    labels = policy.build_labels({"answer_text": "answer:42"}, text, _ids(text)[:2], offsets)

    assert labels == [-100, _ids(text)[1]]


def test_AnswerOnlyLabelPolicy_ignores_assistant_mask_when_offsets_provided(char_tokenizer):
    policy = AnswerOnlyLabelPolicy(char_tokenizer)
    text = "answer:9"

    labels = policy.build_labels({"answer_text": "answer:9"}, text, _ids(text), _offsets(text), [1] * len(text))

    assert _supervised((_ids(text), labels)) == "9"
