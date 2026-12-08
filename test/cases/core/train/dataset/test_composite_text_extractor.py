#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

from msmodelslim.core.train.dataset.composite_text_extractor import (
    ChatMessageTextExtractor,
    CompositeTextExtractor,
    KeyTextExtractor,
    SingleColumnTextExtractor,
)


class _TemplateTokenizer:
    def __init__(self, rendered="rendered", exc=None, fail_enable_thinking=False):
        self.rendered = rendered
        self.exc = exc
        self.fail_enable_thinking = fail_enable_thinking
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        if self.fail_enable_thinking and "enable_thinking" in kwargs:
            raise TypeError("unexpected enable_thinking")
        if self.exc is not None:
            raise self.exc
        return self.rendered


def test_KeyTextExtractor_uses_first_non_empty_default_key_when_present():
    extractor = KeyTextExtractor()

    assert extractor.extract({"prompt": "p", "text": "t"}) == "t"
    assert extractor.extract({"prompt": "p"}) == "p"


def test_KeyTextExtractor_skips_blank_and_non_string_values_when_scanning():
    extractor = KeyTextExtractor(keys=("text", "prompt"))

    assert extractor.extract({"text": "   ", "prompt": "p"}) == "p"
    assert extractor.extract({"text": 3, "prompt": ""}) is None


def test_SingleColumnTextExtractor_returns_only_string_when_single_column():
    extractor = SingleColumnTextExtractor()

    assert extractor.extract({"column": "value"}) == "value"
    assert extractor.extract({"column": "  "}) is None
    assert extractor.extract({"a": "x", "b": "y"}) is None
    assert extractor.extract({"column": 1}) is None


def test_ChatMessageTextExtractor_returns_none_when_messages_invalid():
    extractor = ChatMessageTextExtractor(_TemplateTokenizer())

    assert extractor.extract({}) is None
    assert extractor.extract({"messages": []}) is None
    assert extractor.extract({"messages": "not-a-list"}) is None


def test_ChatMessageTextExtractor_renders_template_and_disables_thinking_when_available():
    tokenizer = _TemplateTokenizer("rendered chat")
    messages = [{"role": "user", "content": "hi"}]

    text = ChatMessageTextExtractor(tokenizer).extract({"messages": messages})

    assert text == "rendered chat"
    assert tokenizer.calls[0]["tokenize"] is False
    assert tokenizer.calls[0]["add_generation_prompt"] is False
    assert tokenizer.calls[0]["enable_thinking"] is False


def test_ChatMessageTextExtractor_retries_without_thinking_flag_when_template_type_error():
    tokenizer = _TemplateTokenizer("rendered", fail_enable_thinking=True)

    text = ChatMessageTextExtractor(tokenizer).extract({"messages": [{"role": "user", "content": "hi"}]})

    assert text == "rendered"
    assert "enable_thinking" not in tokenizer.calls[1]


def test_ChatMessageTextExtractor_falls_back_to_content_join_when_template_fails():
    tokenizer = _TemplateTokenizer(exc=RuntimeError("no template"))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
    ]

    text = ChatMessageTextExtractor(tokenizer).extract({"messages": messages})

    assert text == "sys\nq"


def test_ChatMessageTextExtractor_falls_back_to_content_join_when_template_blank():
    tokenizer = _TemplateTokenizer("   ")
    messages = [{"role": "user", "content": "q"}]

    assert ChatMessageTextExtractor(tokenizer).extract({"messages": messages}) == "q"


def test_ChatMessageTextExtractor_falls_back_to_content_join_when_tokenizer_has_no_template():
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]

    text = ChatMessageTextExtractor(SimpleNamespace()).extract({"messages": messages})

    assert text == "q\na"


def test_ChatMessageTextExtractor_returns_none_when_template_and_contents_empty():
    tokenizer = _TemplateTokenizer("")
    messages = [{"role": "user", "content": ""}, {"role": "user"}]

    assert ChatMessageTextExtractor(tokenizer).extract({"messages": messages}) is None


def test_CompositeTextExtractor_returns_first_non_empty_result_when_ordered():
    first = KeyTextExtractor(keys=("missing",))
    second = SingleColumnTextExtractor()
    extractor = CompositeTextExtractor((first, second))

    assert extractor.extract({"only": "value"}) == "value"


def test_CompositeTextExtractor_returns_none_when_all_extractors_miss():
    extractor = CompositeTextExtractor((KeyTextExtractor(keys=("x",)), SingleColumnTextExtractor()))

    assert extractor.extract({"a": 1}) is None
