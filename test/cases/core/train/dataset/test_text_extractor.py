#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from msmodelslim.core.train.dataset.text_extractor import TextExtractor


def test_TextExtractor_protocol_exposes_extract_when_inspected():
    assert hasattr(TextExtractor, "extract")


def test_TextExtractor_structural_implementation_returns_text_when_called():
    class _Extractor:
        def extract(self, row):
            return row.get("text")

    extractor = _Extractor()

    assert extractor.extract({"text": "hello"}) == "hello"
    assert extractor.extract({}) is None
