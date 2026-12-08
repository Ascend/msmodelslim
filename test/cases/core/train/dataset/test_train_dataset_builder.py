#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest

from msmodelslim.core.train.dataset.train_dataset_builder import TrainDatasetBuilder
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.utils.exception import InvalidDatasetError, SchemaValidateError


def _builder(
    tmp_path,
    *,
    label_mode="assistant",
    ratio=0.0,
    rows=None,
    eval_rows=None,
    use_eval_path=False,
    tokenizer=None,
    rank=0,
    world_size=1,
    cache_root=None,
):
    train_path = tmp_path / "train.jsonl"
    import json

    train_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (rows or [])),
        encoding="utf-8",
    )
    eval_path = None
    if use_eval_path:
        eval_file = tmp_path / "eval.jsonl"
        eval_file.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (eval_rows or [])),
            encoding="utf-8",
        )
        eval_path = str(eval_file)
    config = TrainDatasetConfig(
        train_path=str(train_path),
        eval_path=eval_path,
        ratio_eval_samples=ratio,
        label_mode=label_mode,
    )
    return TrainDatasetBuilder(
        config,
        tokenizer=tokenizer,
        max_length=256,
        rank=rank,
        world_size=world_size,
        cache_root=str(cache_root or tmp_path / "cache"),
    )


def _supervised_text(row):
    return "".join(chr(token) for token, label in zip(row["input_ids"], row["labels"]) if label != -100)


def test_TrainDatasetBuilder_defaults_to_assistant_labels_when_messages_present(tmp_path, char_tokenizer):
    builder = _builder(
        tmp_path,
        rows=[{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}],
        tokenizer=char_tokenizer,
    )

    train_dataset, eval_dataset = builder.build()

    assert eval_dataset is None
    assert _supervised_text(train_dataset[0]) == "a"


def test_TrainDatasetBuilder_uses_template_assistant_mask_in_one_encode(tmp_path, assistant_mask_tokenizer):
    builder = _builder(
        tmp_path,
        rows=[{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}],
        tokenizer=assistant_mask_tokenizer,
    )

    train_dataset, _ = builder.build()

    assert _supervised_text(train_dataset[0]) == "a"
    assert assistant_mask_tokenizer.batch_template_calls == 1
    assert assistant_mask_tokenizer.encode_calls == 0


def test_TrainDatasetBuilder_falls_back_to_spans_when_template_mask_is_empty(
    tmp_path, zero_assistant_mask_tokenizer, make_row
):
    builder = _builder(
        tmp_path,
        rows=[make_row("question", "reasoning", "5")],
        tokenizer=zero_assistant_mask_tokenizer,
    )

    train_dataset, _ = builder.build()

    supervised = _supervised_text(train_dataset[0])
    assert "reasoning" in supervised
    assert "answer:5" in supervised
    assert "question" not in supervised
    assert zero_assistant_mask_tokenizer.encode_calls == 1
    assert zero_assistant_mask_tokenizer.batch_template_calls == 0


def test_TrainDatasetBuilder_answer_mode_ignores_chain_of_thought(tmp_path, char_tokenizer, make_row):
    builder = _builder(
        tmp_path,
        label_mode="answer",
        rows=[make_row("q1", "1+1=2", "2"), make_row("q2", "3+3=6", "6")],
        tokenizer=char_tokenizer,
    )

    train_dataset, eval_dataset = builder.build()

    assert eval_dataset is None
    assert [_supervised_text(row) for row in train_dataset] == ["2", "6"]


def test_TrainDatasetBuilder_answer_mode_uses_answer_line_fallback(tmp_path, char_tokenizer, make_row):
    builder = _builder(
        tmp_path,
        label_mode="answer",
        rows=[make_row("q", "step by step", "9", answer_text=False)],
        tokenizer=char_tokenizer,
    )

    train_dataset, _ = builder.build()

    assert _supervised_text(train_dataset[0]) == "9"


def test_TrainDatasetBuilder_answer_mode_keeps_plain_text_labels(tmp_path, char_tokenizer):
    builder = _builder(tmp_path, label_mode="answer", rows=[{"text": "plain text"}], tokenizer=char_tokenizer)

    train_dataset, _ = builder.build()

    assert train_dataset[0]["labels"] == train_dataset[0]["input_ids"]


def test_TrainDatasetBuilder_keeps_eval_file_separate_from_train(tmp_path, char_tokenizer, make_row):
    builder = _builder(
        tmp_path,
        label_mode="answer",
        rows=[make_row("q1", "1+1=2", "2"), make_row("q2", "3+3=6", "6")],
        eval_rows=[make_row("q3", "8-1=7", "7")],
        use_eval_path=True,
        ratio=0.5,
        tokenizer=char_tokenizer,
    )

    train_dataset, eval_dataset = builder.build()

    assert sorted(_supervised_text(row) for row in train_dataset) == ["2", "6"]
    assert [_supervised_text(row) for row in eval_dataset] == ["7"]


def test_TrainDatasetBuilder_splits_train_only_when_eval_path_absent(tmp_path, char_tokenizer, make_row):
    builder = _builder(
        tmp_path,
        label_mode="answer",
        ratio=0.5,
        rows=[make_row(f"q{index}", "cot", str(index)) for index in range(4)],
        tokenizer=char_tokenizer,
    )

    train_dataset, eval_dataset = builder.build()

    train_values = {_supervised_text(row) for row in train_dataset}
    eval_values = {_supervised_text(row) for row in eval_dataset}
    assert len(train_dataset) == 2
    assert len(eval_dataset) == 2
    assert not train_values & eval_values
    assert train_values | eval_values == {"0", "1", "2", "3"}


def test_TrainDatasetBuilder_reuses_tokenized_cache_when_cache_root_matches(tmp_path, char_tokenizer, make_row):
    builder = _builder(tmp_path, label_mode="answer", rows=[make_row("q", "cot", "5")], tokenizer=char_tokenizer)
    first_train, _ = builder.build()
    assert char_tokenizer.calls > 0

    char_tokenizer.calls = 0
    second_builder = TrainDatasetBuilder(
        builder.config,
        tokenizer=char_tokenizer,
        max_length=256,
        cache_root=str(tmp_path / "cache"),
    )
    second_train, _ = second_builder.build()

    assert char_tokenizer.calls == 0
    assert first_train[0] == second_train[0]


def test_TrainDatasetBuilder_reads_single_column_text_rows_when_jsonl_has_bare_strings(tmp_path, char_tokenizer):
    train_path = tmp_path / "train.jsonl"
    train_path.write_text('"alpha"\n"beta"\n', encoding="utf-8")
    config = TrainDatasetConfig(train_path=str(train_path))
    builder = TrainDatasetBuilder(config, tokenizer=char_tokenizer, max_length=64, cache_root=str(tmp_path / "cache"))

    train_dataset, _ = builder.build()

    assert sorted(_supervised_text(row) for row in train_dataset) == ["alpha", "beta"]


def test_TrainDatasetBuilder_retries_without_offsets_when_tokenizer_rejects_option(tmp_path, char_tokenizer, make_row):
    class _NoOffsetTokenizer:
        def __init__(self, inner):
            self.inner = inner
            self.options = []

        def __call__(self, text, **kwargs):
            self.options.append(dict(kwargs))
            if kwargs.get("return_offsets_mapping"):
                raise TypeError("offsets unsupported")
            return self.inner(text, **kwargs)

        def apply_chat_template(self, *args, **kwargs):
            return self.inner.apply_chat_template(*args, **kwargs)

    tokenizer = _NoOffsetTokenizer(char_tokenizer)
    builder = _builder(tmp_path, label_mode="answer", rows=[make_row("q", "cot", "4")], tokenizer=tokenizer)

    train_dataset, _ = builder.build()

    assert _supervised_text(train_dataset[0]) == "4"
    assert any("return_offsets_mapping" in options for options in tokenizer.options)
    assert any("return_offsets_mapping" not in options for options in tokenizer.options)


def test_TrainDatasetBuilder_raises_when_all_rows_are_dropped(tmp_path, char_tokenizer):
    builder = _builder(
        tmp_path,
        label_mode="answer",
        rows=[{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "no marker"}]}],
        tokenizer=char_tokenizer,
    )

    with pytest.raises(SchemaValidateError, match="No usable text sample"):
        builder.build()


def test_TrainDatasetBuilder_raises_when_rank_world_size_invalid(tmp_path, char_tokenizer):
    train_path = tmp_path / "train.jsonl"
    train_path.write_text('{"text":"x"}\n', encoding="utf-8")
    config = TrainDatasetConfig(train_path=str(train_path))

    with pytest.raises(SchemaValidateError, match="Invalid dataset shard"):
        TrainDatasetBuilder(config, tokenizer=char_tokenizer, max_length=8, rank=2, world_size=2)
    with pytest.raises(SchemaValidateError, match="Invalid dataset shard"):
        TrainDatasetBuilder(config, tokenizer=char_tokenizer, max_length=8, rank=0, world_size=0)


def test_TrainDatasetBuilder_returns_only_rank_zero_shard_when_world_size_two(tmp_path, char_tokenizer, make_row):
    builder = _builder(
        tmp_path,
        label_mode="answer",
        rows=[make_row(f"q{index}", "cot", str(index)) for index in range(4)],
        tokenizer=char_tokenizer,
        rank=0,
        world_size=2,
        cache_root=tmp_path / "cache-rank0",
    )

    train_dataset, _ = builder.build()

    assert len(train_dataset) == 2
    assert {_supervised_text(row) for row in train_dataset} == {"0", "1"}


def test_TrainDatasetBuilder_raises_when_dataset_file_has_no_rows(tmp_path, char_tokenizer):
    builder = _builder(tmp_path, rows=[], tokenizer=char_tokenizer)

    with pytest.raises(InvalidDatasetError, match="No samples loaded"):
        builder.build()
