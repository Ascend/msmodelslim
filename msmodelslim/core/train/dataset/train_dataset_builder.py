# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from collections.abc import Mapping as MappingABC
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from msmodelslim.core.train.dataset.answer_only_label_policy import AnswerOnlyLabelPolicy
from msmodelslim.core.train.dataset.assistant_label_policy import AssistantLabelPolicy
from msmodelslim.core.train.dataset.composite_text_extractor import (
    ChatMessageTextExtractor,
    CompositeTextExtractor,
    KeyTextExtractor,
    SingleColumnTextExtractor,
)
from msmodelslim.core.train.dataset.dataset_cache_key import DatasetCacheKey
from msmodelslim.core.train.dataset.label_policy import LabelPolicy
from msmodelslim.core.train.dataset.shard_merger import ShardMerger
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.core.train.dataset.text_extractor import TextExtractor
from msmodelslim.infra.dataset_loader.train_jsonl_dataset_loader import TrainJsonlDatasetLoader
from msmodelslim.infra.io.dataset_cache_reader import DatasetCacheReader
from msmodelslim.infra.io.dataset_cache_writer import DatasetCacheWriter
from msmodelslim.utils.exception import InvalidDatasetError, SchemaValidateError
from msmodelslim.utils.logging import get_logger

_DEFAULT_BATCH_SIZE = 512
_DEFAULT_SEED = 42


class TrainDatasetBuilder:
    """Build cached, rank-sharded train/eval datasets for supervised training."""

    def __init__(
        self,
        config: TrainDatasetConfig,
        *,
        tokenizer: Any,
        max_length: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = _DEFAULT_SEED,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        cache_root: Optional[str] = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.batch_size = max(1, int(batch_size))
        self.cache_root = cache_root
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise SchemaValidateError(
                f"Invalid dataset shard rank={self.rank}, world_size={self.world_size}",
                action="Please pass the rank and world_size from the active process group.",
            )
        self.text_extractor: TextExtractor = CompositeTextExtractor(
            (
                ChatMessageTextExtractor(tokenizer),
                KeyTextExtractor(),
                SingleColumnTextExtractor(),
            )
        )
        self.label_policy: LabelPolicy = self._build_label_policy(tokenizer, config.label_mode)
        self.loader = TrainJsonlDatasetLoader()
        self.reader = DatasetCacheReader()
        self.writer = DatasetCacheWriter()
        self.merger = ShardMerger(seed=self.seed)

    def build(self) -> Tuple[Any, Optional[Any]]:
        # 1. 算缓存路径
        cache_path = DatasetCacheKey.build(
            self.config,
            self.tokenizer,
            self.max_length,
            cache_root=self.cache_root,
        )
        self._barrier()

        # 2. 尝试读缓存（快路径），若命中，直接返回 train/eval，后面分词全跳过。
        cached = self.reader.load(cache_path)
        if cached is not None:
            return self._unpack(cached)

        # 3. 未命中：本 rank 读并分词自己的分片
        train_rows = self.loader.load(self.config.train_path, self.rank, self.world_size)
        train_shard = self._tokenize_rows(train_rows, split_name="train")

        eval_shard: Optional[List[Dict[str, Any]]] = None
        if self.config.eval_path:
            if self.config.ratio_eval_samples > 0:
                get_logger().warning(
                    "dataset.eval_path is set; dataset.ratio_eval_samples=%s is ignored.",
                    self.config.ratio_eval_samples,
                )
            eval_rows = self.loader.load(self.config.eval_path, self.rank, self.world_size)
            eval_shard = self._tokenize_rows(eval_rows, split_name="eval")

        # 4. 写本 rank 的 shard 文件
        self.writer.save_shard(cache_path, self.rank, train_shard, split_name="train")
        if eval_shard is not None:
            self.writer.save_shard(cache_path, self.rank, eval_shard, split_name="eval")
        # 等所有 rank 都把 shard 写完。
        self._barrier()
        # 5. 仅 rank0 合并
        if self.rank == 0:
            train_shards = self.writer.load_shards(cache_path, split_name="train")
            eval_shards = self.writer.load_shards(cache_path, split_name="eval") if self.config.eval_path else None
            merged = self.merger.merge(train_shards, eval_shards, self.config.ratio_eval_samples)
            self.writer.save(cache_path, merged)
        # 等 rank0 写完最终缓存。
        self._barrier()

        # 所有 rank 再读最终缓存并返回
        dataset = self.reader.load(cache_path)
        if dataset is None:
            raise InvalidDatasetError(
                f"Tokenized dataset cache was not written: {cache_path}",
                action="Please check dataset cache write permissions and disk space.",
            )
        train_dataset, eval_dataset = self._unpack(dataset)
        get_logger().info(
            "Training datasets ready: train_path=%s eval_path=%s train=%d eval=%d label_mode=%s "
            "model_max_length=%s rank=%d world_size=%d cache=%s",
            self.config.train_path,
            self.config.eval_path or "<ratio-split>",
            len(train_dataset),
            len(eval_dataset) if eval_dataset is not None else 0,
            self.config.label_mode,
            self.max_length,
            self.rank,
            self.world_size,
            cache_path,
        )
        return train_dataset, eval_dataset

    @staticmethod
    def _build_label_policy(tokenizer: Any, label_mode: str) -> LabelPolicy:
        if label_mode == "answer":
            return AnswerOnlyLabelPolicy(tokenizer)
        if label_mode == "assistant":
            return AssistantLabelPolicy(tokenizer)
        raise SchemaValidateError(
            f"Unsupported dataset.label_mode={label_mode!r}",
            action="Please use assistant or answer.",
        )

    def _tokenize_rows(self, rows: Sequence[Mapping[str, Any]], *, split_name: str) -> List[Dict[str, List[int]]]:
        if not rows:
            return []
        tokenized: List[Dict[str, List[int]]] = []
        for start in range(0, len(rows), self.batch_size):
            tokenized.extend(self._tokenize_batch(rows[start : start + self.batch_size]))
        if not tokenized:
            raise SchemaValidateError(
                f"No usable text sample after tokenize in the {split_name} split",
                action="Please provide rows with a text column or a chat 'messages' list and a valid label_mode.",
            )
        return tokenized

    def _tokenize_batch(self, rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, List[int]]]:
        selected_rows: List[Mapping[str, Any]] = []
        texts: List[str] = []
        for row in rows:
            text = self.text_extractor.extract(row)
            if text:
                selected_rows.append(row)
                texts.append(text)
        if not texts:
            return []

        encoded = self._encode(selected_rows, texts)
        raw_ids = self._as_batch(encoded.get("input_ids"))
        raw_masks = self._as_batch(encoded.get("attention_mask"))
        raw_offsets = self._as_batch(encoded.get("offset_mapping"))
        raw_assistant_masks = self._as_batch(encoded.get("assistant_masks"))
        features: List[Dict[str, List[int]]] = []
        for index, values in enumerate(raw_ids):
            if index >= len(selected_rows):
                break
            input_ids = [int(value) for value in values or []]
            if not input_ids:
                continue
            offsets = raw_offsets[index] if index < len(raw_offsets) else None
            assistant_mask = raw_assistant_masks[index] if index < len(raw_assistant_masks) else None
            labels = self.label_policy.build_labels(
                selected_rows[index],
                texts[index],
                input_ids,
                offsets,
                assistant_mask,
            )
            if labels is None or not any(label != -100 for label in labels):
                continue
            mask = raw_masks[index] if index < len(raw_masks) else []
            attention_mask = [int(value) for value in mask or []]
            if len(attention_mask) != len(input_ids):
                attention_mask = [1] * len(input_ids)
            features.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )
        return features

    def _encode(self, rows: Sequence[Mapping[str, Any]], texts: Sequence[str]) -> Mapping[str, Any]:
        if isinstance(self.label_policy, AssistantLabelPolicy):
            encoded = self._encode_assistant_chat(rows)
            if encoded is not None:
                return encoded
        kwargs = {
            "truncation": True,
            "max_length": self.max_length,
            "add_special_tokens": True,
            "return_offsets_mapping": True,
        }
        try:
            return self.tokenizer(list(texts), **kwargs)
        except (TypeError, ValueError):
            kwargs.pop("return_offsets_mapping", None)
            return self.tokenizer(list(texts), **kwargs)

    def _encode_assistant_chat(self, rows: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
        chat_template = getattr(self.tokenizer, "chat_template", None)
        if isinstance(chat_template, str) and "{% generation %}" not in chat_template:
            return None
        conversations = [row.get("messages") for row in rows]
        if not conversations or not all(isinstance(messages, list) and messages for messages in conversations):
            return None
        apply_template = getattr(self.tokenizer, "apply_chat_template", None)
        if not callable(apply_template):
            return None
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": False,
            "return_assistant_tokens_mask": True,
            "return_dict": True,
            "truncation": True,
            "max_length": self.max_length,
            "enable_thinking": False,
        }
        try:
            encoded = apply_template(conversations, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            try:
                encoded = apply_template(conversations, **kwargs)
            except Exception:
                return None
        except Exception:
            return None
        if not isinstance(encoded, MappingABC):
            return None
        input_ids = self._as_batch(encoded.get("input_ids"))
        assistant_masks = self._as_batch(encoded.get("assistant_masks"))
        if len(input_ids) != len(rows) or len(assistant_masks) != len(rows):
            return None
        if not any(any(int(value) for value in mask) for mask in assistant_masks):
            return None
        return encoded

    @staticmethod
    def _as_batch(value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        try:
            return list(value)
        except TypeError:
            return []

    @staticmethod
    def _unpack(dataset: Any) -> Tuple[Any, Optional[Any]]:
        if isinstance(dataset, MappingABC):
            return dataset.get("train"), dataset.get("eval")
        return dataset, None

    @staticmethod
    def _barrier() -> None:
        try:
            import torch.distributed as dist
        except ImportError:
            return
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
