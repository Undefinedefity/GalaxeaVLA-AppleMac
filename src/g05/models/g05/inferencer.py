# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea
# Modified in GalaxeaVLA-AppleMac for Apple Silicon LIBERO evaluation.

"""PolicyInferencer — reusable batched inference for G05 policies."""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any

import numpy as np
import torch

from g05.data_processor.processor.mixture_processor import MixtureProcessor
from g05.utils.common.device import (
    coerce_supported_dtype,
    device_memory_bytes,
    format_memory,
    process_memory_bytes,
    resolve_runtime_device,
    synchronize_device,
)
from g05.utils.data.data_utils import collate_fn_pad_sequences, custom_collate_fn
from g05.utils.common.pytorch_utils import dict_apply

logger = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True)
class PreparedSample:
    """Preprocessed sample plus its sub_processor reference."""

    obs_dict: dict[str, Any]
    sample: dict[str, Any]
    sub_processor: Any


def resolve_processor(processor, data):
    """Return the matching sub-processor from MixtureProcessor, or single directly.

    Supports both raw_obs (key="embodiment_type") and obs_dict (key="embodiment") forms.
    """
    if isinstance(processor, MixtureProcessor):
        emb = data.get("embodiment_type") or data.get("embodiment")
        if emb is None and len(processor.processors) == 1:
            emb = next(iter(processor.processors))
        return processor[emb]
    return processor


class PolicyInferencer:
    """Unified inference wrapper: obs_dicts in → action dicts out."""

    def __init__(self, policy, processor, device: str = "cuda", precision: str = "auto"):
        self.policy = policy
        self.processor = processor
        self.runtime = resolve_runtime_device(device, precision)
        self.device = self.runtime.device
        self._logged_first_inference = False

    # ──────── Public API ────────

    def infer(self, obs_dicts: list[dict]) -> list[dict]:
        """Full pipeline: raw obs_dicts → postprocessed action dicts."""
        results, _ = self.infer_with_timing(obs_dicts)
        return results

    def infer_with_timing(self, obs_dicts: list[dict]) -> tuple[list[dict], dict[str, float]]:
        """Same as :meth:`infer` plus per-stage timing (ms).

        Returns ``(results, {"preprocess_ms", "infer_ms", "postprocess_ms"})``.
        """
        if not obs_dicts:
            return [], {"preprocess_ms": 0.0, "infer_ms": 0.0, "postprocess_ms": 0.0}

        synchronize_device(self.device)
        t0 = time.monotonic()
        prepared = [self._prepare(obs_dict) for obs_dict in obs_dicts]
        padding_input_id = prepared[0].sub_processor.pad_token_id
        batch = self._collate([p.sample for p in prepared], padding_input_id=padding_input_id)
        synchronize_device(self.device)
        t1 = time.monotonic()
        batch = self.forward_batch(batch)
        synchronize_device(self.device)
        t2 = time.monotonic()
        model_timing = batch.pop("_timing", {})
        cot_texts = batch.get("cot_text")
        results = []
        for i, p in enumerate(prepared):
            action = self._postprocess_single(batch, index=i, sub_processor=p.sub_processor)
            self._ensure_finite_action(action)
            if cot_texts is not None:
                action["_cot_text"] = cot_texts[i]
            results.append(action)
        synchronize_device(self.device)
        t3 = time.monotonic()
        timing = {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
        }
        if isinstance(model_timing, dict):
            timing.update(model_timing)
        if not self._logged_first_inference:
            logger.info(
                "First inference completed: total=%.1fms, device=%s, precision=%s, "
                "device_memory=(%s), process_memory=(%s)",
                (t3 - t0) * 1000.0,
                self.device,
                self.runtime.precision,
                format_memory(device_memory_bytes(self.device)),
                format_memory(process_memory_bytes()),
            )
            self._logged_first_inference = True
        return results, timing

    def infer_one(self, obs_dict: dict) -> dict:
        """Single obs convenience."""
        return self.infer([obs_dict])[0]

    def forward_batch(self, batch: dict) -> dict:
        """Core: to device → predict_action → to cpu."""
        batch = dict_apply(
            batch,
            lambda x: coerce_supported_dtype(x, self.device).to(self.device)
            if isinstance(x, torch.Tensor)
            else x,
        )
        with torch.no_grad(), self.runtime.autocast():
            batch = self.policy.predict_action(batch)
        batch = dict_apply(batch, lambda x: x.cpu() if isinstance(x, torch.Tensor) else x)
        self._ensure_finite_action(batch.get("action"))
        return batch

    @staticmethod
    def _ensure_finite_action(value: Any, path: str = "action") -> None:
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise ValueError(f"Policy returned NaN/Inf values at {path}")
            return
        if isinstance(value, np.ndarray):
            if np.issubdtype(value.dtype, np.floating) and not bool(np.isfinite(value).all()):
                raise ValueError(f"Policy returned NaN/Inf values at {path}")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                PolicyInferencer._ensure_finite_action(item, f"{path}.{key}")
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                PolicyInferencer._ensure_finite_action(item, f"{path}[{index}]")

    # ──────── Private helpers ────────

    def _prepare(self, obs_dict: dict) -> PreparedSample:
        """Preprocess one request and annotate its batching key."""
        sub_processor = resolve_processor(self.processor, obs_dict)
        sample = sub_processor.preprocess(obs_dict)

        sample.pop("action", None)
        sample.pop("action_is_pad", None)
        sample.pop("gt_action", None)

        return PreparedSample(
            obs_dict=obs_dict,
            sample=sample,
            sub_processor=sub_processor,
        )

    @staticmethod
    def _collate(samples: list[dict], padding_input_id: int) -> dict:
        """Collate inference samples, padding text fields when present."""
        batch = [dict(sample) for sample in samples]
        first = batch[0]
        has_text_tokens = {"input_ids", "labels", "attention_mask"} <= set(first.keys())
        if has_text_tokens:
            return collate_fn_pad_sequences(batch, padding_input_id=padding_input_id)

        collated = custom_collate_fn(batch)
        if "samples" in first:
            collated["samples"] = [sample["samples"] for sample in batch]
        sample_meta_keys = ("idx", "task", "embodiment", "dataset_locator", "frequency")
        collated["sample_meta"] = [
            {key: sample.get(key) for key in sample_meta_keys if key in sample} for sample in batch
        ]
        return collated

    @staticmethod
    def _postprocess_single(batch: dict, index: int, sub_processor) -> dict:
        """Slice one sample from a batched model output and postprocess it."""
        item_batch = {
            "action": batch["action"][index : index + 1],
            "proprio": batch["proprio"][index : index + 1],
        }
        if "action_dim_is_pad" in batch:
            item_batch["action_dim_is_pad"] = batch["action_dim_is_pad"][index : index + 1]
        if "proprio_dim_is_pad" in batch:
            item_batch["proprio_dim_is_pad"] = batch["proprio_dim_is_pad"][index : index + 1]
        if "action_op_mask" in batch:
            item_batch["action_op_mask"] = batch["action_op_mask"][index : index + 1]
        action = sub_processor.postprocess(item_batch)["action"]
        ar_absent_keys = batch.get("ar_absent_keys")
        absent = (
            ar_absent_keys[index]
            if ar_absent_keys is not None and index < len(ar_absent_keys)
            else set()
        )
        if absent:
            action["_absent_keys"] = absent
        return action
