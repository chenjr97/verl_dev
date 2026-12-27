# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import re
import uuid
from collections.abc import Mapping
from typing import Any, NamedTuple
from urllib.parse import quote

from omegaconf import DictConfig, OmegaConf, open_dict


class _TeacherAuxEntry(NamedTuple):
    logical_key: str | None
    teacher_cfg: DictConfig
    aux_cfg: dict[str, Any] | None
    has_object_store: bool


def _parse_vllm_aux_config(vllm_kwargs: Any, owner: str) -> tuple[dict[str, Any] | None, bool]:
    if not vllm_kwargs:
        return None, False
    underscore = vllm_kwargs.get("aux_output_config")
    hyphen = vllm_kwargs.get("aux-output-config")
    if underscore is not None and hyphen is not None:
        raise ValueError(f"Specify only one of {owner}.aux_output_config or aux-output-config")
    raw = underscore if underscore is not None else hyphen
    if raw is None:
        return None, False
    parsed = OmegaConf.to_container(raw, resolve=True) if isinstance(raw, DictConfig) else raw
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    if not isinstance(parsed, Mapping):
        raise TypeError(f"{owner}.aux_output_config must be a mapping or JSON object string, got {type(raw).__name__}")
    aux_cfg = dict(parsed)
    # Keep native inline vLLM AuxOutput configs (e.g. compact_layers only) untouched.
    has_object_store = any(
        aux_cfg.get(key) is not None for key in ("object_store", "object_store_extra_config", "object_key_prefix")
    )
    return aux_cfg, has_object_store


def normalize_aux_output_config(config: DictConfig) -> bool:
    """Normalize and validate vLLM object-store AuxOutput config once at job startup."""
    with open_dict(config.transfer_queue):
        config.transfer_queue.pop("aux_object_store", None)

    student_vllm = OmegaConf.select(config, "actor_rollout_ref.rollout.engine_kwargs.vllm")
    student_aux_cfg, student_has_store = _parse_vllm_aux_config(
        student_vllm, "actor_rollout_ref.rollout.engine_kwargs.vllm"
    )

    teacher_entries: list[_TeacherAuxEntry] = []
    distill_cfg = config.get("distillation")
    if distill_cfg is not None and distill_cfg.get("enabled", False):
        from verl.trainer.distillation.losses import get_distillation_loss_settings
        from verl.workers.config.distillation import iter_active_teacher_configs

        if get_distillation_loss_settings(distill_cfg.distillation_loss.loss_mode).use_topk:
            for logical_key, teacher_cfg in iter_active_teacher_configs(distill_cfg.teacher_models):
                teacher_aux_cfg, teacher_has_store = _parse_vllm_aux_config(
                    OmegaConf.select(teacher_cfg, "inference.engine_kwargs.vllm"),
                    f"distillation.teacher_models[{logical_key!r}].inference.engine_kwargs.vllm",
                )
                teacher_entries.append(_TeacherAuxEntry(logical_key, teacher_cfg, teacher_aux_cfg, teacher_has_store))

    if not student_has_store and not any(entry.has_object_store for entry in teacher_entries):
        return False

    import transfer_queue as tq

    if not hasattr(tq, "AuxRef"):
        raise RuntimeError("External AuxOutput object_store requires a TransferQueue version with AuxRef support.")

    explicit_stores: list[tuple[str, dict[str, Any]]] = []
    if student_has_store and student_aux_cfg is not None:
        explicit_stores.append(
            (
                student_aux_cfg.get("object_store") or "mooncake",
                dict(student_aux_cfg.get("object_store_extra_config") or {}),
            )
        )
    for entry in teacher_entries:
        if entry.has_object_store and entry.aux_cfg is not None:
            explicit_stores.append(
                (
                    entry.aux_cfg.get("object_store") or "mooncake",
                    dict(entry.aux_cfg.get("object_store_extra_config") or {}),
                )
            )

    store_name, store_extra = explicit_stores[0]
    if any(pair != (store_name, store_extra) for pair in explicit_stores[1:]):
        raise ValueError(
            "Student and teacher AuxOutput configs must share identical object_store and object_store_extra_config"
        )

    rollout = config.actor_rollout_ref.rollout
    if student_has_store and (
        rollout.name != "vllm"
        or not rollout.enable_rollout_routing_replay
        or not rollout.enable_prefix_caching
        or rollout.external_kv_cache_invalidation != "salt"
    ):
        raise ValueError(
            "AuxOutput object-store mode requires rollout.name='vllm', "
            "enable_rollout_routing_replay=True, enable_prefix_caching=True, "
            "and external_kv_cache_invalidation='salt'"
        )

    teacher_aux_enabled = bool(teacher_entries)
    if teacher_aux_enabled and not student_has_store and not all(entry.has_object_store for entry in teacher_entries):
        raise ValueError("AuxOutput OPD requires all active teachers to enable object-store aux_output_config")

    namespace = rollout.get("prefix_cache_namespace") or uuid.uuid4().hex
    with open_dict(rollout):
        rollout.prefix_cache_namespace = namespace

    def _finalize_aux_cfg(aux_cfg: dict[str, Any], default_prefix: str) -> str:
        prefix = aux_cfg.get("object_key_prefix") or default_prefix
        aux_cfg["object_key_prefix"] = prefix
        aux_cfg["object_store"] = store_name
        if store_extra:
            aux_cfg["object_store_extra_config"] = dict(store_extra)
        return prefix

    prefixes: list[str] = []
    if student_has_store:
        assert student_aux_cfg is not None and student_vllm is not None
        prefixes.append(_finalize_aux_cfg(student_aux_cfg, f"verl-{namespace}"))
        student_aux_cfg.setdefault("enable_return_routed_experts", True)
        with open_dict(student_vllm):
            student_vllm.pop("aux-output-config", None)
            student_vllm.aux_output_config = json.dumps(student_aux_cfg)

    if teacher_aux_enabled:
        topk = int(distill_cfg.distillation_loss.topk)
        for entry in teacher_entries:
            if not entry.logical_key:
                raise ValueError(
                    "Each entry in distillation.teacher_models must set a non-empty key "
                    "when multiple teachers are configured"
                )
            key_str = str(entry.logical_key)
            teacher_inference = entry.teacher_cfg.inference
            if teacher_inference.name != "vllm":
                raise ValueError(
                    f"AuxOutput OPD requires teacher {key_str!r} inference.name='vllm', got {teacher_inference.name!r}"
                )
            effective_cfg = dict(entry.aux_cfg) if entry.aux_cfg is not None else {}
            safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key_str)
            prefixes.append(_finalize_aux_cfg(effective_cfg, f"verl-opd-{safe_key}-{namespace}"))
            effective_cfg["return_topk_logprobs"] = topk
            with open_dict(teacher_inference):
                teacher_inference.enable_prefix_caching = True
                if not teacher_inference.get("engine_kwargs"):
                    teacher_inference.engine_kwargs = {}
                if not teacher_inference.engine_kwargs.get("vllm"):
                    teacher_inference.engine_kwargs.vllm = {}
                teacher_inference.engine_kwargs.vllm.pop("aux-output-config", None)
                teacher_inference.engine_kwargs.vllm.aux_output_config = json.dumps(effective_cfg)

    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"Duplicate AuxOutput object_key_prefix across student/teacher roles: {prefixes}")

    restore_key_prefix = f"{prefixes[0]}/{quote(f'{namespace}:ckpt:', safe='')}"
    with open_dict(config.transfer_queue):
        config.transfer_queue.aux_object_store = {
            "object_store": store_name,
            "extra_config": dict(store_extra),
            "object_key_prefixes": prefixes,
            "restore_key_prefix": restore_key_prefix,
            "namespace": namespace,
            "routed_experts": student_has_store,
            "teacher_topk": teacher_aux_enabled,
        }
    return True
