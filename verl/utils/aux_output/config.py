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
from typing import Any
from urllib.parse import quote

from omegaconf import DictConfig, OmegaConf, open_dict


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
    has_obj = any(
        aux_cfg.get(k) is not None for k in ("object_store", "object_store_extra_config", "object_key_prefix")
    )
    return aux_cfg, has_obj


def normalize_aux_output_config(config: DictConfig) -> bool:
    """Normalize and validate vLLM object-store AuxOutput config once at job startup."""
    with open_dict(config.transfer_queue):
        config.transfer_queue.pop("aux_object_store", None)

    student_vllm = OmegaConf.select(config, "actor_rollout_ref.rollout.engine_kwargs.vllm")
    student_aux_cfg, student_has_obj = _parse_vllm_aux_config(
        student_vllm, "actor_rollout_ref.rollout.engine_kwargs.vllm"
    )

    teacher_entries: list[tuple[str | None, DictConfig, dict[str, Any] | None, bool]] = []
    distill = config.get("distillation")
    if distill is not None and distill.get("enabled", False):
        from verl.trainer.distillation.losses import get_distillation_loss_settings
        from verl.workers.config.distillation import iter_active_teacher_configs

        if get_distillation_loss_settings(distill.distillation_loss.loss_mode).use_topk:
            for logical_key, t_cfg in iter_active_teacher_configs(distill.teacher_models):
                t_aux_cfg, t_has_obj = _parse_vllm_aux_config(
                    OmegaConf.select(t_cfg, "inference.engine_kwargs.vllm"),
                    f"distillation.teacher_models[{logical_key!r}].inference.engine_kwargs.vllm",
                )
                teacher_entries.append((logical_key, t_cfg, t_aux_cfg, t_has_obj))

    if not student_has_obj and not any(t_has_obj for _, _, _, t_has_obj in teacher_entries):
        return False

    explicit_stores = [
        (cfg.get("object_store") or "mooncake", dict(cfg.get("object_store_extra_config") or {}))
        for cfg, has_obj in [(student_aux_cfg, student_has_obj), *((c, h) for _, _, c, h in teacher_entries)]
        if has_obj and cfg is not None
    ]
    store_name, store_extra = explicit_stores[0]
    if any(pair != (store_name, store_extra) for pair in explicit_stores[1:]):
        raise ValueError(
            "Student and teacher AuxOutput configs must share identical object_store and object_store_extra_config"
        )

    rollout = config.actor_rollout_ref.rollout
    if student_has_obj and (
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
    if teacher_aux_enabled and not student_has_obj and not all(h for _, _, _, h in teacher_entries):
        raise ValueError("AuxOutput OPD requires all active teachers to enable object-store aux_output_config")

    ns = rollout.get("prefix_cache_namespace") or uuid.uuid4().hex
    with open_dict(rollout):
        rollout.prefix_cache_namespace = ns

    def _finalize_aux_cfg(cfg: dict[str, Any], default_prefix: str) -> str:
        prefix = cfg.get("object_key_prefix") or default_prefix
        cfg["object_key_prefix"] = prefix
        cfg["object_store"] = store_name
        if store_extra:
            cfg["object_store_extra_config"] = dict(store_extra)
        return prefix

    prefixes: list[str] = []
    if student_has_obj:
        assert student_aux_cfg is not None and student_vllm is not None
        prefixes.append(_finalize_aux_cfg(student_aux_cfg, f"verl-{ns}"))
        student_aux_cfg.setdefault("enable_return_routed_experts", True)
        with open_dict(student_vllm):
            student_vllm.pop("aux-output-config", None)
            student_vllm.aux_output_config = json.dumps(student_aux_cfg)

    if teacher_aux_enabled:
        topk = int(distill.distillation_loss.topk)
        for logical_key, t_cfg, t_aux_cfg, _ in teacher_entries:
            if not logical_key:
                raise ValueError(
                    "Each entry in distillation.teacher_models must set a non-empty key "
                    "when multiple teachers are configured"
                )
            key_str = str(logical_key)
            if t_cfg.inference.name != "vllm":
                raise ValueError(
                    f"AuxOutput OPD requires teacher {key_str!r} inference.name='vllm', got {t_cfg.inference.name!r}"
                )
            eff_t_cfg = dict(t_aux_cfg) if t_aux_cfg is not None else {}
            safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key_str)
            prefixes.append(_finalize_aux_cfg(eff_t_cfg, f"verl-opd-{safe_key}-{ns}"))
            eff_t_cfg["return_topk_logprobs"] = topk
            with open_dict(t_cfg.inference):
                t_cfg.inference.enable_prefix_caching = True
                if not t_cfg.inference.get("engine_kwargs"):
                    t_cfg.inference.engine_kwargs = {}
                if not t_cfg.inference.engine_kwargs.get("vllm"):
                    t_cfg.inference.engine_kwargs.vllm = {}
                t_cfg.inference.engine_kwargs.vllm.pop("aux-output-config", None)
                t_cfg.inference.engine_kwargs.vllm.aux_output_config = json.dumps(eff_t_cfg)

    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"Duplicate AuxOutput object_key_prefix across student/teacher roles: {prefixes}")

    restore_key_prefix = f"{prefixes[0]}/{quote(f'{ns}:ckpt:', safe='')}"
    with open_dict(config.transfer_queue):
        config.transfer_queue.aux_object_store = {
            "object_store": store_name,
            "extra_config": dict(store_extra),
            "object_key_prefixes": prefixes,
            "restore_key_prefix": restore_key_prefix,
            "namespace": ns,
            "routed_experts": student_has_obj,
            "teacher_topk": teacher_aux_enabled,
        }
    return True
