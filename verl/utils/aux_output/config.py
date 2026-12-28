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
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import quote

from omegaconf import DictConfig, OmegaConf, open_dict

from verl.base_config import BaseConfig
from verl.utils.misc.config import omega_conf_to_dataclass

from .lifecycle import AuxTrainerState


@dataclass
class AuxOutputConfig(BaseConfig):
    """Auxiliary outputs shared by vLLM writers and TransferQueue readers."""

    routed_experts: bool = False
    teacher_topk: bool = False
    object_store: str = "mooncake"
    extra_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: DictConfig) -> "AuxOutputConfig":
        settings = OmegaConf.select(config, "transfer_queue.aux_output")
        if settings is None:
            return cls()
        # Resolve references to other sections before detaching this subtree for validation.
        aux_output = omega_conf_to_dataclass(OmegaConf.to_container(settings, resolve=True), dataclass_type=cls)
        if aux_output.teacher_topk and not OmegaConf.select(config, "distillation.enabled", default=False):
            return replace(aux_output, teacher_topk=False)
        return aux_output

    def validate(self, config: DictConfig) -> None:
        if self.routed_experts:
            rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
            _validate_inference(rollout, "rollout")
            if not rollout.enable_rollout_routing_replay or rollout.external_kv_cache_invalidation != "salt":
                raise ValueError(
                    "transfer_queue.aux_output.routed_experts=True requires "
                    "enable_rollout_routing_replay=True and external_kv_cache_invalidation='salt'"
                )
        if self.teacher_topk:
            distillation = omega_conf_to_dataclass(config.distillation)
            if not distillation.distillation_loss.loss_settings.use_topk:
                raise ValueError("transfer_queue.aux_output.teacher_topk=True requires a top-k distillation loss_mode.")
            for key, teacher in distillation.teacher_models.items():
                _validate_inference(teacher.inference, f"teacher {key!r} inference")


def _validate_inference(inference, role: str) -> None:
    if inference.name != "vllm" or not inference.enable_prefix_caching:
        raise ValueError(f"transfer_queue.aux_output requires {role}.name='vllm' and enable_prefix_caching=True.")
    vllm_kwargs = (inference.engine_kwargs or {}).get("vllm") or {}
    if any(vllm_kwargs.get(key) is not None for key in ("aux_output_config", "aux-output-config")):
        raise ValueError(f"{role}.engine_kwargs.vllm.aux_output_config conflicts with transfer_queue.aux_output")


def configure_aux_object_store(config: DictConfig) -> tuple[DictConfig, AuxTrainerState | None]:
    """Configure vLLM writers and return the native TQ config and trainer state for this run."""
    aux_output = AuxOutputConfig.from_config(config)
    tq_config = config.transfer_queue.copy()
    with open_dict(tq_config):
        tq_config.pop("aux_output", None)
        tq_config.aux_object_store = None
    if not aux_output.routed_experts and not aux_output.teacher_topk:
        return tq_config, None

    import transfer_queue as tq

    if not hasattr(tq, "AuxRef"):
        raise RuntimeError("AuxOutput object store requires a TransferQueue version with AuxRef support.")

    rollout = config.actor_rollout_ref.rollout
    namespace = rollout.get("prefix_cache_namespace") or uuid.uuid4().hex

    base_vllm_config: dict[str, Any] = {"object_store": aux_output.object_store}
    if aux_output.extra_config:
        base_vllm_config["object_store_extra_config"] = aux_output.extra_config

    targets: dict[str, tuple[DictConfig, dict[str, Any]]] = {}
    if aux_output.routed_experts:
        targets[f"verl-{namespace}"] = (rollout, {})
    if aux_output.teacher_topk:
        from verl.workers.config.distillation import get_active_teacher_configs

        distillation = config.distillation
        topk = int(distillation.distillation_loss.topk)
        for logical_key, teacher_config in get_active_teacher_configs(distillation.teacher_models):
            safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(logical_key))
            prefix = f"verl-opd-{safe_key}-{namespace}"
            if prefix in targets:
                raise ValueError(f"Duplicate AuxOutput object_key_prefix: {prefix}")
            targets[prefix] = (teacher_config.inference, {"return_topk_logprobs": topk})

    OmegaConf.update(rollout, "prefix_cache_namespace", namespace, force_add=True)
    for prefix, (inference_config, role_fields) in targets.items():
        payload = json.dumps({**base_vllm_config, "object_key_prefix": prefix, **role_fields})
        OmegaConf.update(inference_config, "engine_kwargs.vllm.aux_output_config", payload, force_add=True)

    object_key_prefixes = tuple(targets)
    restore_prefix = f"{object_key_prefixes[0]}/{quote(f'{namespace}:ckpt:', safe='')}"
    tq_config.aux_object_store = {
        "object_store": aux_output.object_store,
        "extra_config": aux_output.extra_config,
        "restore_key_prefix": restore_prefix,
    }
    return tq_config, AuxTrainerState(
        roots=object_key_prefixes,
        namespace=namespace,
        restore_prefix=restore_prefix,
        routed_experts=aux_output.routed_experts,
        teacher_topk=aux_output.teacher_topk,
    )
