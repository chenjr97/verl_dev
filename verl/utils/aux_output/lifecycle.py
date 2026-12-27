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

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import ray
from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def aux_watermark(
    items: Mapping[str, Any],
    engine_version: int | None,
    dispatch_floor: Mapping[int, int | None],
) -> int | None:
    """Compute the lowest weight version still protected by live engines, in-flight prompts, or alive trajectories."""
    if engine_version is None:
        return None
    from verl.trainer.ppo.v1 import tq_schema

    watermark = engine_version
    for tag in items.values():
        if tq_schema.is_session_tag(tag):
            continue
        if tq_schema.is_prompt_tag(tag) and tag.get("status") not in tq_schema.PROMPT_INFLIGHT_STATUSES:
            continue
        floor = dispatch_floor.get(tag.get("global_steps"))
        if floor is None:
            return None
        watermark = min(watermark, floor)
    return watermark


def reclaim_aux_prefixes(prefixes: list[str]) -> None:
    """Remove retired auxiliary-output prefixes from the configured external object store on rank 0."""
    import transfer_queue as tq

    from verl.utils.misc import transferqueue_utils as bridge

    if not bridge.TQ_INITIALIZED:
        tq.init()
        bridge.TQ_INITIALIZED = True
    store = tq.get_client().get_aux_store()
    for prefix in prefixes:
        store.remove_prefix(prefix)


class AuxTrainerState:
    """Trainer-side watermark tracking, checkpoint prefix GC, and shutdown draining for AuxOutput."""

    def __init__(
        self,
        roots: tuple[str, ...],
        namespace: str,
        restore_prefix: str,
        *,
        teacher_topk: bool,
    ) -> None:
        self.roots = roots
        self.namespace = namespace
        self.restore_prefix = restore_prefix
        self.teacher_topk = teacher_topk
        self.dispatch_floor: dict[int, int | None] = {}
        self.last_cleaned_version: int = -1
        self.pending_restore_gc: bool = False

    @classmethod
    def from_config(cls, config: DictConfig) -> AuxTrainerState | None:
        aux_store_cfg = OmegaConf.select(config, "transfer_queue.aux_object_store")
        if aux_store_cfg is None:
            return None
        return cls(
            roots=tuple(aux_store_cfg.object_key_prefixes),
            namespace=str(aux_store_cfg.namespace),
            restore_prefix=str(aux_store_cfg.restore_key_prefix),
            teacher_topk=bool(aux_store_cfg.teacher_topk),
        )

    def record_dispatch_floor(self, step: int, engine_version: int | None) -> None:
        self.dispatch_floor.setdefault(step, engine_version)

    def on_load_checkpoint(self, global_steps: int) -> None:
        self.last_cleaned_version = global_steps - 1
        self.pending_restore_gc = True

    def maybe_reclaim(self, trainer: PPOTrainer) -> None:
        if trainer.trainer_mode == "sync" and not trainer.config.actor_rollout_ref.rollout.free_cache_engine:
            return
        engine_version = trainer._aux_engine_version()
        if engine_version is None:
            return
        import transfer_queue as tq

        items = (tq.kv_list("train") or {}).get("train", {})
        watermark = aux_watermark(items, engine_version, self.dispatch_floor)
        if watermark is None:
            return
        next_clean_version = self.last_cleaned_version + 1
        if not self.pending_restore_gc and watermark <= next_clean_version:
            return

        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        prefixes: list[str] = []
        if self.pending_restore_gc:
            prefixes.append(self.restore_prefix)
        if watermark > next_clean_version:
            prefixes.extend(
                aux_salt_prefix(root, f"{self.namespace}:{version}")
                for root in self.roots
                for version in range(next_clean_version, watermark)
            )
        trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, prefixes)
        self.pending_restore_gc = False
        if watermark > next_clean_version:
            self.last_cleaned_version = watermark - 1

    def cleanup(self, trainer: PPOTrainer) -> None:
        """Drain rollout and active Aux teacher servers, then reclaim job-scoped auxiliary objects."""
        if trainer.actor_rollout_wg is None:
            return
        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        run_prefixes = [aux_salt_prefix(root, f"{self.namespace}:").removesuffix("/") for root in self.roots]
        checkpoint_managers = trainer._aux_checkpoint_managers()
        try:
            for manager in checkpoint_managers:
                manager.wait_for_weight_update()
            if trainer.llm_server_manager is not None:
                if servers := ray.get(trainer.llm_server_manager.get_all_servers.remote()):
                    ray.get(trainer.llm_server_manager.remove_servers.remote(servers))
            for manager in checkpoint_managers:
                manager.abort_replicas(reject_request=True)
            if self.teacher_topk and trainer.teacher_model_manager is not None:
                trainer.teacher_model_manager.abort_replicas(reject_request=True, reset_prefix_cache=False)
            trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, run_prefixes)
        except Exception:
            logger.warning(
                "Failed to drain or reclaim remaining aux objects under prefixes %r during shutdown",
                run_prefixes,
                exc_info=True,
            )
