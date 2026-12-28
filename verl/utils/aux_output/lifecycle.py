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
from typing import TYPE_CHECKING

import ray

if TYPE_CHECKING:
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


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
        routed_experts: bool,
        teacher_topk: bool,
    ) -> None:
        self.roots = roots
        self.namespace = namespace
        self.restore_prefix = restore_prefix
        self.routed_experts = routed_experts
        self.teacher_topk = teacher_topk
        self.dispatch_floor: dict[int, int | None] = {}
        self.last_cleaned_version: int = -1
        # Rows restored from this step's checkpoint reference objects under restore_prefix.
        self.resume_step: int | None = None

    def record_dispatch_floor(self, step: int, engine_version: int | None) -> None:
        """Record the engine version before the streaming dataloader may stamp prompts with ``step``.

        Every train RPC passing ``step`` to the dataloader must call this first, so the floor never exceeds
        the version of any object a ``step`` row references. Only the first record of a step counts.
        """
        self.dispatch_floor.setdefault(step, engine_version)

    def on_load_checkpoint(self, global_steps: int) -> None:
        self.last_cleaned_version = global_steps - 1
        self.resume_step = global_steps

    def _flush_sync_writers(self, trainer: PPOTrainer) -> None:
        if trainer.trainer_mode != "sync":
            return
        handles = []
        if (
            self.routed_experts
            and not trainer.config.actor_rollout_ref.rollout.free_cache_engine
            and trainer.llm_server_manager is not None
        ):
            from verl.workers.rollout.llm_server import LLMServerManager

            targets = ray.get(
                trainer.llm_server_manager.get_pool_weight_transfer_targets.remote(LLMServerManager.HYBRID_POOL)
            )
            handles.extend(targets.server_handles)
        if self.teacher_topk and trainer.teacher_model_manager is not None:
            for server_group in trainer.teacher_model_manager.server_handles.values():
                handles.extend(server_group)
        if handles:
            ray.get([handle.flush_aux_output.remote() for handle in handles])

    def maybe_reclaim(self, trainer: PPOTrainer, partition_id: str = "train") -> None:
        engine_version = trainer._aux_engine_version()
        if engine_version is None:
            return
        import transfer_queue as tq

        from verl.trainer.ppo.v1 import tq_schema

        # Steps of alive trajectories and in-flight prompts, i.e. every row that may still reference aux objects.
        live_steps = [
            tag.get("global_steps")
            for tag in (tq.kv_list(partition_id) or {}).get(partition_id, {}).values()
            if not tq_schema.is_session_tag(tag)
            and not (tq_schema.is_prompt_tag(tag) and tag.get("status") not in tq_schema.PROMPT_INFLIGHT_STATUSES)
        ]
        floors = [self.dispatch_floor.get(step) for step in live_steps]
        if None in floors:
            return
        watermark = min([engine_version, *floors])
        reclaim_restore = self.resume_step is not None and all(step > self.resume_step for step in live_steps)
        next_clean_version = self.last_cleaned_version + 1
        if not reclaim_restore and watermark <= next_clean_version:
            return

        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        prefixes = [self.restore_prefix] if reclaim_restore else []
        if watermark > next_clean_version:
            prefixes.extend(
                aux_salt_prefix(root, f"{self.namespace}:{version}")
                for root in self.roots
                for version in range(next_clean_version, watermark)
            )
        self._flush_sync_writers(trainer)
        trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, prefixes)
        if reclaim_restore:
            self.resume_step = None
        if watermark > next_clean_version:
            self.last_cleaned_version = watermark - 1

    def cleanup(self, trainer: PPOTrainer) -> None:
        """Drain rollout and active Aux teacher servers, then reclaim job-scoped auxiliary objects."""
        if trainer.actor_rollout_wg is None:
            return
        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        run_prefixes = [aux_salt_prefix(root, f"{self.namespace}:").removesuffix("/") for root in self.roots]
        checkpoint_managers = [
            manager
            for manager in (getattr(trainer, "standalone_checkpoint_manager", None), trainer.checkpoint_manager)
            if manager is not None
        ]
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
