# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import logging
import os
import uuid
from collections.abc import Mapping
from contextlib import ExitStack
from pprint import pprint

import hydra
import ray
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.plugin.platform import get_platform
from verl.trainer.constants_ppo import (
    available_physical_cores,
    batch_invariant_requested,
    export_batch_invariant_env,
    get_ppo_ray_runtime_env,
)
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.trainer.utils.config import validate_config
from verl.utils.distributed.device import auto_set_device, is_cuda_available
from verl.utils.logger import configure_verl_logging

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


# Define a function to run the PPO-like training process
def run_ppo(config, task_runner_class) -> None:
    """Initialize Ray cluster and run distributed PPO training process.

    Args:
        config: Training configuration object containing all necessary parameters
                for distributed PPO training including Ray initialization settings,
                model paths, and training hyperparameters.
        task_runner_class: For recipe to change TaskRunner.
    """
    # Propagate determinism env vars from config before ray.init() so
    # get_ppo_ray_runtime_env() forwards them to all Ray actors.
    rollout_cfg = config.actor_rollout_ref.rollout
    rm_rollout_cfg = config.reward.reward_model.rollout
    if rollout_cfg.full_determinism or (config.reward.reward_model.enable and rm_rollout_cfg.full_determinism):
        os.environ["VERL_FULL_DETERMINISM"] = "1"
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        os.environ["PYTHONHASHSEED"] = str(rollout_cfg.seed)
    if batch_invariant_requested(config):
        export_batch_invariant_env()

    trainer_logger = config.trainer.get("logger", [])
    if "rl_insight" in ([trainer_logger] if isinstance(trainer_logger, str) else trainer_logger or []):
        os.environ["VERL_RL_INSIGHT_ENABLE"] = "1"

    # Check if Ray is not initialized
    if not ray.is_initialized():
        # Initialize Ray with a local cluster configuration
        # Set environment variables in the runtime environment to control tokenizer parallelism,
        # NCCL debug level, VLLM logging level, and allow runtime LoRA updating
        # `num_cpus` specifies the number of CPU cores Ray can use, obtained from the configuration
        default_runtime_env = get_ppo_ray_runtime_env(config)
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        if config.transfer_queue.enable:
            # Set this on the defaults, not on ray_init.runtime_env: the latter is a struct
            # DictConfig, so adding an `env_vars` key to it raises ConfigKeyError.
            default_runtime_env.setdefault("env_vars", {})["TRANSFER_QUEUE_ENABLE"] = "1"

        # Platform settings (e.g. TPU's worker_process_setup_hook) sit between verl's defaults and the
        # user's ray_kwargs.ray_init.runtime_env, so the user's config wins on conflicts.
        platform_runtime_env = get_platform().get_ray_init_kwargs().get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, platform_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    # Create a remote instance of the TaskRunner class, and
    # Execute the `run` method of the TaskRunner instance remotely and wait for it to complete
    if (
        is_cuda_available
        and config.global_profiler.tool == "nsys"
        and config.global_profiler.get("steps") is not None
        and len(config.global_profiler.get("steps", [])) > 0
    ):
        from verl.utils.misc.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        nsight_options = OmegaConf.to_container(
            config.global_profiler.global_tool_config.nsys.controller_nsight_options
        )
        runner = task_runner_class.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        runner = task_runner_class.remote()
    ray.get(runner.run.remote(config))

    # [Optional] get the path of the timeline trace file from the configuration, default to None
    # This file is used for performance analysis
    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


STREAMING_DATALOADER_SHUTDOWN_TIMEOUT_S = float(os.getenv("VERL_STREAMING_DATALOADER_SHUTDOWN_TIMEOUT_S", "30"))


def normalize_aux_output_config(config: DictConfig) -> dict[str, str] | None:
    """Normalize and validate vLLM object-store AuxOutput config once at job startup."""
    vllm_kwargs = OmegaConf.select(config, "actor_rollout_ref.rollout.engine_kwargs.vllm")
    if not vllm_kwargs:
        return None

    underscore = vllm_kwargs.get("aux_output_config")
    hyphen = vllm_kwargs.get("aux-output-config")
    if underscore is not None and hyphen is not None:
        raise ValueError(
            "Specify only one of actor_rollout_ref.rollout.engine_kwargs.vllm.aux_output_config or aux-output-config"
        )
    raw = underscore if underscore is not None else hyphen
    if raw is None:
        return None

    parsed = OmegaConf.to_container(raw, resolve=True) if isinstance(raw, DictConfig) else raw
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    if not isinstance(parsed, Mapping):
        raise TypeError(f"aux_output_config must be a mapping or JSON object string, got {type(raw).__name__}")

    aux_cfg = dict(parsed)
    # Keep native inline vLLM AuxOutput configs (e.g. compact_layers only) untouched.
    if not any(aux_cfg.get(k) is not None for k in ("object_store", "object_store_extra_config", "object_key_prefix")):
        return None

    rollout = config.actor_rollout_ref.rollout
    if (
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

    ns = rollout.get("prefix_cache_namespace") or uuid.uuid4().hex
    prefix = aux_cfg.get("object_key_prefix")
    if prefix is None:
        prefix = f"verl-{ns}"
        aux_cfg["object_key_prefix"] = prefix
    aux_cfg.setdefault("enable_return_routed_experts", True)

    with open_dict(rollout):
        rollout.prefix_cache_namespace = ns
    with open_dict(vllm_kwargs):
        vllm_kwargs.pop("aux-output-config", None)
        vllm_kwargs.aux_output_config = json.dumps(aux_cfg)
    with open_dict(config.transfer_queue):
        config.transfer_queue.aux_object_store = {
            "object_store": aux_cfg.get("object_store") or "mooncake",
            "extra_config": dict(aux_cfg.get("object_store_extra_config") or {}),
        }
    return {"namespace": ns, "root": prefix}


@ray.remote
class TaskRunnerV1:
    """V1 TaskRunner for PPO training."""

    def __init__(self):
        self.config = None
        self.trainer = None
        self.streaming_dataloader = None

        value = str(available_physical_cores())
        os.environ["OMP_NUM_THREADS"] = value
        torch.set_num_threads(int(value))

    def init_streaming_dataloader(self):
        """Spawn the actor that owns async train data, replay, and rollout dispatch.

        Spawned before ``trainer.init()`` so train dataset / dataloader construction runs in parallel
        with worker group and rollout engine initialization; rollout/teacher/reward clients are attached
        once ``trainer.init()`` finishes setting them up.
        """
        from verl.trainer.ppo.v1.streaming_dataloader import create_streaming_dataloader_actor_cls

        dataloader_cls = create_streaming_dataloader_actor_cls(self.config)
        self.streaming_dataloader = dataloader_cls.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),
                soft=False,
            )
        ).remote(
            config=self.config,
            tokenizer=self.trainer.tokenizer,
            processor=self.trainer.processor,
            filter_groups_metric=self.trainer.filter_groups_metric,
        )

    def _shutdown_streaming_dataloader(self):
        if self.streaming_dataloader is None:
            return
        try:
            ray.get(
                self.streaming_dataloader.shutdown.remote(),
                timeout=STREAMING_DATALOADER_SHUTDOWN_TIMEOUT_S,
            )
        except Exception:
            logger.warning("StreamingDataloader shutdown failed during cleanup", exc_info=True)
        finally:
            ray.kill(self.streaming_dataloader)

    def _cleanup_aux_objects(self, aux_info: dict[str, str]):
        trainer = self.trainer
        if trainer is None:
            return
        actor_wg = getattr(trainer, "actor_rollout_wg", None)
        if actor_wg is None:
            return

        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        from verl.trainer.ppo.v1.trainer_base import reclaim_aux_prefixes

        run_prefix = aux_salt_prefix(aux_info["root"], f"{aux_info['namespace']}:").removesuffix("/")
        managers = [
            cm
            for cm in (
                getattr(trainer, "standalone_checkpoint_manager", None),
                getattr(trainer, "checkpoint_manager", None),
            )
            if cm is not None
        ]
        try:
            for cm in managers:
                cm.wait_for_weight_update()
            llm_mgr = getattr(trainer, "llm_server_manager", None)
            if llm_mgr is not None:
                servers = ray.get(llm_mgr.get_all_servers.remote())
                if servers:
                    ray.get(llm_mgr.remove_servers.remote(servers))
            for cm in managers:
                cm.abort_replicas(reject_request=True)
            actor_wg.execute_func_rank_zero(reclaim_aux_prefixes, [run_prefix])
        except Exception:
            logger.warning(
                "Failed to drain or reclaim remaining aux objects under prefix %r during shutdown",
                run_prefix,
                exc_info=True,
            )

    def run(self, config: DictConfig):
        """Run the PPO training process."""
        configure_verl_logging()

        import transfer_queue as tq

        from verl.trainer.ppo.v1 import get_trainer_cls

        trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)

        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        aux_info = normalize_aux_output_config(config)
        self.config = config

        # initialize transfer queue
        tq.init(config.transfer_queue)
        succeeded = False

        def _finish_tracking():
            tracking = getattr(self.trainer, "logger", None)
            if tracking is not None:
                tracking.finish(exit_code=0 if succeeded else 1)

        with ExitStack() as stack:
            stack.callback(tq.close)
            if aux_info is not None:
                stack.callback(self._cleanup_aux_objects, aux_info)
            stack.callback(self._shutdown_streaming_dataloader)
            stack.callback(_finish_tracking)

            self.trainer = trainer_cls(config=config)
            if (close_dataloaders := getattr(self.trainer, "close_dataloaders", None)) is not None:
                stack.callback(close_dataloaders)
            self.trainer.init_tokenizer()
            self.init_streaming_dataloader()
            self.trainer.init(streaming_dataloader=self.streaming_dataloader)
            self.trainer.fit(streaming_dataloader=self.streaming_dataloader)
            succeeded = True


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    """Main entry point for PPO training with Hydra configuration management.

    Args:
        config: Hydra configuration dictionary containing training parameters.
    """
    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)

    # validate config
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    run_ppo(config, task_runner_class=TaskRunnerV1)


if __name__ == "__main__":
    main()
