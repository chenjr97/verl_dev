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

from typing import Any

from omegaconf import DictConfig

# (object_key, start_token, end_token)
AuxSpan = tuple[str, int, int]


def clip_aux_spans(spans: list[AuxSpan] | None, end: int, start: int = 0) -> list[AuxSpan] | None:
    if spans is None:
        return None
    clipped: list[AuxSpan] = []
    for object_key, span_start, span_end in spans:
        if span_start >= end:
            break
        if span_end <= start:
            continue
        clipped.append((object_key, max(span_start, start), min(span_end, end)))
    return clipped


def stitch_aux_spans(previous: list[AuxSpan] | None, incoming: list[AuxSpan] | None) -> list[AuxSpan] | None:
    if not incoming:
        return previous
    if not previous:
        return list(incoming)

    covered_end = previous[-1][2]
    stitched = list(previous)
    for object_key, span_start, span_end in incoming:
        if span_end > covered_end:
            stitched.append((object_key, max(span_start, covered_end), span_end))
    return stitched


def pack_agent_aux_refs(output: dict[str, Any], extra_fields: dict[str, Any]) -> None:
    """Pack rollout and teacher auxiliary object spans into TransferQueue AuxRef slots."""
    aux_objects = output.pop("aux_objects", None)
    teacher_aux_objects = extra_fields.pop("teacher_aux_objects", None)
    if not aux_objects and teacher_aux_objects is None:
        return

    import transfer_queue as tq

    prompt_len = output["prompts"].size(0)
    total_length = prompt_len + output["responses"].size(0)
    if aux_objects:
        output["__aux__"] = tq.AuxRef.from_spans(clip_aux_spans(aux_objects, total_length), seq_len=total_length)
    if teacher_aux_objects is not None:
        teacher_spans = clip_aux_spans(teacher_aux_objects, end=total_length - 1, start=max(prompt_len - 1, 0))
        output["__aux_teacher__"] = tq.AuxRef.from_spans(teacher_spans, seq_len=total_length)


def validate_tq_aux_fields(
    config: DictConfig,
    fields: list[dict[str, Any]],
    *,
    uid: str,
    session_id: int,
    validate: bool,
) -> None:
    aux_store_cfg = config.transfer_queue.get("aux_object_store")
    if aux_store_cfg is None:
        return
    if aux_store_cfg["routed_experts"]:
        assert all("__aux__" in field for field in fields), (
            f"Missing auxiliary routing '__aux__' in session {uid}_{session_id}"
        )
    if aux_store_cfg["teacher_topk"] and not validate:
        assert all("__aux_teacher__" in field for field in fields), (
            f"Missing auxiliary teacher output '__aux_teacher__' in session {uid}_{session_id}"
        )
