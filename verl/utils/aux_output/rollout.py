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

from .config import AuxOutputConfig

# (object_key, start_token, end_token)
AuxSpan = tuple[str, int, int]


def clip_aux_spans(spans: list[AuxSpan], end: int, start: int = 0) -> list[AuxSpan]:
    clipped: list[AuxSpan] = []
    for object_key, span_start, span_end in spans:
        if span_start >= end:
            break
        if span_end <= start:
            continue
        clipped.append((object_key, max(span_start, start), min(span_end, end)))
    return clipped


def stitch_aux_spans(previous: list[AuxSpan] | None, incoming: list[AuxSpan]) -> list[AuxSpan]:
    if not previous:
        return list(incoming)

    covered_end = previous[-1][2]
    stitched = list(previous)
    for object_key, span_start, span_end in incoming:
        if span_end > covered_end:
            stitched.append((object_key, max(span_start, covered_end), span_end))
    return stitched


def pack_agent_aux_refs(
    field: dict[str, Any],
    aux_output: AuxOutputConfig,
    *,
    uid: str,
    session_id: int,
    validate: bool,
) -> None:
    """Replace one trajectory's object spans with TQ references and check the required slots."""
    import transfer_queue as tq

    aux_objects = field.pop("aux_objects", None)
    teacher_aux_objects = field["extra_fields"].pop("teacher_aux_objects", None)
    if aux_objects or teacher_aux_objects is not None:
        prompt_len = field["prompts"].size(0)
        total_length = prompt_len + field["responses"].size(0)
        if aux_objects:
            field[tq.AUX_SLOT] = tq.AuxRef.from_spans(clip_aux_spans(aux_objects, total_length), seq_len=total_length)
        if teacher_aux_objects is not None:
            # Each response token is predicted by the preceding input row.
            teacher_spans = clip_aux_spans(teacher_aux_objects, end=total_length - 1, start=max(prompt_len - 1, 0))
            field[tq.AUX_TEACHER_SLOT] = tq.AuxRef.from_spans(teacher_spans, seq_len=total_length)

    if aux_output.routed_experts:
        assert tq.AUX_SLOT in field, f"Missing auxiliary routing {tq.AUX_SLOT!r} in session {uid}_{session_id}"
    if aux_output.teacher_topk and not validate:
        assert tq.AUX_TEACHER_SLOT in field, (
            f"Missing auxiliary teacher output {tq.AUX_TEACHER_SLOT!r} in session {uid}_{session_id}"
        )
