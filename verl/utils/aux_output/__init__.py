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

from .config import normalize_aux_output_config
from .lifecycle import AuxTrainerState, aux_watermark, reclaim_aux_prefixes
from .rollout import (
    AuxSpan,
    clip_aux_spans,
    pack_agent_aux_refs,
    stitch_aux_spans,
    validate_tq_aux_fields,
)

__all__ = [
    "AuxSpan",
    "AuxTrainerState",
    "aux_watermark",
    "clip_aux_spans",
    "normalize_aux_output_config",
    "pack_agent_aux_refs",
    "reclaim_aux_prefixes",
    "stitch_aux_spans",
    "validate_tq_aux_fields",
]
