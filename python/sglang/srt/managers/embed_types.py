# Copyright 2023-2024 SGLang Team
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
# ==============================================================================
"""
Dataclasses for token embedding overrides.

Token embedding overrides allow replacing the model's learned embeddings at
specific token positions with pre-computed vectors before the transformer
forward pass. Unlike ``input_embeds`` (which replaces ALL embeddings),
overrides surgically replace embeddings at designated positions while keeping
the model's learned embeddings elsewhere.

These are placed in a separate module to avoid circular imports between
io_struct.py and schedule_batch.py.
"""

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class TokenEmbeddingOverrides:
    """Embeddings to override at specific token positions.

    Attributes:
        embeds: Tensor [N, hidden_dim] - stacked embedding vectors.
        positions: Tensor [N] - non-negative token positions to override.
        is_pinned: Whether embeds tensor is in pinned memory (for faster GPU transfer).
    """

    embeds: torch.Tensor  # [N, hidden_dim]
    positions: torch.Tensor  # [N]
    is_pinned: bool = field(default=False)

    def __post_init__(self):
        # Auto-convert lists to tensors
        if isinstance(self.embeds, list):
            object.__setattr__(self, "embeds", torch.stack(self.embeds))
        if isinstance(self.positions, list):
            object.__setattr__(
                self, "positions", torch.tensor(self.positions, dtype=torch.long)
            )

        # Validate shapes
        if self.embeds.dim() != 2:
            raise ValueError("embeds must be 2D [N, hidden_dim]")
        if self.positions.dim() != 1:
            raise ValueError("positions must be 1D [N]")
        if self.embeds.shape[0] != self.positions.shape[0]:
            raise ValueError(
                f"embeds/positions length mismatch: "
                f"{self.embeds.shape[0]} != {self.positions.shape[0]}"
            )

    @staticmethod
    def create_stacked(
        embeds_list: List[torch.Tensor],
        positions_list: List[int],
        pin_memory: bool = True,
    ) -> "TokenEmbeddingOverrides":
        """Create with optional pinned memory for faster GPU transfer."""
        if not embeds_list:
            raise ValueError("embeds_list cannot be empty")

        stacked = torch.stack(embeds_list)
        should_pin = pin_memory and stacked.device.type == "cpu"

        if should_pin:
            stacked = stacked.pin_memory()

        positions = torch.tensor(positions_list, dtype=torch.long)
        if should_pin:
            positions = positions.pin_memory()

        return TokenEmbeddingOverrides(
            embeds=stacked,
            positions=positions,
            is_pinned=should_pin,
        )
