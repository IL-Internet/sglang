# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any, Dict, Iterable

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    from torch.distributed.tensor import DTensor
except Exception:
    DTensor = None


class WeightChecker:
    def __init__(self, pipeline):
        self._pipeline = pipeline
        self._snapshot_tensors: Dict[str, torch.Tensor] | None = None

    def handle(self, action: str) -> None:
        logger.info("[WeightChecker] handle action=%s", action)
        if action == "snapshot":
            self._snapshot()
        elif action == "reset_tensors":
            self._reset_tensors()
        elif action == "compare":
            self._compare()
        else:
            raise ValueError(f"Unsupported action={action}")

    def _snapshot(self) -> None:
        named_tensors = [
            (name, tensor.detach().cpu().clone())
            for name, tensor in self._model_state()
        ]
        self._snapshot_tensors = dict(named_tensors)
        if len(self._snapshot_tensors) != len(named_tensors):
            raise ValueError("Found duplicated tensor names in pipeline modules")

    @torch.no_grad()
    def _reset_tensors(self) -> None:
        for _, tensor in self._model_state():
            if DTensor is not None and isinstance(tensor, DTensor):
                tensor._local_tensor.copy_(_random_like(tensor._local_tensor))
            else:
                tensor.copy_(_random_like(tensor))

    def _compare(self) -> None:
        if self._snapshot_tensors is None:
            raise ValueError("snapshot must be called before compare")

        _check_tensors(
            expect_tensors=self._snapshot_tensors.items(),
            actual_tensors=(
                (name, tensor.detach()) for name, tensor in self._model_state()
            ),
        )

    def _model_state(self) -> Iterable[tuple[str, torch.Tensor]]:
        for module_name in sorted(self._pipeline.modules):
            module = _unwrap_module(self._pipeline.modules[module_name])
            if not isinstance(module, torch.nn.Module):
                continue

            for tensor_name, tensor in module.named_parameters():
                yield f"{module_name}.{tensor_name}", tensor

            for tensor_name, tensor in module.named_buffers():
                yield f"{module_name}.{tensor_name}", tensor


def _unwrap_module(module: Any) -> Any:
    if hasattr(module, "_orig_mod") and isinstance(module._orig_mod, torch.nn.Module):
        return module._orig_mod
    return module


def _check_tensors(
    expect_tensors: Iterable[tuple[str, torch.Tensor]],
    actual_tensors: Iterable[tuple[str, torch.Tensor]],
) -> None:
    expect_tensors = list(expect_tensors)
    actual_tensors = list(actual_tensors)

    if len(expect_tensors) != len(actual_tensors):
        raise ValueError(
            f"Tensor count mismatch: expected={len(expect_tensors)} actual={len(actual_tensors)}"
        )

    matched_count = 0
    error_messages = []

    for (expect_name, expect), (actual_name, actual) in zip(
        expect_tensors, actual_tensors, strict=True
    ):
        if expect_name != actual_name:
            raise ValueError(
                f"Tensor name mismatch: expected={expect_name} actual={actual_name}"
            )
        if expect.shape != actual.shape:
            raise ValueError(
                f"Shape mismatch for {expect_name}: expected={tuple(expect.shape)} actual={tuple(actual.shape)}"
            )
        if expect.dtype != actual.dtype:
            raise ValueError(
                f"Dtype mismatch for {expect_name}: expected={expect.dtype} actual={actual.dtype}"
            )

        expect = expect.to(device=actual.device)
        if torch.equal(expect, actual):
            matched_count += 1
            continue

        abs_diff = (actual.float() - expect.float()).abs()
        error_messages.append(
            f"{expect_name} shape={tuple(actual.shape)} dtype={actual.dtype} "
            f"max_abs_err={abs_diff.max()} mean_abs_err={abs_diff.mean()}"
        )

    logger.info("[WeightChecker] matched %d tensors", matched_count)
    if error_messages:
        raise ValueError(
            "weight mismatch detected for "
            f"{len(error_messages)}/{len(expect_tensors)} tensors "
            f"(matched={matched_count}).\n" + "\n".join(error_messages)
        )


def _random_like(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype.is_floating_point:
        return torch.rand(tensor.shape, device=tensor.device, dtype=torch.float32).to(
            tensor.dtype
        )

    if tensor.dtype == torch.bool:
        return torch.rand(tensor.shape, device=tensor.device) > 0.5

    info = torch.iinfo(tensor.dtype)
    return torch.randint(
        low=int(info.min),
        high=int(info.max),
        size=tensor.shape,
        device=tensor.device,
        dtype=tensor.dtype,
    )
