# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import unittest
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.utils import weight_checker as weight_checker_mod
from sglang.multimodal_gen.runtime.utils.weight_checker import WeightChecker


class _ToyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.register_buffer("running_scale", torch.ones(4))
        self.register_buffer(
            "feature_mask",
            torch.tensor([True, False, True, False], dtype=torch.bool),
        )


class _WrappedModule:
    def __init__(self, module: torch.nn.Module):
        self._orig_mod = module


class _FakePipeline:
    def __init__(self):
        self.modules = {
            "tokenizer": object(),
            "transformer": _WrappedModule(_ToyModule()),
            "vae": _ToyModule(),
        }


class _FakeDTensor:
    def __init__(self, local_tensor: torch.Tensor):
        self._local_tensor = local_tensor


class TestWeightChecker(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.pipeline = _FakePipeline()
        self.checker = WeightChecker(self.pipeline)

    def test_snapshot_then_compare_succeeds(self):
        self.checker.handle("snapshot")
        self.checker.handle("compare")

    def test_reset_tensors_makes_compare_fail(self):
        self.checker.handle("snapshot")
        self.checker.handle("reset_tensors")

        with self.assertRaisesRegex(ValueError, "weight mismatch detected"):
            self.checker.handle("compare")

    def test_compare_requires_snapshot(self):
        with self.assertRaisesRegex(
            ValueError, "snapshot must be called before compare"
        ):
            self.checker.handle("compare")

    def test_unsupported_action_raises(self):
        with self.assertRaisesRegex(ValueError, "Unsupported action=bad_action"):
            self.checker.handle("bad_action")

    def test_reset_tensors_updates_dtensor_local_shard(self):
        local_tensor = torch.zeros(4)
        dtensor = _FakeDTensor(local_tensor)
        checker = WeightChecker(_FakePipeline())
        checker._model_state = lambda: [("transformer.weight", dtensor)]

        with mock.patch.object(weight_checker_mod, "DTensor", _FakeDTensor):
            checker.handle("reset_tensors")

        self.assertFalse(torch.equal(local_tensor, torch.zeros_like(local_tensor)))


if __name__ == "__main__":
    unittest.main()
