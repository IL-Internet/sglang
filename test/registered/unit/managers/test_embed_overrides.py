"""Unit tests for token embedding overrides."""

import sys
import unittest
from unittest.mock import MagicMock

# Stub out sgl_kernel before any sglang import so the test runs on CPU-only runners.
for _mod in ("sgl_kernel", "sgl_kernel.kvcacheio"):
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

import torch

from sglang.srt.managers.embed_types import TokenEmbeddingOverrides
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import _resolve_embed_overrides
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


class TestTokenEmbeddingOverrides(unittest.TestCase):
    """Tests for the TokenEmbeddingOverrides dataclass."""

    def test_create_from_tensors(self):
        embeds = torch.randn(3, 8)
        positions = torch.tensor([0, 2, 5])
        overrides = TokenEmbeddingOverrides(embeds=embeds, positions=positions)
        self.assertEqual(overrides.embeds.shape, (3, 8))
        self.assertEqual(overrides.positions.shape, (3,))

    def test_create_from_lists(self):
        embeds = [torch.randn(8) for _ in range(3)]
        positions = [0, 2, 5]
        overrides = TokenEmbeddingOverrides(embeds=embeds, positions=positions)
        self.assertEqual(overrides.embeds.shape, (3, 8))
        self.assertEqual(overrides.positions.shape, (3,))

    def test_shape_validation_embeds_not_2d(self):
        with self.assertRaises(ValueError, msg="embeds must be 2D"):
            TokenEmbeddingOverrides(
                embeds=torch.randn(3), positions=torch.tensor([0, 1, 2])
            )

    def test_shape_validation_positions_not_1d(self):
        with self.assertRaises(ValueError, msg="positions must be 1D"):
            TokenEmbeddingOverrides(
                embeds=torch.randn(3, 8), positions=torch.tensor([[0, 1, 2]])
            )

    def test_length_mismatch(self):
        with self.assertRaises(ValueError, msg="length mismatch"):
            TokenEmbeddingOverrides(
                embeds=torch.randn(3, 8), positions=torch.tensor([0, 1])
            )

    def test_create_stacked(self):
        embeds = [torch.randn(8) for _ in range(3)]
        positions = [1, 3, 7]
        overrides = TokenEmbeddingOverrides.create_stacked(
            embeds, positions, pin_memory=False
        )
        self.assertEqual(overrides.embeds.shape, (3, 8))
        self.assertTrue(torch.equal(overrides.positions, torch.tensor([1, 3, 7])))
        self.assertFalse(overrides.is_pinned)

    def test_create_stacked_empty_raises(self):
        with self.assertRaises(ValueError, msg="cannot be empty"):
            TokenEmbeddingOverrides.create_stacked([], [], pin_memory=False)


class TestResolveEmbedOverrides(unittest.TestCase):
    """Tests for _resolve_embed_overrides in tokenizer_manager."""

    def test_basic_resolution(self):
        input_ids = [10, 20, 99, 30, 99, 40]
        token_id = 99
        embed_overrides = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

        result = _resolve_embed_overrides(input_ids, token_id, embed_overrides, 3)

        self.assertIsInstance(result, TokenEmbeddingOverrides)
        self.assertTrue(torch.equal(result.positions, torch.tensor([2, 4])))
        self.assertEqual(result.embeds.shape, (2, 3))

    def test_count_mismatch_raises(self):
        input_ids = [10, 99, 30]  # 1 occurrence
        token_id = 99
        embed_overrides = [[0.1], [0.2]]  # 2 vectors

        with self.assertRaises(ValueError, msg="counts must match"):
            _resolve_embed_overrides(input_ids, token_id, embed_overrides, 1)

    def test_no_occurrences_raises(self):
        input_ids = [10, 20, 30]
        token_id = 99
        embed_overrides = [[0.1, 0.2]]

        with self.assertRaises(ValueError, msg="not found in the tokenized input"):
            _resolve_embed_overrides(input_ids, token_id, embed_overrides, 2)

    def test_empty_overrides_raises(self):
        with self.assertRaises(ValueError, msg="must not be empty"):
            _resolve_embed_overrides([1, 50, 3], 50, [], 8)

    def test_single_override(self):
        input_ids = [1, 2, 50, 4]
        token_id = 50
        embed_overrides = [[0.1, 0.2, 0.3, 0.4]]

        result = _resolve_embed_overrides(input_ids, token_id, embed_overrides, 4)
        self.assertTrue(torch.equal(result.positions, torch.tensor([2])))
        self.assertEqual(result.embeds.shape, (1, 4))

    def test_pinned_memory(self):
        input_ids = [1, 50, 3]
        result = _resolve_embed_overrides(input_ids, 50, [[0.1, 0.2]], 2)
        self.assertTrue(result.is_pinned)

    def test_wrong_hidden_dim_raises(self):
        input_ids = [1, 50, 3]
        with self.assertRaises(ValueError, msg="dimension 3, expected 8"):
            _resolve_embed_overrides(input_ids, 50, [[0.1, 0.2, 0.3]], 8)


class TestIoStructValidation(unittest.TestCase):
    """Tests for embed_override validation in io_struct request types."""

    def test_generate_req_overrides_without_token_id_raises(self):
        with self.assertRaises(ValueError, msg="embed_override_token_id must be"):
            req = GenerateReqInput(
                text="hello",
                embed_overrides=[[0.1, 0.2]],
            )
            req.normalize_batch_and_arguments()

    def test_generate_req_token_id_without_overrides_raises(self):
        with self.assertRaises(ValueError, msg="embed_overrides must be"):
            req = GenerateReqInput(
                text="hello",
                embed_override_token_id=50,
            )
            req.normalize_batch_and_arguments()

    def test_generate_req_overrides_without_input_raises(self):
        with self.assertRaises(ValueError, msg="requires input_ids"):
            req = GenerateReqInput(
                embed_override_token_id=50,
                embed_overrides=[[0.1, 0.2]],
            )
            req.normalize_batch_and_arguments()

    def test_generate_req_valid_overrides(self):
        req = GenerateReqInput(
            text="hello <placeholder> world",
            embed_override_token_id=50,
            embed_overrides=[[0.1, 0.2, 0.3]],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.embed_override_token_id, 50)
        self.assertEqual(req.embed_overrides, [[0.1, 0.2, 0.3]])

    def test_embedding_req_overrides_without_token_id_raises(self):
        with self.assertRaises(ValueError, msg="embed_override_token_id must be"):
            req = EmbeddingReqInput(
                text="hello",
                embed_overrides=[[0.1, 0.2]],
            )
            req.normalize_batch_and_arguments()

    def test_embedding_req_token_id_without_overrides_raises(self):
        with self.assertRaises(ValueError, msg="embed_overrides must be"):
            req = EmbeddingReqInput(
                text="hello",
                embed_override_token_id=50,
            )
            req.normalize_batch_and_arguments()

    def test_embedding_req_valid_overrides(self):
        req = EmbeddingReqInput(
            text="hello",
            embed_override_token_id=50,
            embed_overrides=[[0.1, 0.2, 0.3]],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.embed_override_token_id, 50)

    def test_overrides_propagated_in_getitem(self):
        req = GenerateReqInput(
            text=["hello", "world"],
            embed_override_token_id=50,
            embed_overrides=[[0.1, 0.2]],
            sampling_params=[{}, {}],
        )
        req.normalize_batch_and_arguments()

        item = req[0]
        self.assertEqual(item.embed_override_token_id, 50)
        self.assertEqual(item.embed_overrides, [[0.1, 0.2]])

    def test_embedding_req_overrides_propagated_in_getitem(self):
        req = EmbeddingReqInput(
            text=["hello", "world"],
            embed_override_token_id=50,
            embed_overrides=[[0.1, 0.2]],
        )
        req.normalize_batch_and_arguments()

        item = req[0]
        self.assertEqual(item.embed_override_token_id, 50)
        self.assertEqual(item.embed_overrides, [[0.1, 0.2]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
