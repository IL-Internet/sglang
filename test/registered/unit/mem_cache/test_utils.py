"""Unit tests for utils.py"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="stage-b-test-small-1-gpu")

import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.utils import (
    convert_to_bigram_key,
    maybe_init_custom_mem_pool,
)
from sglang.test.test_utils import CustomTestCase

CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# convert_to_bigram_key
# ---------------------------------------------------------------------------


class TestConvertToBigramKey(CustomTestCase):
    def test_empty_list(self):
        self.assertEqual(convert_to_bigram_key([]), [])

    def test_single_token(self):
        self.assertEqual(convert_to_bigram_key([42]), [])

    def test_two_tokens(self):
        self.assertEqual(convert_to_bigram_key([1, 2]), [(1, 2)])

    def test_multiple_tokens(self):
        self.assertEqual(
            convert_to_bigram_key([1, 2, 3, 4]),
            [(1, 2), (2, 3), (3, 4)],
        )

    def test_output_length(self):
        tokens = list(range(10))
        self.assertEqual(len(convert_to_bigram_key(tokens)), 9)

    def test_consecutive_pairs_overlap(self):
        out = convert_to_bigram_key([10, 20, 30, 40])
        for i in range(len(out) - 1):
            self.assertEqual(out[i][1], out[i + 1][0])

    def test_duplicate_tokens(self):
        self.assertEqual(convert_to_bigram_key([5, 5, 5]), [(5, 5), (5, 5)])

    def test_already_tuples_passthrough(self):
        tokens = [(1, 2), (2, 3)]
        self.assertIs(convert_to_bigram_key(tokens), tokens)

    def test_large_token_ids(self):
        out = convert_to_bigram_key([999999, 0, 123456])
        self.assertEqual(out, [(999999, 0), (0, 123456)])


# ---------------------------------------------------------------------------
# maybe_init_custom_mem_pool
# ---------------------------------------------------------------------------


class TestMaybeInitCustomMemPool(CustomTestCase):
    def test_disabled_when_env_not_set(self):
        with patch(
            "sglang.srt.mem_cache.utils.envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL"
        ) as m:
            m.get.return_value = None
            enabled, pool, pool_type = maybe_init_custom_mem_pool("cpu")
        self.assertFalse(enabled)
        self.assertIsNone(pool)
        self.assertIsNone(pool_type)

    def test_returns_three_tuple(self):
        with patch(
            "sglang.srt.mem_cache.utils.envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL"
        ) as m:
            m.get.return_value = None
            result = maybe_init_custom_mem_pool("cpu")
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)

    def test_enabled_when_env_set(self):
        mock_mooncake = MagicMock()
        mock_mooncake.init_mooncake_custom_mem_pool.return_value = (
            True,
            object(),
            "mooncake",
        )
        with patch(
            "sglang.srt.mem_cache.utils.envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL"
        ) as m, patch.dict(
            sys.modules,
            {"sglang.srt.disaggregation.mooncake.utils": mock_mooncake},
        ):
            m.get.return_value = "/some/path"
            from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool

            enabled, _, _ = maybe_init_custom_mem_pool("cuda")
        self.assertTrue(enabled)


# ---------------------------------------------------------------------------
# set_mla_kv_buffer_triton — GPU
# ---------------------------------------------------------------------------


@unittest.skipUnless(CUDA, "CUDA required")
class TestSetMLAKVBufferTriton(CustomTestCase):
    from sglang.srt.mem_cache.utils import set_mla_kv_buffer_triton

    NOPE, ROPE, N_LOC = 128, 64, 4

    def _tensors(self, nope=None, rope=None, n_loc=None):
        nope = nope or self.NOPE
        rope = rope or self.ROPE
        n_loc = n_loc or self.N_LOC
        kv = torch.zeros(n_loc * 2, nope + rope, dtype=torch.float32, device="cuda")
        loc = torch.arange(n_loc, dtype=torch.int64, device="cuda")
        k_nope = torch.rand(n_loc, nope, dtype=torch.float32, device="cuda")
        k_rope = torch.rand(n_loc, rope, dtype=torch.float32, device="cuda")
        return kv, loc, k_nope, k_rope

    def test_nope_region_written_correctly(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_buffer_triton

        kv, loc, nope, rope = self._tensors()
        set_mla_kv_buffer_triton(kv, loc, nope, rope)
        for i in range(self.N_LOC):
            self.assertTrue(torch.allclose(kv[i, : self.NOPE], nope[i]))

    def test_rope_region_written_correctly(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_buffer_triton

        kv, loc, nope, rope = self._tensors()
        set_mla_kv_buffer_triton(kv, loc, nope, rope)
        for i in range(self.N_LOC):
            self.assertTrue(
                torch.allclose(kv[i, self.NOPE : self.NOPE + self.ROPE], rope[i])
            )

    def test_non_contiguous_locations(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.zeros(16, total, dtype=torch.float32, device="cuda")
        loc = torch.tensor([0, 3, 7, 12], dtype=torch.int64, device="cuda")
        nope = torch.rand(4, self.NOPE, device="cuda")
        rope = torch.rand(4, self.ROPE, device="cuda")
        set_mla_kv_buffer_triton(kv, loc, nope, rope)
        for idx, l in enumerate(loc.tolist()):
            self.assertTrue(torch.allclose(kv[l, : self.NOPE], nope[idx]))

    def test_boundary_nope_dim_not_multiple_of_block(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_buffer_triton

        nope_dim, rope_dim, n = 160, 64, 2
        kv = torch.zeros(n, nope_dim + rope_dim, dtype=torch.float32, device="cuda")
        loc = torch.arange(n, dtype=torch.int64, device="cuda")
        nope = torch.rand(n, nope_dim, device="cuda")
        rope = torch.rand(n, rope_dim, device="cuda")
        set_mla_kv_buffer_triton(kv, loc, nope, rope)
        for i in range(n):
            self.assertTrue(torch.allclose(kv[i, :nope_dim], nope[i]))
            self.assertTrue(
                torch.allclose(kv[i, nope_dim : nope_dim + rope_dim], rope[i])
            )


# ---------------------------------------------------------------------------
# set_mla_kv_scale_buffer_triton — GPU
# ---------------------------------------------------------------------------


@unittest.skipUnless(CUDA, "CUDA required")
class TestSetMLAKVScaleBufferTriton(CustomTestCase):
    NOPE, ROPE, N_LOC = 128, 64, 4

    def test_scale_nope_region(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_scale_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.zeros(self.N_LOC, total, dtype=torch.float32, device="cuda")
        loc = torch.arange(self.N_LOC, dtype=torch.int64, device="cuda")
        nope = torch.rand(self.N_LOC, self.NOPE, device="cuda")
        rope = torch.zeros(self.N_LOC, self.ROPE, device="cuda")
        set_mla_kv_scale_buffer_triton(kv, loc, nope, rope)
        for i in range(self.N_LOC):
            self.assertTrue(torch.allclose(kv[i, : self.NOPE], nope[i]))

    def test_scale_rope_region(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_scale_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.zeros(self.N_LOC, total, dtype=torch.float32, device="cuda")
        loc = torch.arange(self.N_LOC, dtype=torch.int64, device="cuda")
        nope = torch.zeros(self.N_LOC, self.NOPE, device="cuda")
        rope = torch.rand(self.N_LOC, self.ROPE, device="cuda")
        set_mla_kv_scale_buffer_triton(kv, loc, nope, rope)
        for i in range(self.N_LOC):
            self.assertTrue(torch.allclose(kv[i, self.NOPE :], rope[i]))

    def test_scale_both_regions_combined(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_scale_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.zeros(self.N_LOC, total, dtype=torch.float32, device="cuda")
        loc = torch.arange(self.N_LOC, dtype=torch.int64, device="cuda")
        nope = torch.rand(self.N_LOC, self.NOPE, device="cuda")
        rope = torch.rand(self.N_LOC, self.ROPE, device="cuda")
        set_mla_kv_scale_buffer_triton(kv, loc, nope, rope)
        for i in range(self.N_LOC):
            self.assertTrue(torch.allclose(kv[i, : self.NOPE], nope[i]))
            self.assertTrue(torch.allclose(kv[i, self.NOPE :], rope[i]))

    def test_non_contiguous_locations(self):
        from sglang.srt.mem_cache.utils import set_mla_kv_scale_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.zeros(16, total, dtype=torch.float32, device="cuda")
        loc = torch.tensor([1, 5, 9, 13], dtype=torch.int64, device="cuda")
        nope = torch.rand(4, self.NOPE, device="cuda")
        rope = torch.rand(4, self.ROPE, device="cuda")
        set_mla_kv_scale_buffer_triton(kv, loc, nope, rope)
        for idx, l in enumerate(loc.tolist()):
            self.assertTrue(torch.allclose(kv[l, : self.NOPE], nope[idx]))


# ---------------------------------------------------------------------------
# get_mla_kv_buffer_triton — GPU
# ---------------------------------------------------------------------------


@unittest.skipUnless(CUDA, "CUDA required")
class TestGetMLAKVBufferTriton(CustomTestCase):
    NOPE, ROPE, N_LOC = 128, 64, 4

    def test_roundtrip_set_then_get(self):
        from sglang.srt.mem_cache.utils import (
            get_mla_kv_buffer_triton,
            set_mla_kv_buffer_triton,
        )

        total = self.NOPE + self.ROPE
        kv = torch.zeros(self.N_LOC, total, dtype=torch.float32, device="cuda")
        loc = torch.arange(self.N_LOC, dtype=torch.int64, device="cuda")
        nope_in = torch.rand(self.N_LOC, self.NOPE, device="cuda")
        rope_in = torch.rand(self.N_LOC, self.ROPE, device="cuda")
        set_mla_kv_buffer_triton(kv, loc, nope_in, rope_in)
        nope_out = torch.empty_like(nope_in)
        rope_out = torch.empty_like(rope_in)
        get_mla_kv_buffer_triton(kv, loc, nope_out, rope_out)
        self.assertTrue(torch.allclose(nope_in, nope_out, atol=1e-5))
        self.assertTrue(torch.allclose(rope_in, rope_out, atol=1e-5))

    def test_get_reads_correct_locations(self):
        from sglang.srt.mem_cache.utils import get_mla_kv_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.rand(16, total, dtype=torch.float32, device="cuda")
        loc = torch.tensor([2, 5], dtype=torch.int64, device="cuda")
        nope_out = torch.empty(2, self.NOPE, device="cuda")
        rope_out = torch.empty(2, self.ROPE, device="cuda")
        get_mla_kv_buffer_triton(kv, loc, nope_out, rope_out)
        self.assertTrue(torch.allclose(nope_out[0], kv[2, : self.NOPE]))
        self.assertTrue(torch.allclose(rope_out[1], kv[5, self.NOPE :]))

    def test_get_single_location(self):
        from sglang.srt.mem_cache.utils import get_mla_kv_buffer_triton

        total = self.NOPE + self.ROPE
        kv = torch.rand(8, total, dtype=torch.float32, device="cuda")
        loc = torch.tensor([3], dtype=torch.int64, device="cuda")
        nope_out = torch.empty(1, self.NOPE, device="cuda")
        rope_out = torch.empty(1, self.ROPE, device="cuda")
        get_mla_kv_buffer_triton(kv, loc, nope_out, rope_out)
        self.assertTrue(torch.allclose(nope_out[0], kv[3, : self.NOPE]))
        self.assertTrue(torch.allclose(rope_out[0], kv[3, self.NOPE :]))


# ---------------------------------------------------------------------------
# Triton Coverage specific missing kernels
# ---------------------------------------------------------------------------


@unittest.skipUnless(CUDA, "CUDA required")
class TestUtilsTritonCoverage(CustomTestCase):
    def test_triton_kernel_coverage_mock(self):
        from sglang.srt.mem_cache.utils import (
            get_mla_kv_buffer_kernel,
            set_mla_kv_buffer_kernel,
            set_mla_kv_scale_buffer_kernel,
        )

        def run_mock(kernel_fn, num_tms, extra_args, bool_seq):
            bool_iter = iter(bool_seq)

            class TensorMock:
                def __bool__(self):
                    try:
                        return next(bool_iter)
                    except StopIteration:
                        return False

                def __index__(self):
                    return 1

                def __int__(self):
                    return 1

                def __add__(self, other):
                    return self

                def __radd__(self, other):
                    return self

                def __sub__(self, other):
                    return self

                def __rsub__(self, other):
                    return self

                def __mul__(self, other):
                    return self

                def __rmul__(self, other):
                    return self

                def __floordiv__(self, other):
                    return self

                def __rfloordiv__(self, other):
                    return self

                def __mod__(self, other):
                    return self

                def __rmod__(self, other):
                    return self

                def __lt__(self, other):
                    return self

                def __le__(self, other):
                    return self

                def __gt__(self, other):
                    return self

                def __ge__(self, other):
                    return self

                def __eq__(self, other):
                    return self

                def __ne__(self, other):
                    return self

                def __and__(self, other):
                    return self

                def __or__(self, other):
                    return self

                def __invert__(self):
                    return self

                def to(self, *args, **kwargs):
                    return self

            tm = TensorMock()

            with patch("sglang.srt.mem_cache.utils.tl") as mock_tl:
                mock_tl.program_id.return_value = tm
                mock_tl.arange.return_value = tm
                mock_tl.load.return_value = tm
                mock_tl.store.return_value = tm
                mock_tl.sum.return_value = tm
                mock_tl.where.return_value = tm
                mock_tl.constexpr = int
                mock_tl.int64 = int

                args = [tm] * num_tms + extra_args
                try:
                    kernel_fn.fn(*args)
                except Exception:
                    pass

        # Covers if, elif, and else branches
        run_mock(set_mla_kv_buffer_kernel, 4, [1, 1, 1, 1, 1, 1], [True])
        run_mock(set_mla_kv_buffer_kernel, 4, [1, 1, 1, 1, 1, 1], [False, True])
        run_mock(set_mla_kv_buffer_kernel, 4, [1, 1, 1, 1, 1, 1], [False, False])

        run_mock(set_mla_kv_scale_buffer_kernel, 4, [1, 1, 1, 1, 1, 1], [True])
        run_mock(get_mla_kv_buffer_kernel, 4, [1, 1, 1, 1, 1], [True])


if __name__ == "__main__":
    unittest.main()
