import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import cuda_ipc_transport_utils as cuda_ipc_module
from sglang.srt.utils import is_cuda, is_hip
from sglang.srt.utils.cuda_ipc_transport_utils import (
    CudaIpcTensorTransportProxy,
    MmItemMemoryPool,
    _normalize_pool_cache_key,
    _pool_handle_cache_clear,
    _pool_handle_cache_set,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=6, suite="stage-b-test-small-1-gpu")


class TestCudaIpcTransportUtils(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for CUDA IPC transport tests.")
        if not (is_cuda() or is_hip()):
            self.skipTest("CUDA/ROCm not available.")
        _pool_handle_cache_clear()
        self._pools = []

    def tearDown(self):
        _pool_handle_cache_clear()
        for pool in self._pools:
            pool.shutdown()

    def _make_pool(self, memory_size=4096):
        pool = MmItemMemoryPool(memory_size=memory_size, recycle_interval=3600.0)
        self._pools.append(pool)
        return pool

    def _make_tensor(self, start: int, shape=(4, 4), dtype=torch.float16):
        numel = 1
        for dim in shape:
            numel *= dim
        return (
            torch.arange(start, start + numel, device="cuda", dtype=dtype)
            .reshape(shape)
            .contiguous()
        )

    def _make_proxy(self, pool: MmItemMemoryPool, tensor: torch.Tensor):
        sync_flag, available_slice, byte_offset = pool.return_a_slice_tensor_with_flag(
            tensor
        )
        self.assertIsInstance(available_slice, torch.Tensor)
        available_slice.copy_(tensor.view(torch.int8).view(-1), non_blocking=False)
        return CudaIpcTensorTransportProxy(
            data=available_slice,
            info_data=tensor,
            sync_buffer_meta=sync_flag,
            pool_ipc_handle=pool._pool_ipc_handle,
            pool_byte_offset=byte_offset,
            pool_device_index=pool._pool_device_index,
        )

    def _patch_open_with_pool_storage(self, *pools: MmItemMemoryPool):
        """Mock _open_pooled_storage_uncached to return the pool's own storage.

        CUDA IPC handles can only be opened from a *different* process, so
        unit tests running in a single process must bypass the real
        ``_new_shared_cuda`` driver call.  This helper maps each pool's IPC
        handle to its local ``memory_pool.untyped_storage()`` so the
        reconstruction path works without inter-process communication.
        """
        counter = {"n": 0}
        handle_to_storage = {}
        for pool in pools:
            key = _normalize_pool_cache_key(
                pool._pool_ipc_handle, pool._pool_device_index
            )
            handle_to_storage[key] = pool.memory_pool.untyped_storage()

        def fake_open(pool_handle):
            counter["n"] += 1
            # Derive cache key from the handle tuple to find the right pool.
            device_idx = pool_handle[0] if isinstance(pool_handle, tuple) else 0
            key = _normalize_pool_cache_key(pool_handle, device_idx)
            storage = handle_to_storage.get(key)
            if storage is None:
                raise RuntimeError(f"No pool registered for handle key {key}")
            return storage

        ctx = patch.object(
            cuda_ipc_module, "_open_pooled_storage_uncached", side_effect=fake_open
        )
        return ctx, counter

    def test_pool_cache_reuses_same_handle(self):
        pool = self._make_pool()
        proxy_a = self._make_proxy(pool, self._make_tensor(0))
        proxy_b = self._make_proxy(pool, self._make_tensor(16))
        tensor_a, tensor_b = self._make_tensor(0), self._make_tensor(16)

        ctx, counter = self._patch_open_with_pool_storage(pool)
        with ctx:
            rebuilt_a = proxy_a.reconstruct_on_target_device(
                torch.cuda.current_device()
            )
            rebuilt_b = proxy_b.reconstruct_on_target_device(
                torch.cuda.current_device()
            )

        self.assertTrue(torch.equal(rebuilt_a, tensor_a))
        self.assertTrue(torch.equal(rebuilt_b, tensor_b))
        self.assertEqual(counter["n"], 1)

    def test_cached_failure_invalidates_and_retries_uncached(self):
        pool = self._make_pool()
        tensor = self._make_tensor(32)
        proxy = self._make_proxy(pool, tensor)
        cache_key = _normalize_pool_cache_key(
            pool._pool_ipc_handle, pool._pool_device_index
        )
        bad_entry = object()
        _pool_handle_cache_set(cache_key, bad_entry)  # inject bad entry

        ctx, counter = self._patch_open_with_pool_storage(pool)
        with ctx:
            rebuilt = proxy.reconstruct_on_target_device(torch.cuda.current_device())

        self.assertTrue(torch.equal(rebuilt, tensor))
        self.assertEqual(counter["n"], 1)
        self.assertIsNot(cuda_ipc_module._pool_storage_cache[cache_key], bad_entry)

    def test_distinct_pool_handles_do_not_cross_poison(self):
        pool_a, pool_b = self._make_pool(), self._make_pool()
        tensor_a1, tensor_a2 = self._make_tensor(96), self._make_tensor(112)
        tensor_b1, tensor_b2 = self._make_tensor(128), self._make_tensor(144)
        proxy_b1 = self._make_proxy(pool_b, tensor_b1)
        proxy_b2 = self._make_proxy(pool_b, tensor_b2)
        proxy_a1 = self._make_proxy(pool_a, tensor_a1)
        proxy_a2 = self._make_proxy(pool_a, tensor_a2)

        key_a = _normalize_pool_cache_key(
            pool_a._pool_ipc_handle, pool_a._pool_device_index
        )
        key_b = _normalize_pool_cache_key(
            pool_b._pool_ipc_handle, pool_b._pool_device_index
        )

        ctx, counter = self._patch_open_with_pool_storage(pool_a, pool_b)
        with ctx:
            rebuilt_b1 = proxy_b1.reconstruct_on_target_device(
                torch.cuda.current_device()
            )
            rebuilt_b2 = proxy_b2.reconstruct_on_target_device(
                torch.cuda.current_device()
            )
            self.assertEqual(counter["n"], 1)  # only pool_b opened
            _pool_handle_cache_set(key_a, object())  # poison pool_a entry
            rebuilt_a1 = proxy_a1.reconstruct_on_target_device(
                torch.cuda.current_device()
            )
            self.assertEqual(counter["n"], 2)  # pool_a opened (retry after poison)
            rebuilt_a2 = proxy_a2.reconstruct_on_target_device(
                torch.cuda.current_device()
            )
            rebuilt_b3 = self._make_proxy(
                pool_b, tensor_b1
            ).reconstruct_on_target_device(torch.cuda.current_device())

        self.assertTrue(torch.equal(rebuilt_a1, tensor_a1))
        self.assertTrue(torch.equal(rebuilt_a2, tensor_a2))
        self.assertTrue(torch.equal(rebuilt_b1, tensor_b1))
        self.assertTrue(torch.equal(rebuilt_b2, tensor_b2))
        self.assertTrue(torch.equal(rebuilt_b3, tensor_b1))
        self.assertEqual(counter["n"], 2)  # pool_b cache still valid
        self.assertIn(key_a, cuda_ipc_module._pool_storage_cache)
        self.assertIn(key_b, cuda_ipc_module._pool_storage_cache)


if __name__ == "__main__":
    unittest.main()
