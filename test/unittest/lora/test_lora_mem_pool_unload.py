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
Unit tests for LoRA memory pool slot release on adapter unload.

These tests reproduce the three failure scenarios described in the bug report:

1. Ghost-uid slot exhaustion: repeated load/unload cycles fill the GPU buffer
   pool with unreachable "ghost" entries, preventing any new adapter from
   obtaining a slot (ValueError from get_available_buffer_slot).

2. LRU eviction crash: when the pool is full of ghost uids, the LRU eviction
   policy cannot find a candidate in its access_order, triggering an
   AssertionError ("Failed to select LRU victim from candidates").

3. FIFO eviction crash: same as scenario 2 but for the FIFO policy.

All tests are pure unit tests; they do NOT require a real model or GPU.
The LoRAMemoryPool and EvictionPolicy objects are exercised directly with
minimal mock infrastructure (no actual weight tensors are loaded).
"""

import unittest
from typing import List
from unittest.mock import MagicMock, patch

from sglang.srt.lora.mem_pool import EmptySlot, LoRAMemoryPool


# ---------------------------------------------------------------------------
# Helpers: build a minimal LoRAMemoryPool without touching the GPU
# ---------------------------------------------------------------------------


def _make_pool(
    max_loras_per_batch: int = 2,
    eviction_policy: str = "lru",
) -> LoRAMemoryPool:
    """
    Construct a LoRAMemoryPool with only the bookkeeping attributes
    (uid_to_buffer_id, buffer_id_to_uid, eviction_policy) populated.

    The heavy parts (init_buffers) are patched out so the test does not
    require a real model or GPU tensor allocation.
    """
    with patch.object(LoRAMemoryPool, "init_buffers", return_value=None):
        # Build a minimal fake hf_config
        fake_hf_config = MagicMock()
        fake_hf_config.num_hidden_layers = 2
        fake_hf_config.hidden_size = 64

        fake_base_model = MagicMock()

        pool = LoRAMemoryPool(
            base_hf_config=fake_hf_config,
            max_loras_per_batch=max_loras_per_batch,
            dtype=None,
            tp_size=1,
            tp_rank=0,
            max_lora_rank=8,
            target_modules={"q_proj", "v_proj"},
            base_model=fake_base_model,
            eviction_policy=eviction_policy,
            lora_added_tokens_size=0,
        )
    return pool


def _simulate_load(pool: LoRAMemoryPool, uid: str, buffer_id: int) -> None:
    """
    Simulate loading adapter ``uid`` into ``buffer_id`` without writing tensors.
    Only the bookkeeping state is updated, mirroring what prepare_lora_batch does.
    """
    pool.uid_to_buffer_id[uid] = buffer_id
    pool.buffer_id_to_uid[buffer_id] = uid
    pool.eviction_policy.mark_used(uid)


# ---------------------------------------------------------------------------
# Scenario 1 – slot exhaustion after repeated load / unload (ghost uids)
# ---------------------------------------------------------------------------


class TestReleaseLoraSlotBasic(unittest.TestCase):
    """
    Verify that release_lora_slot correctly frees the bookkeeping state so
    that the released slot is available for the next adapter.
    """

    def test_slot_freed_after_release(self):
        """Slot must become EMPTY_SLOT after release_lora_slot."""
        pool = _make_pool(max_loras_per_batch=2)
        _simulate_load(pool, "uid_A", buffer_id=0)

        pool.release_lora_slot("uid_A")

        self.assertIsInstance(pool.buffer_id_to_uid[0], EmptySlot)
        self.assertNotIn("uid_A", pool.uid_to_buffer_id)

    def test_eviction_policy_cleared_after_release(self):
        """The eviction policy must no longer track the uid after release."""
        pool = _make_pool(max_loras_per_batch=2, eviction_policy="lru")
        _simulate_load(pool, "uid_A", buffer_id=0)

        pool.release_lora_slot("uid_A")

        # LRU: access_order must not contain the uid
        self.assertNotIn("uid_A", pool.eviction_policy.access_order)

    def test_fifo_eviction_policy_cleared_after_release(self):
        """Same check for the FIFO policy."""
        pool = _make_pool(max_loras_per_batch=2, eviction_policy="fifo")
        _simulate_load(pool, "uid_A", buffer_id=0)

        pool.release_lora_slot("uid_A")

        self.assertNotIn("uid_A", pool.eviction_policy.insertion_order)

    def test_release_noop_for_unloaded_uid(self):
        """release_lora_slot on a uid that was never given a GPU slot is a no-op."""
        pool = _make_pool(max_loras_per_batch=2)
        # Mark used in eviction policy only (no buffer_id mapping)
        pool.eviction_policy.mark_used("uid_X")

        # Must not raise; eviction policy entry should be cleaned up
        pool.release_lora_slot("uid_X")
        self.assertNotIn("uid_X", pool.uid_to_buffer_id)

    def test_release_none_is_noop(self):
        """release_lora_slot(None) is a documented no-op (None = base model)."""
        pool = _make_pool(max_loras_per_batch=2)
        # Should not raise anything
        pool.release_lora_slot(None)

    def test_slot_can_be_reused_after_release(self):
        """After release the freed slot can be occupied by a new adapter."""
        pool = _make_pool(max_loras_per_batch=1)
        _simulate_load(pool, "uid_A", buffer_id=0)

        pool.release_lora_slot("uid_A")

        # Simulate loading a new adapter into the same slot
        _simulate_load(pool, "uid_B", buffer_id=0)

        self.assertEqual(pool.buffer_id_to_uid[0], "uid_B")
        self.assertEqual(pool.uid_to_buffer_id["uid_B"], 0)
        self.assertNotIn("uid_A", pool.uid_to_buffer_id)


# ---------------------------------------------------------------------------
# Scenario 2 – repeated load / unload exhausts all slots (the actual bug)
# ---------------------------------------------------------------------------


class TestGhostUidSlotExhaustion(unittest.TestCase):
    """
    Reproduce the bug: without release_lora_slot, N load/unload cycles on a
    pool of size N leave every slot occupied by a ghost uid, making it
    impossible to load a new adapter.

    With the fix in place these tests pass; they serve as regression guards.
    """

    def _fill_pool_via_load_unload_cycles(
        self,
        pool: LoRAMemoryPool,
        n: int,
    ) -> List[str]:
        """
        Simulate n load-then-release cycles and return the list of uids used.
        Each uid gets buffer_id = i % pool.max_loras_per_batch.
        """
        uids = []
        for i in range(n):
            uid = f"ghost_uid_{i}"
            buffer_id = i % pool.max_loras_per_batch
            _simulate_load(pool, uid, buffer_id)
            pool.release_lora_slot(uid)
            uids.append(uid)
        return uids

    def test_no_ghost_uids_after_cycles(self):
        """After N load/unload cycles no ghost uids should remain."""
        pool = _make_pool(max_loras_per_batch=3)
        self._fill_pool_via_load_unload_cycles(pool, n=6)

        # All slots should be EMPTY
        for slot in pool.buffer_id_to_uid:
            self.assertIsInstance(slot, EmptySlot)
        self.assertEqual(len(pool.uid_to_buffer_id), 0)

    def test_pool_accepts_new_adapter_after_full_cycle(self):
        """
        After filling and releasing all N slots, the pool must accept a new
        adapter into an EMPTY_SLOT without triggering eviction logic.
        """
        n = 3
        pool = _make_pool(max_loras_per_batch=n)
        self._fill_pool_via_load_unload_cycles(pool, n=n)

        # All slots are empty; loading a new uid must succeed
        _simulate_load(pool, "new_uid", buffer_id=0)
        self.assertEqual(pool.uid_to_buffer_id["new_uid"], 0)

    def test_without_fix_ghost_uids_would_block_eviction(self):
        """
        Demonstrate the exact crash scenario: if release_lora_slot is NOT called
        (simulated by manually loading without releasing), the LRU eviction
        cannot select a victim and raises AssertionError.

        This test intentionally triggers the pre-fix crash to confirm that the
        broken code path exists and that our test infrastructure catches it.
        """
        pool = _make_pool(max_loras_per_batch=2, eviction_policy="lru")

        # Manually create ghost state (do NOT call release_lora_slot)
        pool.uid_to_buffer_id["ghost_0"] = 0
        pool.buffer_id_to_uid[0] = "ghost_0"
        pool.uid_to_buffer_id["ghost_1"] = 1
        pool.buffer_id_to_uid[1] = "ghost_1"
        # Note: neither ghost_0 nor ghost_1 is in eviction_policy.access_order

        # Attempt to evict one of the ghosts — this is exactly what
        # get_available_buffer_slot() does when all slots are occupied
        candidates = {"ghost_0", "ghost_1"}
        with self.assertRaises(AssertionError) as ctx:
            pool.eviction_policy.select_victim(candidates)

        self.assertIn("Failed to select LRU victim", str(ctx.exception))


# ---------------------------------------------------------------------------
# Scenario 3 – FIFO eviction crash with ghost uids
# ---------------------------------------------------------------------------


class TestFIFOGhostUidCrash(unittest.TestCase):
    """Mirror of the LRU crash test for the FIFO policy."""

    def test_without_fix_fifo_ghost_uids_crash(self):
        """
        Without calling release_lora_slot, FIFO select_victim also crashes
        when candidates consist entirely of ghost uids.
        """
        pool = _make_pool(max_loras_per_batch=2, eviction_policy="fifo")

        # Manually create ghost state without eviction-policy tracking
        pool.uid_to_buffer_id["ghost_0"] = 0
        pool.buffer_id_to_uid[0] = "ghost_0"
        pool.uid_to_buffer_id["ghost_1"] = 1
        pool.buffer_id_to_uid[1] = "ghost_1"

        candidates = {"ghost_0", "ghost_1"}
        with self.assertRaises(AssertionError) as ctx:
            pool.eviction_policy.select_victim(candidates)

        self.assertIn("Failed to select FIFO victim", str(ctx.exception))

    def test_with_fix_fifo_no_crash_after_release(self):
        """After release_lora_slot the FIFO policy has no ghost uids to trip over."""
        pool = _make_pool(max_loras_per_batch=2, eviction_policy="fifo")
        _simulate_load(pool, "uid_A", buffer_id=0)
        _simulate_load(pool, "uid_B", buffer_id=1)

        pool.release_lora_slot("uid_A")
        pool.release_lora_slot("uid_B")

        # All slots empty; no eviction needed
        self.assertIsInstance(pool.buffer_id_to_uid[0], EmptySlot)
        self.assertIsInstance(pool.buffer_id_to_uid[1], EmptySlot)
        self.assertEqual(len(pool.uid_to_buffer_id), 0)


# ---------------------------------------------------------------------------
# Additional: eviction still works correctly after a mix of load / unload
# ---------------------------------------------------------------------------


class TestEvictionAfterPartialUnload(unittest.TestCase):
    """
    Regression: eviction should still work when only *some* adapters are
    unloaded.  The remaining (live) adapters must be evictable normally.
    """

    def test_lru_eviction_works_after_partial_unload(self):
        """LRU selects the LRU *live* adapter when one slot was unloaded."""
        pool = _make_pool(max_loras_per_batch=3, eviction_policy="lru")

        _simulate_load(pool, "uid_A", buffer_id=0)  # accessed first (LRU)
        _simulate_load(pool, "uid_B", buffer_id=1)
        _simulate_load(pool, "uid_C", buffer_id=2)  # accessed last (MRU)

        # Unload uid_B; uid_A is now the global LRU among remaining adapters
        pool.release_lora_slot("uid_B")

        # Request eviction from the two remaining live adapters
        candidates = {"uid_A", "uid_C"}
        victim = pool.eviction_policy.select_victim(candidates)
        self.assertEqual(victim, "uid_A")

    def test_fifo_eviction_works_after_partial_unload(self):
        """FIFO selects the first-inserted *live* adapter after one is unloaded."""
        pool = _make_pool(max_loras_per_batch=3, eviction_policy="fifo")

        _simulate_load(pool, "uid_A", buffer_id=0)  # inserted first
        _simulate_load(pool, "uid_B", buffer_id=1)
        _simulate_load(pool, "uid_C", buffer_id=2)  # inserted last

        pool.release_lora_slot("uid_A")  # remove the first-inserted

        # uid_B is now the oldest remaining
        candidates = {"uid_B", "uid_C"}
        victim = pool.eviction_policy.select_victim(candidates)
        self.assertEqual(victim, "uid_B")


# ---------------------------------------------------------------------------
# Idempotency: double-release must not corrupt state
# ---------------------------------------------------------------------------


class TestDoubleRelease(unittest.TestCase):
    """release_lora_slot must be idempotent (calling it twice is safe)."""

    def test_double_release_is_safe(self):
        pool = _make_pool(max_loras_per_batch=2)
        _simulate_load(pool, "uid_A", buffer_id=0)

        pool.release_lora_slot("uid_A")
        # Second call must not raise
        pool.release_lora_slot("uid_A")

        self.assertIsInstance(pool.buffer_id_to_uid[0], EmptySlot)
        self.assertNotIn("uid_A", pool.uid_to_buffer_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
