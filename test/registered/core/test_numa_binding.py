import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.utils.common import (
    GpuNumaBindingPlan,
    _apply_cpu_affinity,
    maybe_reindex_device_id,
    parse_nvidia_smi_topology,
    resolve_gpu_numa_binding_plan,
)

_TOPOLOGY_SAMPLE = """
        GPU0    NIC0    NIC1    NIC2    NIC3    NIC4    NIC5    NIC6    NIC7    NIC8    CPU Affinity    NUMA Affinity   GPU NUMA ID
GPU0     X      NODE    PXB     PXB     NODE    NODE    SYS     SYS     SYS     SYS     0-31,64-95      0               N/A
NIC0    NODE     X      NODE    NODE    NODE    NODE    SYS     SYS     SYS     SYS

Legend:

  X    = Self
"""


class TestNumaBinding(unittest.TestCase):
    def test_parse_nvidia_smi_topology_extracts_binding_fields(self):
        parsed = parse_nvidia_smi_topology(_TOPOLOGY_SAMPLE)

        self.assertEqual(set(parsed.keys()), {0})
        self.assertEqual(parsed[0].physical_gpu_id, 0)
        self.assertEqual(parsed[0].cpu_affinity_raw, "0-31,64-95")
        self.assertEqual(parsed[0].cpu_affinity[:3], (0, 1, 2))
        self.assertEqual(parsed[0].cpu_affinity[-3:], (93, 94, 95))
        self.assertEqual(parsed[0].numa_affinity_raw, "0")
        self.assertEqual(parsed[0].numa_nodes, (0,))
        self.assertEqual(parsed[0].gpu_numa_id_raw, "N/A")

    @patch("sglang.srt.utils.common.get_gpu_topology_binding")
    @patch("sglang.srt.utils.common.get_physical_cpus_by_numa")
    def test_manual_numa_node_overrides_auto_binding(
        self, mock_get_physical_cpus_by_numa, mock_get_gpu_topology_binding
    ):
        mock_get_physical_cpus_by_numa.return_value = {1: {4, 5, 6}}
        mock_get_gpu_topology_binding.return_value = SimpleNamespace(
            cpu_affinity_raw="0-31,64-95",
            numa_affinity_raw="0",
            gpu_numa_id_raw="N/A",
        )
        server_args = SimpleNamespace(
            numa_node=[1],
            disable_hicache_numa_detect=False,
        )

        with envs.SGLANG_AUTO_NUMA_BIND.override(True):
            plan = resolve_gpu_numa_binding_plan(
                server_args,
                0,
                manual_numa_index=0,
                source="scheduler",
            )

        self.assertEqual(plan.source, "manual")
        self.assertEqual(plan.target_numa_node, 1)
        self.assertEqual(plan.cpu_candidates, (4, 5, 6))
        self.assertTrue(plan.should_bind_cpu)
        self.assertTrue(plan.should_bind_memory)

    @patch("sglang.srt.utils.common.is_cuda_alike", return_value=True)
    @patch("sglang.srt.utils.common.get_gpu_topology_binding")
    @patch("sglang.srt.utils.common.get_physical_cpus_by_numa")
    def test_manual_numa_node_uses_subprocess_index_when_device_is_reindexed(
        self,
        mock_get_physical_cpus_by_numa,
        mock_get_gpu_topology_binding,
        _mock_is_cuda_alike,
    ):
        mock_get_physical_cpus_by_numa.return_value = {0: {0, 1}, 1: {2, 3}}
        mock_get_gpu_topology_binding.return_value = SimpleNamespace(
            cpu_affinity_raw="2-3",
            numa_affinity_raw="1",
            gpu_numa_id_raw="N/A",
        )
        server_args = SimpleNamespace(
            numa_node=[0, 1],
            disable_hicache_numa_detect=False,
        )

        with envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(True):
            with maybe_reindex_device_id(1) as gpu_id:
                plan = resolve_gpu_numa_binding_plan(
                    server_args,
                    gpu_id,
                    manual_numa_index=1,
                    source="scheduler",
                )

        self.assertEqual(plan.logical_gpu_id, 0)
        self.assertEqual(plan.physical_gpu_id, 1)
        self.assertEqual(plan.target_numa_node, 1)
        self.assertEqual(plan.cpu_candidates, (2, 3))

    def test_hicache_disable_overrides_automatic_binding(self):
        server_args = SimpleNamespace(
            numa_node=None,
            disable_hicache_numa_detect=True,
        )

        with envs.SGLANG_AUTO_NUMA_BIND.override(True):
            plan = resolve_gpu_numa_binding_plan(
                server_args,
                0,
                source="hicache",
                for_hicache=True,
            )

        self.assertEqual(plan.source, "disabled")
        self.assertFalse(plan.should_bind_cpu)
        self.assertFalse(plan.should_bind_memory)
        self.assertIn("disable-hicache-numa-detect", plan.reason)

    @patch("sglang.srt.utils.common.logger.warning")
    @patch("sglang.srt.utils.common.psutil.Process")
    def test_cpu_affinity_logs_warning_when_cgroup_excludes_gpu_affinity(
        self, mock_process_cls, mock_warning
    ):
        process = MagicMock()
        process.cpu_affinity.side_effect = [[96, 97]]
        mock_process_cls.return_value = process
        plan = GpuNumaBindingPlan(
            logical_gpu_id=0,
            physical_gpu_id=0,
            source="scheduler",
            target_numa_node=0,
            cpu_candidates=(0, 1, 2),
            cpu_affinity_raw="0-2",
            should_bind_cpu=True,
        )

        applied = _apply_cpu_affinity(plan, log_prefix="test")

        self.assertFalse(applied)
        process.cpu_affinity.assert_called_once_with()
        self.assertTrue(mock_warning.called)


if __name__ == "__main__":
    unittest.main()
