import logging
import multiprocessing
import os
import random
import shlex
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_bool_env_var, resolve_gpu_numa_binding_plan

logger = logging.getLogger(__name__)


@contextmanager
def configure_subprocess(
    server_args: ServerArgs, gpu_id: int, *, manual_numa_index: int | None = None
):
    if not envs.SGLANG_NUMA_BIND_V2.get():
        logger.info(
            "%s=0 is ignored during the NUMA binding transition; using the unified binder",
            envs.SGLANG_NUMA_BIND_V2.name,
        )

    try:
        plan = resolve_gpu_numa_binding_plan(
            server_args,
            gpu_id,
            manual_numa_index=manual_numa_index,
            source="subprocess",
            explicit_cpu_affinity=get_bool_env_var("SGLANG_SET_CPU_AFFINITY"),
        )
    except Exception as e:
        logger.warning(
            "Skip subprocess NUMA binding for gpu_id=%s: failed to resolve topology: %s",
            gpu_id,
            e,
        )
        yield
        return

    bind_cpu_ids = _resolve_allowed_cpu_ids(plan.cpu_candidates)
    if plan.cpu_candidates and not bind_cpu_ids:
        logger.warning(
            "Subprocess CPU affinity bind failed for gpu_id=%s physical_gpu=%s: "
            "container CPUs %s do not intersect GPU-affine CPUs %s",
            plan.logical_gpu_id,
            plan.physical_gpu_id,
            psutil.Process().cpu_affinity(),
            sorted(set(plan.cpu_candidates)),
        )

    numactl_args, bind_desc = _resolve_numactl_args(
        cpu_ids=bind_cpu_ids,
        numa_node=plan.target_numa_node,
    )
    if not numactl_args:
        if plan.reason:
            logger.info(
                "Skip subprocess NUMA wrapper for gpu_id=%s physical_gpu=%s: %s",
                plan.logical_gpu_id,
                plan.physical_gpu_id,
                plan.reason,
            )
        yield
        return

    logger.info(
        "Configure subprocess NUMA binding for logical_gpu=%s physical_gpu=%s "
        "cpu_affinity=%s selected_cpus=%s numa_node=%s mode=%s",
        plan.logical_gpu_id,
        plan.physical_gpu_id,
        plan.cpu_affinity_raw,
        list(bind_cpu_ids),
        plan.target_numa_node,
        bind_desc,
    )
    executable, debug_str = _create_numactl_executable(numactl_args=numactl_args)
    with _mp_set_executable(executable=executable, debug_str=debug_str):
        yield


def _resolve_allowed_cpu_ids(cpu_candidates):
    if not cpu_candidates:
        return ()

    current_allowed = set(psutil.Process().cpu_affinity())
    return tuple(sorted(set(cpu_candidates).intersection(current_allowed)))


def _probe_numactl_args(numactl_args):
    try:
        result = subprocess.run(
            ["numactl", *numactl_args, "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.returncode == 0
    except FileNotFoundError:
        logger.warning("numactl is not available; skip subprocess NUMA wrapper")
        return False
    except Exception as e:
        logger.warning("Failed to probe numactl args %s: %s", numactl_args, e)
        return False


def _resolve_numactl_args(*, cpu_ids, numa_node):
    cpu_arg = f"--physcpubind={','.join(map(str, cpu_ids))}" if cpu_ids else None

    if numa_node is not None:
        bind_args = [arg for arg in [cpu_arg, f"--membind={numa_node}"] if arg]
        if _probe_numactl_args(bind_args):
            return bind_args, "membind"

        preferred_args = [arg for arg in [cpu_arg, f"--preferred={numa_node}"] if arg]
        if _probe_numactl_args(preferred_args):
            logger.warning(
                "Falling back to --preferred=%s for subprocess NUMA binding",
                numa_node,
            )
            return preferred_args, "preferred"

        logger.warning(
            "Failed to enable memory binding for NUMA node %s; falling back to CPU-only binding",
            numa_node,
        )

    if cpu_arg is not None and _probe_numactl_args([cpu_arg]):
        return [cpu_arg], "cpu-affinity-only"

    return [], "disabled"


def _create_numactl_executable(numactl_args):
    old_executable = os.fsdecode(multiprocessing.spawn.get_executable())
    quoted_numactl_args = " ".join(shlex.quote(arg) for arg in numactl_args)
    script = (
        "#!/bin/sh\n"
        f'exec numactl {quoted_numactl_args} {shlex.quote(old_executable)} "$@"'
    )
    path = Path(
        f"/tmp/sglang_temp_file_{time.time()}_{random.randrange(0, 10000000)}.sh"
    )
    path.write_text(script)
    path.chmod(0o777)
    return str(path), f"{script=}"


@contextmanager
def _mp_set_executable(executable: str, debug_str: str):
    start_method = multiprocessing.get_start_method()
    assert start_method == "spawn", f"{start_method=}"

    old_executable = os.fsdecode(multiprocessing.spawn.get_executable())
    multiprocessing.spawn.set_executable(executable)
    logger.info(f"mp.set_executable {old_executable} -> {executable} ({debug_str})")
    try:
        yield
    finally:
        assert (
            os.fsdecode(multiprocessing.spawn.get_executable()) == executable
        ), f"{multiprocessing.spawn.get_executable()=}"
        multiprocessing.spawn.set_executable(old_executable)
        logger.info(f"mp.set_executable revert to {old_executable}")
