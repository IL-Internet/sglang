from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.layers.dp_attention import get_attention_tp_group
from sglang.srt.managers.schedule_batch import ServerArgs
from sglang.srt.utils import is_cpu, is_cuda

logger = logging.getLogger(__name__)


@dataclass
class ElasticEPState:
    active_ranks: Optional[torch.Tensor]
    last_active_ranks: Optional[torch.Tensor]
    active_ranks_cpu: Optional[torch.Tensor]

    def is_active_equal_last(self) -> bool:
        return torch.equal(self.active_ranks, self.last_active_ranks)

    def sync_active_to_cpu(self):
        if self.active_ranks is not None:
            self.active_ranks_cpu = self.active_ranks.detach().cpu().clone()

    def snapshot_active_to_last(self):
        if self.active_ranks is not None:
            self.last_active_ranks = self.active_ranks.clone()


class ElasticEPStateManager:
    _instance: Optional[ElasticEPState] = None

    @classmethod
    def instance(cls) -> ElasticEPState:
        return cls._instance

    @classmethod
    def init(cls, server_args: ServerArgs):
        if cls._instance is not None:
            return cls._instance

        if server_args.elastic_ep_backend is not None:
            cls._instance = cls._build_state(ep_size=None, device=None)
        return cls._instance

    @classmethod
    def reset(cls, server_args: ServerArgs):
        from sglang.srt.layers.moe import MoeA2ABackend
        from sglang.srt.layers.moe.token_dispatcher.mooncake import EPBuffer

        moe_a2a_backend = MoeA2ABackend(server_args.moe_a2a_backend)
        if moe_a2a_backend.is_mooncake():
            EPBuffer.mark_ep_member_refresh_needed()
        cls._instance.active_ranks.fill_(1)
        cls._instance.snapshot_active_to_last()
        cls._instance.sync_active_to_cpu()

    @staticmethod
    def _select_device() -> torch.device:
        if is_cuda():
            return torch.device("cuda")
        elif is_cpu():
            return torch.device("cpu")
        else:
            raise NotImplementedError("Only CUDA and CPU support elastic ep now.")

    @classmethod
    def _build_state(
        cls, *, ep_size: Optional[int] = None, device: Optional[torch.device] = None
    ) -> ElasticEPState:
        active = cls.healthy_rank_state(ep_size=ep_size, device=device)
        return ElasticEPState(
            active_ranks=active,
            last_active_ranks=active.clone(),
            active_ranks_cpu=active.detach().cpu().clone(),
        )

    @classmethod
    def healthy_rank_state(
        cls, *, ep_size: Optional[int] = None, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        size = ep_size if ep_size is not None else torch.distributed.get_world_size()
        dev = device if device is not None else cls._select_device()

        return torch.ones(size, dtype=torch.int32, device=dev)


def _check_peer_state_for_group(group, ranks_in_group):
    """Check peer state for a specific group."""
    from mooncake import ep as mooncake_ep

    if not ranks_in_group:
        return None

    # Check device group
    device_backend = group.device_group._get_backend(torch.device("cuda"))
    device_peer_state = mooncake_ep.get_peer_state(device_backend, ranks_in_group)

    # Check cpu group
    cpu_backend = group.cpu_group._get_backend(torch.device("cpu"))
    cpu_peer_state = mooncake_ep.get_peer_state(cpu_backend, ranks_in_group)

    return {"device": device_peer_state, "cpu": cpu_peer_state}


def try_recover_ranks(global_ranks: List[int]):
    from mooncake import ep as mooncake_ep

    logger.info(f"Trying to recover ranks: {global_ranks}")

    backend = torch.distributed.group.WORLD._get_backend(torch.device("cuda"))
    peer_state = mooncake_ep.get_peer_state(backend, global_ranks)

    if not all(peer_state):
        logger.info("Early return from try_recover_ranks")
        return False

    groups = parallel_state._groups
    groups = {group_name: groups[group_name] for group_name in groups}

    for group_name in groups:
        group = groups[group_name]()
        if group is not None:
            group_ranks = group.ranks
            ranks_in_group = [r for r in global_ranks if r in group_ranks]

            if ranks_in_group:
                group_rank_mapping = {
                    global_rank: idx for idx, global_rank in enumerate(group_ranks)
                }
                group_local_ranks = [
                    group_rank_mapping[r]
                    for r in ranks_in_group
                    if r in group_rank_mapping
                ]
                if group_local_ranks:
                    device_backend = group.device_group._get_backend(
                        torch.device("cuda")
                    )
                    group_peer_state = mooncake_ep.get_peer_state(
                        device_backend, group_local_ranks
                    )

                    cpu_backend = group.cpu_group._get_backend(torch.device("cpu"))
                    group_peer_state = mooncake_ep.get_peer_state(
                        cpu_backend, group_local_ranks
                    )

    mooncake_ep.recover_ranks(backend, global_ranks)

    device_group_status = {group_name: False for group_name in groups}
    cpu_group_status = {group_name: False for group_name in groups}
    while True:
        for group_name in groups:
            group = groups[group_name]()
            if group is not None:
                group_ranks = group.ranks
                ranks_in_group = [r for r in global_ranks if r in group_ranks]

                if ranks_in_group:
                    # Convert to group-local ranks
                    group_rank_mapping = {
                        global_rank: idx for idx, global_rank in enumerate(group_ranks)
                    }
                    group_local_ranks = [
                        group_rank_mapping[r]
                        for r in ranks_in_group
                        if r in group_rank_mapping
                    ]

                    if group_local_ranks:
                        if not device_group_status[group_name]:
                            device_backend = group.device_group._get_backend(
                                torch.device("cuda")
                            )
                            group_peer_state = mooncake_ep.get_peer_state(
                                device_backend, group_local_ranks
                            )
                            if all(group_peer_state):
                                mooncake_ep.recover_ranks(
                                    device_backend, group_local_ranks
                                )
                                device_group_status[group_name] = True

                        if not cpu_group_status[group_name]:
                            cpu_backend = group.cpu_group._get_backend(
                                torch.device("cpu")
                            )
                            group_peer_state = mooncake_ep.get_peer_state(
                                cpu_backend, group_local_ranks
                            )
                            if all(group_peer_state):
                                mooncake_ep.recover_ranks(
                                    cpu_backend, group_local_ranks
                                )
                                if (
                                    group.use_message_queue_broadcaster
                                    and group.world_size > 1
                                ):
                                    # Create message queue
                                    from sglang.srt.distributed.device_communicators.shm_broadcast import (
                                        MessageQueue,
                                    )

                                    group.mq_broadcaster = (
                                        MessageQueue.create_from_process_group(
                                            group.cpu_group, 1 << 22, 6
                                        )
                                    )
                                cpu_group_status[group_name] = True
                    else:
                        device_group_status[group_name] = True
                        cpu_group_status[group_name] = True
                else:
                    device_group_status[group_name] = True
                    cpu_group_status[group_name] = True
        if all(device_group_status.values()) and all(cpu_group_status.values()):
            logger.info(f"Recovered ranks {global_ranks}")
            return True
