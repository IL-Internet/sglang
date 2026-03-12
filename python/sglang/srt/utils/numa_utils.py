import logging
from contextlib import contextmanager

from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


@contextmanager
def configure_subprocess(server_args: ServerArgs, gpu_id: int):
    del server_args, gpu_id
    yield
