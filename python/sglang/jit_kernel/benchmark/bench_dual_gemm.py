import itertools

import sgl_kernel
import torch
import triton
import triton.testing

from sglang.jit_kernel.benchmark.utils import run_benchmark
from sglang.jit_kernel.cutedsl_dual_gemm import cutedsl_dual_gemm
from sglang.srt.compilation.fusion.ops.triton_ops.dual_gemm import dual_gemm

DEVICE = "cuda"
# M_LIST = [1, 2, 4, 8, 32, 64, 128, 256, 512, 1024]
M_LIST = [1, 8, 32, 64, 128, 256, 512, 1024]
K_LIST = [4096]
N_LIST = [4096, 11008]
DTYPE_LIST = [torch.bfloat16]

configs = list(itertools.product(M_LIST, K_LIST, N_LIST, DTYPE_LIST))


def _is_sm90():
    return torch.cuda.get_device_capability()[0] >= 9


def cutedsl_fn(x, w_gate, w_up, out):
    cutedsl_dual_gemm(x, w_gate, w_up, out)


def triton_fn(x, w, out):
    out.copy_(dual_gemm(x, w))


def reference_fn(x, w, out):
    mm_result = torch.mm(x, w)  # (M, 2*N)
    sgl_kernel.silu_and_mul(mm_result, out)  # (M, N)


def warmup():
    if not _is_sm90():
        return
    for K, N, dtype in set((K, N, dtype) for _, K, N, dtype in configs):
        M = M_LIST[0]
        x = torch.randn((M, K), dtype=dtype, device=DEVICE)
        w_gate = torch.randn((K, N), dtype=dtype, device=DEVICE)
        w_up = torch.randn((K, N), dtype=dtype, device=DEVICE)
        out = torch.empty((M, N), dtype=dtype, device=DEVICE)
        cutedsl_dual_gemm(x, w_gate, w_up, out)
        torch.cuda.synchronize()


LINE_VALS = ["cutedsl", "triton", "reference"]
LINE_NAMES = ["CuteDSL Dual GEMM", "Triton Dual GEMM", "Reference (mm + silu_and_mul)"]
STYLES = [("blue", "-"), ("orange", "--"), ("red", ":")]


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["M", "K", "N", "dtype"],
        x_vals=configs,
        line_arg="provider",
        line_vals=LINE_VALS,
        line_names=LINE_NAMES,
        styles=STYLES,
        ylabel="us",
        plot_name="dual-gemm-performance",
        args={},
    )
)
def benchmark(M: int, K: int, N: int, dtype: torch.dtype, provider: str):
    if provider == "cutedsl" and not _is_sm90():
        return 0.0, 0.0, 0.0

    x = torch.randn((M, K), dtype=dtype, device=DEVICE)
    w_gate = torch.randn((K, N), dtype=dtype, device=DEVICE)
    w_up = torch.randn((K, N), dtype=dtype, device=DEVICE)
    out = torch.empty((M, N), dtype=dtype, device=DEVICE)

    # Concat for triton and reference (they take w as (K, 2*N))
    w = torch.cat([w_gate, w_up], dim=1)

    FN_MAP = {
        "cutedsl": lambda: cutedsl_fn(x, w_gate, w_up, out),
        "triton": lambda: triton_fn(x, w, out),
        "reference": lambda: reference_fn(x, w, out),
    }
    return run_benchmark(FN_MAP[provider])


if __name__ == "__main__":
    warmup()
    benchmark.run(print_data=True)
