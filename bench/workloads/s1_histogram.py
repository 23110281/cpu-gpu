"""S1 — Histogram of N samples into B bins   (synchronization-bound; ISCA'10 kernel 13)

Equal work: exact integer counts per bin for the same N samples on both devices.
Libraries (config key `lib`):
  histc    : torch.histc on float samples k+0.5 (CPU: per-thread private histograms +
             reduction, i.e. the paper's privatisation; CUDA: shared-memory/global atomics).
             histc counts in the float output dtype (inexact above 2^24), so it is applied
             to exact chunks of 2^24 samples whose counts are summed in int64 -- exact at
             every N; the per-chunk merge is part of the measured work (B adds per chunk).
             Measured on EPYC 7402P: histc scales 17x on 24 cores, bincount only 1.5x.
  bincount : torch.bincount on int samples (CUDA: atomics; CPU ATen kernel)
Inputs: uniform over bins, or Zipf(s=1.1) over bins (skew -> atomic contention on GPU,
load imbalance on CPU). Bins 256 / 4096 / 65536 (privatised copies stop fitting in L1/L2
or GPU shared memory as B grows).
Validation: exact counts vs numpy.bincount.  Metric: Msamples/s.
Sync ablation (methodology / plan Part C) is a separate variant added with the GPU kernels.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from ..core import Ctx, Unsupported, Workload
from ..validate import exact
from . import _common as C

SAMPLES = [1 << 24, 1 << 27, 1 << 30]
HISTC_CHUNK = 1 << 24            # every per-chunk float32 count is exact (<= 2^24)
BINS = [256, 4096, 65536]

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

template <int BINS>
__global__ void hist_smem_kernel(const int32_t* __restrict__ x, int64_t n, int64_t* __restrict__ out) {
  __shared__ unsigned int sh[BINS];
  for (int i = threadIdx.x; i < BINS; i += blockDim.x) sh[i] = 0;
  __syncthreads();
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t n4 = n >> 2;
  const int4* x4 = (const int4*)x;
  for (int64_t i = tid; i < n4; i += stride) {
    int4 v = __ldg(x4 + i);
    atomicAdd(&sh[v.x], 1U);
    atomicAdd(&sh[v.y], 1U);
    atomicAdd(&sh[v.z], 1U);
    atomicAdd(&sh[v.w], 1U);
  }
  for (int64_t i = (n4 << 2) + tid; i < n; i += stride) {
    atomicAdd(&sh[x[i]], 1U);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < BINS; i += blockDim.x) {
    unsigned int c = sh[i];
    if (c) atomicAdd((unsigned long long*)&out[i], (unsigned long long)c);
  }
}

__global__ void hist_global_kernel(const int32_t* __restrict__ x, int64_t n, int64_t* __restrict__ out) {
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t n4 = n >> 2;
  const int4* x4 = (const int4*)x;
  for (int64_t i = tid; i < n4; i += stride) {
    int4 v = __ldg(x4 + i);
    atomicAdd((unsigned long long*)&out[v.x], 1ULL);
    atomicAdd((unsigned long long*)&out[v.y], 1ULL);
    atomicAdd((unsigned long long*)&out[v.z], 1ULL);
    atomicAdd((unsigned long long*)&out[v.w], 1ULL);
  }
  for (int64_t i = (n4 << 2) + tid; i < n; i += stride) {
    atomicAdd((unsigned long long*)&out[x[i]], 1ULL);
  }
}

void hist_native_cuda(torch::Tensor x, torch::Tensor out, int64_t bins, int64_t grid) {
  out.zero_();
  auto st = at::cuda::getCurrentCUDAStream();
  const int64_t n = x.numel();
  if (bins == 256) hist_smem_kernel<256><<<(int)grid, 256, 0, st>>>(x.data_ptr<int32_t>(), n, out.data_ptr<int64_t>());
  else if (bins == 4096) hist_smem_kernel<4096><<<(int)grid, 256, 0, st>>>(x.data_ptr<int32_t>(), n, out.data_ptr<int64_t>());
  else hist_global_kernel<<<(int)grid, 256, 0, st>>>(x.data_ptr<int32_t>(), n, out.data_ptr<int64_t>());
}
"""


@lru_cache(maxsize=1)
def _cuda_ext():
    from torch.utils.cpp_extension import load_inline
    from ._cpusort import _ensure_ninja_on_path
    _ensure_ninja_on_path()
    try:
        return load_inline(name="bench_hist_cuda_v1", cpp_sources=C.cuda_declarations(_CUDA_SRC, ["hist_native_cuda"]),
                           cuda_sources=_CUDA_SRC, functions=["hist_native_cuda"], extra_cuda_cflags=["-O3"], verbose=False)
    except Exception as e:
        raise Unsupported(f"hist CUDA extension build failed: {C.build_error_summary(e)}") from e


class Histogram(Workload):
    id, name, bound, field_ = "S1", "histogram", "S", "Image / analytics"

    def configs(self, device_class=None):
        libs = ("histc", "bincount") if device_class == "cpu" else ("histc", "bincount", "native")
        return [{"precision": "fp32" if lib == "histc" else "int32", "variant": "base",
                 "n": n, "bins": bn, "dist": d, "lib": lib}
                for lib in libs for d in ("uniform", "zipf") for bn in BINS for n in SAMPLES]

    def working_set_bytes(self, p):
        return 4 * p["n"] + 8 * p["bins"]

    def work(self, p):
        return {"flops": 0.0, "bytes": 4.0 * p["n"], "metric_name": "Msamples/s",
                "metric_units_per_call": p["n"] / 1e6}

    def library(self, ctx):
        from ._common import library_tag
        return library_tag(ctx, "histogram")

    def _library_for(self, p, ctx):
        from ._common import library_tag
        return library_tag(ctx, p["lib"])

    def setup(self, p, ctx: Ctx):
        n, b = p["n"], p["bins"]
        if p["dist"] == "uniform":
            idx = torch.randint(0, b, (n,), generator=ctx.generator(1), dtype=torch.int32, device=ctx.device)
        else:   # Zipf(1.1) over bins via inverse CDF (setup only)
            w = 1.0 / torch.arange(1, b + 1, dtype=torch.float64, device=ctx.device) ** 1.1
            cdf = torch.cumsum(w / w.sum(), 0).to(torch.float32)
            cdf[-1] = 1.0
            u = torch.rand(n, generator=ctx.generator(1), device=ctx.device)
            idx = torch.searchsorted(cdf, u, out_int32=True).clamp_(max=b - 1)
        if p["lib"] == "histc":
            x = idx.to(torch.float32).add_(0.5)
            out = torch.zeros(b, dtype=torch.int64, device=ctx.device)
            part = torch.empty(b, dtype=torch.float32, device=ctx.device)
            chunks = [x[i:i + HISTC_CHUNK] for i in range(0, n, HISTC_CHUNK)]

            def fn():
                out.zero_()
                for ch in chunks:
                    torch.histc(ch, bins=b, min=0.0, max=float(b), out=part)
                    out.add_(part.to(torch.int64))
        elif p["lib"] == "native":
            if ctx.device_class != "gpu":
                raise Unsupported("native histogram is GPU-only")
            x = idx
            out = torch.zeros(b, dtype=torch.int64, device=ctx.device)
            ext = _cuda_ext()
            grid = torch.cuda.get_device_properties(ctx.gpu_index).multi_processor_count * 16
            fn = lambda: ext.hist_native_cuda(x, out, b, grid)  # noqa: E731
        else:
            x = idx
            out = None
            fn = lambda: torch.bincount(x, minlength=b)  # noqa: E731  (no out= in ATen)
        return {"x": x, "idx": idx, "fn": fn, "out": out, "bins": b}

    def call(self, s):
        r = s["fn"]()
        if s["out"] is None:
            s["last"] = r

    def validate(self, s, ctx):
        self.call(s)
        got = (s["out"] if s["out"] is not None else s["last"]).cpu().numpy().astype(np.int64)
        ref = np.bincount(s["idx"].cpu().numpy(), minlength=s["bins"])
        mism = int(np.count_nonzero(got != ref))
        return exact(mism == 0 and got.sum() == s["idx"].numel(), mism)

    def transfers(self, s):
        return [s["x"]], [s["out"] if s["out"] is not None else s.get("last")]


WORKLOAD = Histogram()
