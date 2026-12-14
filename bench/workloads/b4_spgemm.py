"""B4 — SpGEMM  C <- A A, CSR x CSR -> CSR, fp32   (bandwidth / irregular; dynamic sparse output)

Equal work: the full sparse product C (structure + values) materialised as a CSR tensor,
same inputs on both devices.
Library: torch.sparse.mm(csr, csr) -> MKL sparse (x86 CPU) / cuSPARSE SpGEMM (GPU).
The symbolic (structure) phase and the output allocation are part of every call in both
libraries (no separable API through torch) — documented, identical on both sides.
Validation: SciPy fp64 A @ A; nnz must match and the normwise value error is bounded by the
longest inner product.
Work model: FLOPs = 2 * (number of scalar multiplies) = 2 * sum_{(i,k) in A} nnz(A[k,:])
(exact, computed from the structure); compulsory bytes = A read twice + C written.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import torch

from ..core import Ctx, Unsupported, Workload
from ..validate import Check, tol_reduction
from . import _common as C
from . import _sparse

_CUSPARSE_SPGEMM_SRC = r"""
#include <torch/extension.h>
#include <cusparse.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

static cusparseHandle_t get_cusparse_handle() {
  static cusparseHandle_t h = nullptr;
  if (!h) cusparseCreate(&h);
  cusparseSetStream(h, at::cuda::getCurrentCUDAStream());
  return h;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> spgemm_csr_i32(
    torch::Tensor crow, torch::Tensor col, torch::Tensor val, int64_t n) {
  auto h = get_cusparse_handle();
  int64_t nnz = val.size(0);
  cusparseSpMatDescr_t matA, matC;
  cusparseCreateCsr(&matA, n, n, nnz,
                    crow.data_ptr<int32_t>(), col.data_ptr<int32_t>(), val.data_ptr<float>(),
                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
  cusparseCreateCsr(&matC, n, n, 0, nullptr, nullptr, nullptr,
                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
  cusparseSpGEMMDescr_t desc;
  cusparseSpGEMM_createDescr(&desc);
  float alpha = 1.0f, beta = 0.0f;
  size_t bsz1 = 0, bsz2 = 0;
  cusparseSpGEMM_workEstimation(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha, matA, matA, &beta, matC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &bsz1, nullptr);
  auto buf1 = torch::empty({(int64_t)std::max<size_t>(bsz1, 1)}, crow.options().dtype(torch::kUInt8));
  cusparseSpGEMM_workEstimation(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha, matA, matA, &beta, matC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &bsz1, buf1.data_ptr<uint8_t>());
  cusparseSpGEMM_compute(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &alpha, matA, matA, &beta, matC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &bsz2, nullptr);
  auto buf2 = torch::empty({(int64_t)std::max<size_t>(bsz2, 1)}, crow.options().dtype(torch::kUInt8));
  cusparseSpGEMM_compute(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &alpha, matA, matA, &beta, matC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &bsz2, buf2.data_ptr<uint8_t>());
  int64_t rowsC, colsC, nnzC;
  cusparseSpMatGetSize(matC, &rowsC, &colsC, &nnzC);
  auto crowC = torch::empty({n + 1}, crow.options());
  auto colC = torch::empty({nnzC}, col.options());
  auto valC = torch::empty({nnzC}, val.options());
  cusparseCsrSetPointers(matC, crowC.data_ptr<int32_t>(), colC.data_ptr<int32_t>(), valC.data_ptr<float>());
  cusparseSpGEMM_copy(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                      &alpha, matA, matA, &beta, matC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc);
  cusparseSpGEMM_destroyDescr(desc);
  cusparseDestroySpMat(matA);
  cusparseDestroySpMat(matC);
  return {crowC, colC, valC};
}
"""


@lru_cache(maxsize=1)
def _cusparse_ext():
    from torch.utils.cpp_extension import load_inline
    from ._cpusort import _ensure_ninja_on_path
    _ensure_ninja_on_path()
    try:
        return load_inline(
            name="bench_spgemm_cusparse_i32_v2",
            cpp_sources=_CUSPARSE_SPGEMM_SRC,
            functions=["spgemm_csr_i32"],
            with_cuda=True,
            extra_include_paths=["/usr/local/cuda/include"],
            extra_ldflags=["-L/usr/local/cuda/lib64", "-lcusparse"],
            verbose=False,
        )
    except Exception as e:
        raise Unsupported(f"cusparse spgemm i32 build failed: {C.build_error_summary(e)}") from e

MATRICES = [("poisson3d", 32), ("poisson3d", 64), ("poisson3d", 128),
            ("powerlaw", 1 << 14), ("powerlaw", 1 << 16), ("powerlaw", 1 << 18)]


def _csr_bytes(nnz, rows):
    return nnz * 8 + (rows + 1) * 8


class SpGEMM(Workload):
    id, name, bound, field_ = "B4", "spgemm", "B", "Graph / sparse"

    def configs(self, device_class=None):
        return [{"precision": "fp32", "variant": "base", "matrix": m, "size": s} for m, s in MATRICES]

    def working_set_bytes(self, p):
        rows = p["size"] ** 3 if p["matrix"] == "poisson3d" else p["size"]
        return 40 * 16 * rows          # estimate (A + C); exact value set in setup()

    def work(self, p):
        return {"flops": float("nan"), "bytes": float("nan"), "metric_name": "GFLOP/s",
                "metric_units_per_call": float("nan")}

    def library(self, ctx):
        return C.library_tag(ctx, "spgemm/" + (C.cpu_backend("sparse") if ctx.device_class == "cpu" else "cuSPARSE"))

    def setup(self, p, ctx: Ctx):
        a = _sparse.build(p["matrix"], p["size"])
        idx_dt = torch.int32 if ctx.device_class == "gpu" else torch.int64
        A = _sparse.to_torch(a, torch.float32, ctx.device, idx_dt)
        rowlen = np.diff(a.indptr)
        mults = int(rowlen[a.indices].sum())
        ref = (a @ a).tocsr()
        ref.sort_indices()
        b = 2 * _csr_bytes(a.nnz, a.shape[0]) + _csr_bytes(ref.nnz, ref.shape[0])
        work = {"flops": 2.0 * mults, "bytes": float(b), "metric_name": "GFLOP/s",
                "metric_units_per_call": 2.0 * mults / 1e9, "working_set_bytes": b,
                "nnz_a": a.nnz, "nnz_c": ref.nnz}
        max_inner = int(rowlen.max())
        fn = (_cusparse_ext().spgemm_csr_i32 if ctx.device_class == "gpu" else None)
        return {"A": A, "ref": ref, "work": work, "max_inner": max_inner, "C": None, "fn": fn}

    def call(self, s):
        if s["fn"] is not None:
            A = s["A"]
            s["C"] = s["fn"](A.crow_indices(), A.col_indices(), A.values(), A.shape[0])
        else:
            s["C"] = torch.sparse.mm(s["A"], s["A"])

    def validate(self, s, ctx):
        self.call(s)
        if isinstance(s["C"], tuple):
            crow, col, val = s["C"]
            got = sp.csr_matrix((val.double().cpu().numpy(), col.cpu().numpy(), crow.cpu().numpy()),
                                shape=tuple(s["A"].shape))
        else:
            Ct = s["C"].to("cpu")
            got = sp.csr_matrix((Ct.values().double().numpy(), Ct.col_indices().numpy(), Ct.crow_indices().numpy()),
                                shape=tuple(Ct.shape))
        got.sum_duplicates()
        got.sort_indices()
        ref = s.pop("ref")
        tol = tol_reduction(torch.float32, s["max_inner"])
        if got.nnz != ref.nnz:
            return Check(float(abs(got.nnz - ref.nnz)), 0.0, False, "nnz+normwise")
        err = float(sp.linalg.norm(got - ref) / sp.linalg.norm(ref))
        return Check(err, tol, bool(err <= tol), "nnz+normwise")

    def transfers(self, s):
        A = s["A"]
        return [A.crow_indices(), A.col_indices(), A.values()], []


WORKLOAD = SpGEMM()
