"""Directed bit-exact regression for the Kunpeng vendor softplus.

The generic accuracy suite (test_unary_pointwise_ops) compares with
tolerances; that could not catch a signed-zero deviation on the
log1p/exp replica path (PR #315 review finding 6 -- exactly the class of
bug this file exists to pin).

Contract under test: the Kunpeng vendor softplus is BIT-IDENTICAL to the
ATen CPU vector kernel (torch.exp / torch.log1p / F.softplus), including
   * exp underflow (z <= -104 -> exp == +0.0 -> log1p(+0.0) == +0.0),
   * overflow / large finite (1e38 / 1e39 / inf),
   * NaN propagation,
   * signed zero (log1p(-0.0) == -0.0, C99 semantics).
"""

import platform

import pytest
import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime.backend._kunpeng.ops.softplus import (
    sleef_u10_expf,
    sleef_u10_log1pf,
)

pytestmark = pytest.mark.skipif(
    platform.machine() != "aarch64" or flag_gems.vendor_name != "kunpeng",
    reason="Kunpeng vendor bit-exact kernel",
)

# Boundary grid: underflow, threshold edges, overflow, inf, nan, zeros.
GRID = [
    -200.0, -150.0, -104.5, -104.0, -103.9, -88.0, -1.0, -0.0, 0.0,
    1e-7, 1.0, 20.0, 20.0001, 88.0, 100.0, 100.5, 1e38, 1e39,
    float("inf"), float("nan"),
]
N = 32  # power of two for tl.arange; grid is padded with a benign value


@triton.jit
def _expf_log1pf_k(X, E, L, n: tl.constexpr):
    off = tl.arange(0, n)
    d = tl.load(X + off)
    e = sleef_u10_expf(d)
    tl.store(E + off, e)
    tl.store(L + off, sleef_u10_log1pf(e))


@triton.jit
def _log1pf_k(X, Y, n: tl.constexpr):
    off = tl.arange(0, n)
    d = tl.load(X + off)
    tl.store(Y + off, sleef_u10_log1pf(d))


def _assert_bit_exact(out, ref):
    """Bit equality, NaN-aware (payloads may differ across math libs)."""
    assert out.dtype == ref.dtype
    sbits = 16 if out.dtype == torch.bfloat16 else 32
    ob = out.reshape(-1).view(torch.int16 if sbits == 16 else torch.int32)
    rb = ref.reshape(-1).view(torch.int16 if sbits == 16 else torch.int32)
    for o, r, ov, rv in zip(ob.tolist(), rb.tolist(),
                            out.reshape(-1).tolist(), ref.reshape(-1).tolist()):
        if ov != ov:  # NaN lane: both must be NaN
            assert rv != rv, f"expected NaN, got {rv!r}"
        else:
            assert o == r, f"bit mismatch: got {o:#x} ({ov!r}), want {r:#x} ({rv!r})"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_softplus_bitexact_boundary(dtype):
    pad = [1.0] * (N - len(GRID))
    x = torch.tensor(GRID + pad, dtype=dtype)
    ref = torch.nn.functional.softplus(x, 1.0, 20.0)
    out = flag_gems.softplus(x, 1.0, 20.0)
    _assert_bit_exact(out, ref)


def test_sleef_expf_log1pf_bitexact():
    pad = [1.0] * (N - len(GRID))
    x = torch.tensor(GRID + pad, dtype=torch.float32)
    e = torch.empty_like(x)
    l = torch.empty_like(x)
    _expf_log1pf_k[(1,)](x, e, l, n=N)

    _assert_bit_exact(e, torch.exp(x))
    _assert_bit_exact(l, torch.log1p(torch.exp(x)))


def test_log1pf_signed_zero():
    """log1p(-0.0) must be -0.0 (C99/SLEEF), not the +0.0 a literal
    replacement value produced before PR #315 review finding 1."""
    x = torch.tensor([0.0, -0.0], dtype=torch.float32)
    y = torch.empty_like(x)
    _log1pf_k[(1,)](x, y, n=2)

    assert y.view(torch.int32)[0].item() == 0
    assert y.view(torch.int32)[1].item() == -0x80000000  # -0.0, sign preserved
