import logging

import triton
import triton.language as tl
import triton.language.math as tlm

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

# SLEEF u10 constants (third_party/sleef/src/common/misc.h).  The kernels
# below replicate SLEEF's u10 expf/log1pf (sleefsimdsp.c xexpf/xlog1pf,
# aarch64 CONFIG=1 + ENABLE_FMA_SP branch) bit-for-bit, so results match
# the ATen CPU vectorized kernels (torch.exp / torch.log1p) exactly.
R_LN2F = tl.constexpr(1.442695040888963407359924681001892137426645954152985934135449406931)
L2UF = tl.constexpr(0.693145751953125)
L2LF = tl.constexpr(1.428606765330187045e-06)


@triton.jit
def sleef_u10_expf(d):
    """Replica of SLEEF u10 expf.  d is fp32; rintf uses the magic-number
    trick (|x| < 2^22, round-to-nearest-even)."""
    qf = (d * R_LN2F + 12582912.0) - 12582912.0
    q = qf.to(tl.int32)
    s = tlm.fma(qf, -L2UF, d)
    s = tlm.fma(qf, -L2LF, s)
    u = 0.000198527617612853646278381
    u = tlm.fma(u, s, 0.00139304355252534151077271)
    u = tlm.fma(u, s, 0.00833336077630519866943359)
    u = tlm.fma(u, s, 0.0416664853692054748535156)
    u = tlm.fma(u, s, 0.166666671633720397949219)
    u = tlm.fma(u, s, 0.5)
    u = 1.0 + tlm.fma(s * s, u, s)
    # vldexp2: d * 2^(e>>1) * 2^(e-(e>>1)), with pow2i = bitcast((q+127)<<23)
    q1 = q >> 1
    p1 = ((q1 + 127) << 23).to(tl.float32, bitcast=True)
    p2 = ((q - q1 + 127) << 23).to(tl.float32, bitcast=True)
    u = u * p1 * p2
    u = tl.where(d < -104.0, 0.0, u)
    u = tl.where(d > 100.0, float("inf"), u)
    return u


@triton.jit
def sleef_u10_log1pf(d):
    """Replica of SLEEF u10 log1pf (ENABLE_FMA_SP branch).  The double-float
    (df) arithmetic must keep its nested fusion: no extra rounding step may
    be introduced between the fused stages."""
    dp1 = d + 1.0
    o = dp1 < 1.17549435e-38  # SLEEF_FLT_MIN
    dp1s = tl.where(o, dp1 * 1.8446744073709552e19, dp1)
    # vilogb2k(dp1s * (1/0.75f))
    q = ((dp1s * (1.0 / 0.75)).to(tl.int32, bitcast=True) >> 23) & 0xFF
    e = q - 0x7F
    # vldexp3(1, -e) = bitcast(bits(1.0f) + ((-e)<<23))
    t = (0x3F800000 + ((-e) << 23)).to(tl.float32, bitcast=True)
    m = tlm.fma(d, t, t - 1.0)
    e = tl.where(o, e - 64, e)
    ef = e.to(tl.float32)
    # dfmul_vf2_vf2_vf((ln2hi, ln2lo), ef): the vfmapn residual must be a
    # fused fma
    sx = 0.69314718246459960938 * ef
    slo = tlm.fma(-1.904654323148236017e-09, ef,
                  tlm.fma(0.69314718246459960938, ef, -sx))
    # dfdiv_vf2_vf2_vf2((m, 0), dfadd_vf2_vf_vf(2, m)), ENABLE_FMA_SP
    s2 = 2.0 + m
    y2 = (2.0 - s2) + m
    trec = 1.0 / s2  # vrec = IEEE 1/x
    s3 = m * trec
    u3 = tlm.fma(trec, m, -s3)  # vfmapn(t, n.x, s3)
    v3 = tlm.fma(-y2, trec, tlm.fma(-s2, trec, 1.0))  # vfmanp, keep nested
    x_y = tlm.fma(s3, v3, tlm.fma(0.0, trec, u3))  # n.y = 0
    x2 = s3 * s3
    tp = 0.3027294874
    tp = tlm.fma(tp, x2, 0.3996108174)
    tp = tlm.fma(tp, x2, 0.6666694880)
    prod = x2 * s3 * tp
    ydx = 2.0 * s3
    ydy = 2.0 * x_y
    sa = sx + ydx
    sy = ((sx - sa) + ydx) + slo + ydy  # dfadd_vf2_vf2_vf2
    sb = sa + prod
    sby = ((sa - sb) + prod) + sy  # dfadd_vf2_vf2_vf
    r = sb + sby
    # For finite d > 1e38 the result must NOT collapse to Inf -- log1p(d) is
    # finite there (log1p(1.65e38) ~= 88.0, i.e. ln(1.65) + 38*ln(10)), and
    # log1p(d) - log(d) = 1/d < 1e-38 is
    # far below fp32 precision, so log(d) is the correctly rounded result.
    # This also covers d == +Inf (log(+Inf) == +Inf).  NaN comparisons are
    # false, so NaN keeps propagating through the branches below.
    # Note: tl.log here is an implementation of log, not the ATen log1p
    # itself -- agreement with ATen for large-finite inputs is established by
    # the directed regression test, not inferred from the error bound alone.
    r = tl.where(d > 1e38, tl.log(d), r)
    r = tl.where(d < -1.0, float("nan"), r)
    r = tl.where(d == -1.0, float("-inf"), r)
    # Signed-zero fidelity (C99 log1p(±0) = ±0, SLEEF u10 semantics).
    # NOTE: the replacement must be `d`, NOT a literal -0.0.  On the
    # triton CPU backend a floating-point literal -0.0 is canonicalized
    # to +0.0 at constant creation, so `tl.where(d == -0.0, -0.0, r)`
    # degenerates into "return +0.0 for either signed zero" -- and since
    # the comparison constant is canonicalized the same way, the branch
    # fires for BOTH zeros.  Returning `d` preserves the input sign and
    # matches ATen bit-for-bit (verified in tests/test_softplus_bitexact.py;
    # PR #315 review finding 1).  softplus itself only ever feeds +0.0
    # here (expf >= +0.0), so its bit-exact contract held either way.
    r = tl.where(d == -0.0, d, r)
    return r


@pointwise_dynamic(is_tensor=[True, False, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def softplus_forward(x, beta, threshold):
    x_fp = x.to(tl.float32)
    z = x_fp * beta  # ATen opmath: fp32 multiply
    # ATen formula: z > threshold ? x : log1p(exp(z)) / beta (fp32 all the way)
    e = sleef_u10_expf(z)
    l1p = sleef_u10_log1pf(e)
    y = l1p / beta
    out = tl.where(z > threshold, x_fp, y)
    return out.to(x.dtype)


def softplus(self, beta=1.0, threshold=20.0):
    logger.debug("GEMS SOFTPLUS FORWARD")
    output = softplus_forward(self, beta, threshold)
    return output
