# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 seven-CTA cluster AttnRes (``kimi_k31/sm103/k3/attn_res``, ``PreparedAttnRes``
with tensor input) against an FP64 reference of the same operation:

    new    = bf16(prefix + delta)                       (FP32 add, BF16 round; new = delta without has_delta)
    W      = bf16(score_norm.weight * score_proj.weight)
    logit  = <x, W> * rsqrt(|x|^2 / 7168 + eps)          for x in saved blocks 0..nb-1 and new
    final  = softmax(logits) . (blocks, new)
    output = final * rsqrt(|final|^2 / 7168 + out_eps) * out_norm.weight

The output RMS statistic |final|^2 comes from the quadratic identity over cluster sums,
so the output is not bitwise with an elementwise square; it is gated against the FP64
reference. Needs one SM100-family GPU; skips elsewhere.

Gates:
- output, compared with the previous kernel (which squared the FP32 mixture elementwise
  in a second cluster exchange), per case on the same seeded inputs: max error in BF16 ulp
  of the reference element and relative RMS error ||out - ref|| / ||ref|| no larger than
  that kernel's (``PREVIOUS``, measured by this file on that kernel on GB300; slack = half
  the last printed digit). That kernel itself reaches up to 4.6 ulp on near-cancelling
  mixture elements, so the bound is relative to it, not an absolute ulp count. Also
  relative RMS <= 3e-3 (BF16 output rounding alone is ~1-2e-3). The error in ulp of the
  element's summed-term magnitude is printed for diagnosis.
- updated prefix row and the written saved block: BITWISE equal to bf16(prefix + delta).
- two launches on the same inputs: BITWISE equal outputs.
Cases: saved blocks nb in 0, 1, 2, 5, 8 (8 fills the 16-value pre exchange), 1, 7 and 33
tokens, with and without delta, with and without a block write, and a cancellation case in
which new points against the mixture (|final|^2 far below the identity's terms).
"""

import pytest
import torch

H = 7168
EPS, OUT_EPS = 1e-6, 1e-6
# (nb, tokens, has_delta, write, cancel) -> (max ulp, relative RMS) of the previous kernel
# (elementwise square in a second exchange) on this file's inputs, GB300, 1 GPU.
PREVIOUS = {
    (0, 1, True, -1, False): (0.500, 1.503e-03),
    (1, 1, True, -1, False): (0.500, 1.822e-03),
    (2, 1, True, -1, False): (0.500, 2.023e-03),
    (5, 1, True, -1, False): (0.500, 1.500e-03),
    (8, 1, True, -1, False): (0.843, 1.821e-03),
    (0, 7, True, -1, False): (0.500, 1.639e-03),
    (1, 7, True, -1, False): (0.526, 1.602e-03),
    (2, 7, True, -1, False): (4.566, 1.533e-03),
    (5, 7, True, -1, False): (0.520, 1.858e-03),
    (8, 7, True, -1, False): (1.210, 1.663e-03),
    (0, 33, True, -1, False): (0.500, 1.660e-03),
    (1, 33, True, -1, False): (2.206, 1.581e-03),
    (2, 33, True, -1, False): (1.158, 1.666e-03),
    (5, 33, True, -1, False): (1.593, 1.732e-03),
    (8, 33, True, -1, False): (2.633, 1.661e-03),
    (0, 7, True, 0, False): (0.500, 1.499e-03),
    (2, 7, True, 2, False): (0.618, 1.559e-03),
    (5, 7, True, 5, False): (1.141, 1.785e-03),
    (0, 7, False, 0, False): (0.500, 1.698e-03),
    (2, 7, False, 2, False): (0.500, 1.525e-03),
    (5, 7, False, 5, False): (0.516, 1.695e-03),
    (1, 7, True, -1, True): (0.500, 1.817e-03),
    (5, 7, True, -1, True): (2.108, 1.720e-03),
}
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU (thread-block clusters)",
)


def gen(seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


def rows(shape, g, scale):
    """Hidden-state-like rows: Gaussian with a few large-magnitude columns."""
    x = torch.randn(*shape, H, device="cuda", generator=g) * scale
    outliers = torch.randint(0, H, (16,), device="cuda", generator=g)
    x[..., outliers] *= 30
    return x.bfloat16()


def reference(prefix, delta, has_delta, blocks, nb, norm_w, query_w, out_w):
    """FP64 AttnRes; returns (output, new BF16 prefix, |final|^2 identity-term ratio)."""
    new = (prefix.float() + delta.float()).bfloat16() if has_delta else delta
    weight = (norm_w.float() * query_w.float()).bfloat16().double()
    srcs = torch.cat([blocks[:, :nb].double(), new.double()[:, None]], dim=1)
    rstd = torch.rsqrt(srcs.pow(2).sum(-1) / H + EPS)
    probs = torch.softmax((srcs * weight).sum(-1) * rstd, dim=-1)
    final = (probs[..., None] * srcs).sum(1)
    norm_sq = final.pow(2).sum(-1)
    scale = torch.rsqrt(norm_sq / H + OUT_EPS)[:, None] * out_w.double()
    out = final * scale
    # Per element, the magnitude of the summed terms: an element of the mixture that
    # nearly cancels has an FP32 accumulation error of a few ulp of itself, but not of this.
    magnitude = (probs[..., None] * srcs).abs().sum(1) * scale.abs()
    mixture = (probs[:, :nb, None] * srcs[:, :nb]).sum(1)
    tail = probs[:, nb, None] * srcs[:, nb]
    terms = (
        mixture.pow(2).sum(-1)
        + 2 * (mixture * tail).sum(-1).abs()
        + tail.pow(2).sum(-1)
    )
    return out, magnitude, new, (terms / norm_sq.clamp_min(1e-300)).max().item()


def bf16_ulp(x):
    """The BF16 ulp of each value's binade (7 explicit mantissa bits)."""
    exp = torch.floor(torch.log2(x.abs().clamp_min(1e-30)))
    return torch.pow(2.0, exp - 7)


def run_case(nb, tokens, has_delta, write, *, seed, cancel=False):
    from sgl_nvidia_mega.kimi_k31.sm103.k3.attn_res.prepared import PreparedAttnRes

    g = gen(seed)
    norm_w = (1 + 0.2 * torch.randn(H, device="cuda", generator=g)).bfloat16()
    query_w = (0.05 * torch.randn(H, device="cuda", generator=g)).bfloat16()
    out_w = (1 + 0.2 * torch.randn(H, device="cuda", generator=g)).bfloat16()
    slots = max(nb, write + 1, 1)
    blocks = rows((tokens, slots), g, 1.0)
    prefix = rows((tokens,), g, 2.0)
    delta = rows((tokens,), g, 0.5)
    if cancel:
        # new ~ -(mean of the saved blocks): the mixture and new nearly cancel.
        target = -blocks[:, :nb].float().mean(1)
        noise = 1e-3 * torch.randn(tokens, H, device="cuda", generator=g)
        prefix = (target + noise).bfloat16()
        delta = torch.zeros_like(prefix)

    kernel = PreparedAttnRes(
        (norm_w, query_w, out_w), (nb, has_delta, write, False), (EPS, OUT_EPS), 0
    )
    ref_out, magnitude, ref_new, ratio = reference(
        prefix, delta, has_delta, blocks, nb, norm_w, query_w, out_w
    )

    outs = []
    for _ in range(2):
        p, b = prefix.clone(), blocks.clone()
        out = torch.full_like(prefix, float("nan"))
        kernel.run(delta, p, b, out)
        torch.cuda.synchronize()
        outs.append((out, p, b))
    out, p, b = outs[0]

    assert torch.equal(outs[0][0].view(torch.int16), outs[1][0].view(torch.int16)), (
        "not deterministic"
    )
    assert torch.equal(p.view(torch.int16), ref_new.view(torch.int16)), "prefix row"
    if write >= 0:
        assert torch.equal(b[:, write].view(torch.int16), ref_new.view(torch.int16)), (
            "written block"
        )
    others = [s for s in range(slots) if s != write]
    assert torch.equal(b[:, others], blocks[:, others]), "other blocks changed"

    err = (out.double() - ref_out).abs()
    ulps = (err / bf16_ulp(ref_out)).max().item()
    term_ulps = (err / bf16_ulp(magnitude)).max().item()
    rel = (err.norm() / ref_out.norm()).item()
    print(
        f"nb={nb} tokens={tokens} delta={has_delta} write={write} cancel={cancel}: "
        f"max {ulps:.3f} ulp (of the terms {term_ulps:.3f}), rel rms {rel:.3e}, identity terms / |final|^2 {ratio:.1f}"
    )
    assert torch.isfinite(out).all()
    prev_ulps, prev_rel = PREVIOUS[(nb, tokens, has_delta, write, cancel)]
    assert ulps <= prev_ulps + 5e-4, f"{ulps} ulp > {prev_ulps} of the previous kernel"
    assert rel <= prev_rel + 5e-7, (
        f"relative RMS {rel} > {prev_rel} of the previous kernel"
    )
    assert rel <= 3e-3, f"relative RMS error {rel}"


@needs_gpu
@pytest.mark.parametrize("nb", [0, 1, 2, 5, 8])
@pytest.mark.parametrize("tokens", [1, 7, 33])
def test_attn_res(nb, tokens):
    run_case(nb, tokens, True, -1, seed=100 * nb + tokens)


@needs_gpu
@pytest.mark.parametrize("nb", [0, 2, 5])
@pytest.mark.parametrize("has_delta", [True, False])
def test_attn_res_write(nb, has_delta):
    run_case(nb, 7, has_delta, nb, seed=1000 + nb)


@needs_gpu
@pytest.mark.parametrize("nb", [1, 5])
def test_attn_res_cancellation(nb):
    run_case(nb, 7, True, -1, seed=2000 + nb, cancel=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
