"""Validate MixFusion layout semantics against independent CPU references.

Run from vLLM-Omni f56cd7103dfbded4c39e1ffb5404b484fed376fa:
  PYTHONPATH=. python layout_probe.py --output layout-results.json

The attention kernel below is a float64 SDPA reference, NOT FlashAttention.
This tests production packing code, not CUDA kernel accuracy or performance.
"""

import argparse
import inspect
import itertools
import json
import math
import platform
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.mixfusion.chunked import ChunkedJointAdapter, _build_plan
from vllm_omni.diffusion.mixfusion.execution_plan import (
    expand_per_chunk,
    reassemble_chunk_rows,
)
from vllm_omni.diffusion.mixfusion.packed_attention import (
    run_mixfusion_packed_attention,
)
from vllm_omni.diffusion.mixfusion.plan import MixFusionRoot
from vllm_omni.diffusion.mixfusion.scheduling import (
    MixFusionRequestInfo,
    fits_chunk_budget,
)


def attention(q, k, v, mask=None):
    return F.scaled_dot_product_attention(
        q.transpose(-3, -2),
        k.transpose(-3, -2),
        v.transpose(-3, -2),
        attn_mask=mask,
    ).transpose(-3, -2)


class ReferenceAttention:
    """Exercise real packing routes with explicit independent SDPA sequences."""

    def __init__(self, masked):
        self.masked = masked
        self.calls = []

    def supports_multi_doc_packed_varlen(self):
        return not self.masked

    def effective_attention(self):
        return self, self, None

    def supports_attention_mask(self, spec):
        return self.masked

    def forward_packed(self, q, k, v, *, cu_seqlens, max_seqlen):
        cuts = cu_seqlens.tolist()
        self.calls.append(
            {
                "route": "segmented_reference",
                "lengths": [b - a for a, b in zip(cuts, cuts[1:])],
            }
        )
        return torch.cat(
            [attention(q[a:b], k[a:b], v[a:b]) for a, b in zip(cuts, cuts[1:])]
        )

    def forward(self, q, k, v, metadata):
        self.calls.append(
            {
                "route": "masked_dense",
                "shape": list(q.shape),
                "mask": metadata.attn_mask is not None,
            }
        )
        mask = (
            None if metadata.attn_mask is None else metadata.attn_mask[:, None, None, :]
        )
        return attention(q, k, v, mask)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(6711)
    lengths, texts, chunk, dim = [16, 12, 12], [3, 5, 2], 4, 8
    latents = [torch.randn(1, n, dim, dtype=torch.float64) for n in lengths]
    rows = latents
    plan = _build_plan(
        latents, rows, texts, 5, chunk_size=chunk, device=torch.device("cpu")
    )
    packed = torch.cat([x.reshape(-1, chunk, dim) for x in latents])
    scale, shift = (
        torch.randn(3, dim, dtype=torch.float64),
        torch.randn(3, dim, dtype=torch.float64),
    )
    actual = (
        F.layer_norm(packed, (dim,))
        * (1 + expand_per_chunk(scale, plan.chunk_to_request)[:, None])
        + expand_per_chunk(shift, plan.chunk_to_request)[:, None]
    )
    restored = reassemble_chunk_rows(
        actual, plan.request_chunk_ranges, plan.image_row_counts
    )
    expected = [
        F.layer_norm(x, (dim,)) * (1 + scale[i]) + shift[i]
        for i, x in enumerate(latents)
    ]
    conditioning_error = max(
        (a - b).abs().max().item() for a, b in zip(restored, expected)
    )
    assert conditioning_error < 1e-12
    try:
        torch.stack([x[0] for x in latents])
        raise AssertionError("unequal sequence stack unexpectedly succeeded")
    except RuntimeError:
        pass

    # 20 seeds; unequal image and text lengths exercise gather, mask and scatter.
    max_error, isolation_error, invalid_cross, invalid_local = 0.0, 0.0, [], []
    route_calls = None
    for seed in range(20):
        torch.manual_seed(seed)
        image_qkv = [
            torch.randn(10, chunk, 2, 4, dtype=torch.float64) for _ in range(3)
        ]
        text_qkv = [torch.randn(3, 5, 2, 4, dtype=torch.float64) for _ in range(3)]
        joint = [
            [
                torch.cat([t[i, : texts[i]], im[a:b].reshape(-1, 2, 4)])
                for t, im in zip(text_qkv, image_qkv)
            ]
            for i, (a, b) in enumerate(plan.request_chunk_ranges)
        ]
        expected = [attention(*qkv) for qkv in joint]
        metadata = AttentionMetadata(
            extra={
                "mixfusion_plan": plan,
                "mixfusion_streams": {"text": tuple(text_qkv)},
            }
        )
        for masked in (False, True):
            ref = ReferenceAttention(masked)
            out = run_mixfusion_packed_attention(ref, *image_qkv, metadata)
            for i, (a, b) in enumerate(plan.request_chunk_ranges):
                got = torch.cat(
                    [out["text"][i, : texts[i]], out["image"][a:b].reshape(-1, 2, 4)]
                )
                max_error = max(max_error, (got - expected[i]).abs().max().item())
                assert torch.count_nonzero(out["text"][i, texts[i] :]) == 0
            changed = [x.clone() for x in image_qkv]
            changed[2][4:] += 100  # Perturb only samples B and C.
            altered = run_mixfusion_packed_attention(ref, *changed, metadata)
            isolation_error = max(
                isolation_error,
                (altered["image"][:4] - out["image"][:4]).abs().max().item(),
            )
            if seed == 0 and masked:
                route_calls = ref.calls[:2]
        wrong = attention(*[torch.cat([j[k] for j in joint]) for k in range(3)])
        invalid_cross.append(
            (wrong[: texts[0] + lengths[0]] - expected[0]).abs().max().item()
        )
        local = torch.cat(
            [
                attention(
                    *[
                        torch.cat([t[0, : texts[0]], im[c]])
                        for t, im in zip(text_qkv, image_qkv)
                    ]
                )[texts[0] :]
                for c in range(4)
            ]
        )
        invalid_local.append((local - expected[0][texts[0] :]).abs().max().item())
    assert max_error < 1e-12 and isolation_error == 0
    assert min(invalid_cross) > 0.1 and min(invalid_local) > 0.1

    def call(hidden_states, encoder_hidden_states, encoder_hidden_states_mask):
        pass

    adapter = ChunkedJointAdapter(MixFusionRoot())
    text = torch.zeros(3, 5, dim)
    mask = torch.arange(5)[None, :] < torch.tensor(texts)[:, None]

    def pack(xs, ts, ms, state=None):
        return adapter.pack_inputs(
            None, inspect.signature(call).bind(xs, ts, ms), adapter_state=state
        )

    a = pack(latents, text, mask)
    b = pack([x + 10 for x in latents], text + 10, mask, a.adapter_state)
    c = pack(latents, text, torch.ones_like(mask), a.adapter_state)
    d = pack(latents[:2], text[:2], mask[:2], a.adapter_state)
    e = pack([latents[0] * 2, *latents[1:]], text, mask, a.adapter_state)
    assert b.plan is a.plan and e.plan is a.plan
    assert c.plan is not a.plan and d.plan is not a.plan

    admission = []
    for ns, bs in [
        ([4096, 3072, 3072], [1, 1, 1]),
        ([4096, 3072, 3072, 6889], [1] * 4),
        ([6889], [1]),
        ([4096, 3072], [2, 1]),
    ]:
        g = math.gcd(*ns)
        count = sum(b * n // g for b, n in zip(bs, ns))
        got = fits_chunk_budget(
            [MixFusionRequestInfo(b, n, 256, 128) for b, n in zip(bs, ns)]
        )
        assert got == (g >= 256 and count <= 128)
        admission.append(
            dict(tokens=ns, images=bs, chunk_tokens=g, chunk_rows=count, admitted=got)
        )
    # Exhaustive finite domain, including all divisor boundaries and image counts.
    checks = 0
    for ns in itertools.product(range(1, 17), repeat=3):
        for minimum, maximum in [(1, 128), (2, 16), (4, 8)]:
            divisors = [g for g in range(1, min(ns) + 1) if all(n % g == 0 for n in ns)]
            oracle = any(
                g >= minimum and sum(n // g for n in ns) <= maximum for g in divisors
            )
            assert (
                fits_chunk_budget(
                    [MixFusionRequestInfo(1, n, minimum, maximum) for n in ns]
                )
                == oracle
            )
            checks += 1
    arithmetic = []
    for name, ns in [
        ("square_landscape_portrait", [4096, 3072, 3072]),
        ("512_768_1024_1536", [1024, 2304, 4096, 9216]),
        ("homogeneous_1024", [4096] * 4),
    ]:
        total = sum(ns)
        padded = len(ns) * max(ns)
        g = math.gcd(*ns)
        arithmetic.append(
            dict(
                workload=name,
                image_tokens=ns,
                chunk_tokens=g,
                chunk_rows=total // g,
                real_image_tokens=total,
                padded_image_tokens=padded,
                image_token_overhead_pct=100 * (padded / total - 1),
                joint_pairs=sum((n + 128) ** 2 for n in ns),
                padded_joint_pairs=len(ns) * (max(ns) + 128) ** 2,
                text_tokens_per_image_assumed=128,
            )
        )
    result = dict(
        source_sha="f56cd7103dfbded4c39e1ffb5404b484fed376fa",
        scope="CPU float64 production layout code with SDPA reference kernels; no model weights; no CUDA performance claim",
        python=platform.python_version(),
        torch=torch.__version__,
        conditioning_max_abs=conditioning_error,
        attention_seeds=20,
        attention_max_abs=max_error,
        other_sample_perturbation_max_abs=isolation_error,
        invalid_cross_sample_min_max_abs=min(invalid_cross),
        invalid_chunk_local_min_max_abs=min(invalid_local),
        masked_route_calls=route_calls,
        cache_checks={
            "changed_values_reuse": True,
            "changed_text_lengths_rebuild": True,
            "removed_sample_rebuild": True,
        },
        admission_exhaustive_checks=checks,
        admission_examples=admission,
        analytical_counts=arithmetic,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
