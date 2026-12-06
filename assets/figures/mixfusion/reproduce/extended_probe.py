"""Supplemental experiments called by model_probe.py --extended.

These are diagnostic interventions, never engine changes. See extended-protocol.md.
"""

import copy
import functools
import inspect
import math
import time
import traceback
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

PROMPTS = [
    "A red ceramic teapot on a wooden table in soft sunlight.",
    "A portrait of a small brown dog wearing a blue scarf, detailed fur, studio light.",
    "A tranquil mountain lake at sunrise with pine trees and a wooden pier.",
    "A street market at night, colorful fruit stalls, warm lanterns, wet cobblestones.",
    "A glass greenhouse filled with ferns after rain, sunlight through the roof, botanical photograph.",
    "An architectural drawing of a modern library beside a canal, clean lines and warm evening light.",
    "A blue and yellow toy robot holding a small red umbrella on a plain gray background.",
    "A bakery storefront with a sign reading FRESH BREAD, morning light, realistic street photography.",
]
SHAPES = {
    "mixed": [(512, 512), (1024, 768), (768, 1024), (1024, 1024)],
    "homogeneous": [(768, 768)] * 4,
}


def ssim(a, b):
    # Float32 RGB in [0,1], valid 11x11 Gaussian windows, channel mean.
    import torch.nn.functional as F

    coords = torch.arange(11, dtype=torch.float32) - 5
    kernel = torch.exp(-(coords**2) / (2 * 1.5**2))
    kernel /= kernel.sum()
    c = a.shape[1]

    def blur(x):
        x = F.conv2d(x, kernel.view(1, 1, 1, 11).expand(c, 1, 1, 11), groups=c)
        return F.conv2d(x, kernel.view(1, 1, 11, 1).expand(c, 1, 11, 1), groups=c)

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return (
        (
            ((2 * ma * mb + 0.01**2) * (2 * cov + 0.03**2))
            / ((ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2))
        )
        .mean()
        .item()
    )


def run_suite(args, pipeline, context, prepare, step, error, tensor_hash, report, save):
    if args.extended == "quality":
        report["protocol"] = {
            "prompts": PROMPTS,
            "seed_bases": [6821, 7901],
            "image_gate_db": 25,
            "ssim_is_descriptive": True,
        }
        for shape_name, shapes in SHAPES.items():
            for prompt_start in (0, 4):
                for seed_base in (6821, 7901):
                    states = prepare(
                        shapes,
                        prompt_override=PROMPTS[prompt_start : prompt_start + 4],
                        seed_base=seed_base,
                    )
                    row = {
                        "name": shape_name,
                        "prompt_start": prompt_start,
                        "seed_base": seed_base,
                        "shapes": shapes,
                        "initial_latent_sha256": [
                            tensor_hash(s.latents) for s in states
                        ],
                        "trajectory": [],
                        "images": [],
                    }
                    report["scenarios"].append(row)
                    arms = {
                        name: copy.deepcopy(states)
                        for name in ("dense", "singleton", "mixfusion")
                    }
                    row["arm_initial_hashes"] = {
                        name: [tensor_hash(s.latents) for s in group]
                        for name, group in arms.items()
                    }
                    pairs = [
                        ("mixfusion", "dense"),
                        ("singleton", "dense"),
                        ("mixfusion", "singleton"),
                    ]
                    for n in range(args.steps):
                        order = list(arms) if n % 2 == 0 else list(reversed(arms))
                        predictions = {name: step(arms[name], name) for name in order}
                        metrics = {
                            f"{a}_vs_{b}": [
                                error(x, y)
                                for x, y in zip(predictions[a], predictions[b])
                            ]
                            for a, b in pairs
                        }
                        with context():
                            for name, group in arms.items():
                                for s, p in zip(group, predictions[name]):
                                    pipeline.step_scheduler(s, p)
                        row["trajectory"].append(
                            {
                                "step": n,
                                "prediction_error": metrics,
                                "latent_error": {
                                    f"{a}_vs_{b}": [
                                        error(x.latents, y.latents)
                                        for x, y in zip(arms[a], arms[b])
                                    ]
                                    for a, b in pairs
                                },
                            }
                        )
                        assert all(
                            torch.isfinite(s.latents).all()
                            for group in arms.values()
                            for s in group
                        )
                        save()
                    for i in range(4):
                        decoded = {}
                        for name, group in arms.items():
                            with context():
                                rgb = (
                                    pipeline.post_decode(group[i]).output.float().cpu()
                                )
                            decoded[name] = ((rgb + 1) / 2).clamp(0, 1)
                            Image.fromarray(
                                (decoded[name][0].permute(1, 2, 0).numpy() * 255)
                                .round()
                                .astype(np.uint8)
                            ).save(
                                args.output
                                / f"{shape_name}-p{prompt_start + i}-s{seed_base + i}-{name}.png"
                            )
                        for a, b in pairs:
                            mse = (decoded[a] - decoded[b]).square().mean().item()
                            psnr = None if mse == 0 else -10 * math.log10(mse)
                            row["images"].append(
                                {
                                    "sample": i,
                                    "candidate": a,
                                    "reference": b,
                                    "psnr_db": psnr,
                                    "exactly_equal": mse == 0,
                                    "ssim": ssim(decoded[a], decoded[b]),
                                    "meets_prior_25db_gate": psnr is None or psnr >= 25,
                                }
                            )
                        save()
                    print(
                        "quality completed",
                        shape_name,
                        prompt_start,
                        seed_base,
                        flush=True,
                    )
                    del states, arms, predictions, decoded
                    torch.cuda.empty_cache()
        report["completed"] = True
        save()
    elif args.extended == "localize":
        states = prepare(SHAPES["homogeneous"])
        report["initial_latent_sha256"] = [tensor_hash(s.latents) for s in states]
        blocks = pipeline.transformer.transformer_blocks
        original_attn = [b.attn.forward for b in blocks]
        for intervention in ("default", "matched_qk_rope"):
            if intervention == "matched_qk_rope":
                for block, original in zip(blocks, original_attn):

                    @functools.wraps(original)
                    def matched(*a, _forward=original, **kw):
                        kw["qk_norm_rope_table"] = None
                        return _forward(*a, **kw)

                    block.attn.forward = matched
            row = {"name": intervention, "runs": []}
            report["scenarios"].append(row)
            references = {}
            for mode in ("dense_reference", "packed_natural", "packed_teacher_forced"):
                run = {"mode": mode, "blocks": [], "first_block_modules": []}
                row["runs"].append(run)
                replaced = []
                calls = defaultdict(int)
                branch = [0]

                def compare(a, b):
                    return [error(x, y) for x, y in zip(a, b)]

                for idx, block in enumerate(blocks):
                    original = block.forward
                    signature = inspect.signature(original)

                    @functools.wraps(original)
                    def traced(*a, _idx=idx, _forward=original, _sig=signature, **kw):
                        bound = _sig.bind(*a, **kw)
                        bidx = calls[_idx]
                        calls[_idx] += 1
                        branch[0] = bidx
                        key = (bidx, _idx)
                        img = bound.arguments["hidden_states"]
                        txt = bound.arguments["encoder_hidden_states"]
                        if mode == "dense_reference":
                            references[key] = {
                                "img_in": img.detach().clone(),
                                "txt_in": txt.detach().clone(),
                            }
                        else:
                            ref = references[key]
                            entry = {
                                "cfg_branch": bidx,
                                "block": _idx,
                                "image_input_error": compare(img, ref["img_in"]),
                            }
                            if mode == "packed_teacher_forced":
                                bound.arguments["hidden_states"] = ref["img_in"].clone()
                                bound.arguments["encoder_hidden_states"] = ref[
                                    "txt_in"
                                ].clone()
                        out_txt, out_img = _forward(*bound.args, **bound.kwargs)
                        if mode == "dense_reference":
                            references[key].update(
                                img_out=out_img.detach().clone(),
                                txt_out=out_txt.detach().clone(),
                            )
                        else:
                            entry["image_output_error"] = compare(
                                out_img, ref["img_out"]
                            )
                            lens = [
                                int(s.prompt_embeds_mask.sum())
                                if bidx == 0
                                else int(s.negative_prompt_embeds_mask.sum())
                                for s in states
                            ]
                            entry["valid_text_output_error"] = [
                                error(x[:n], y[:n])
                                for x, y, n in zip(out_txt, ref["txt_out"], lens)
                            ]
                            run["blocks"].append(entry)
                        return out_txt, out_img

                    block.forward = traced
                    replaced.append((block, "forward", original))
                first = blocks[0]
                for label, module in [
                    ("img_mod", first.img_mod),
                    ("img_norm1", first.img_norm1),
                    ("image_qkv", first.attn.to_qkv),
                    ("text_qkv", first.attn.add_kv_proj),
                    ("joint_attention", first.attn),
                    ("img_norm2", first.img_norm2),
                    ("img_mlp", first.img_mlp),
                ]:
                    original = module.forward

                    @functools.wraps(original)
                    def submodule(*a, _label=label, _forward=original, **kw):
                        out = _forward(*a, **kw)
                        tensors = (
                            [out]
                            if isinstance(out, torch.Tensor)
                            else [t for t in out if isinstance(t, torch.Tensor)]
                        )
                        key = ("module", branch[0], _label)
                        if mode == "dense_reference":
                            references[key] = [t.detach().clone() for t in tensors]
                        else:
                            run["first_block_modules"].append(
                                {
                                    "cfg_branch": branch[0],
                                    "module": _label,
                                    "output_errors": [
                                        compare(t, r)
                                        for t, r in zip(tensors, references[key])
                                    ],
                                }
                            )
                        return out

                    module.forward = submodule
                    replaced.append((module, "forward", original))
                try:
                    prediction = step(
                        states, "dense" if mode == "dense_reference" else "mixfusion"
                    )
                    if mode == "dense_reference":
                        reference_prediction = [p.detach().clone() for p in prediction]
                    else:
                        run["noise_prediction_error"] = [
                            error(a, b)
                            for a, b in zip(prediction, reference_prediction)
                        ]
                    save()
                finally:
                    for owner, name, original in reversed(replaced):
                        setattr(owner, name, original)
                print("localization completed", intervention, mode, flush=True)
            del references, reference_prediction, prediction
            torch.cuda.empty_cache()
        for block, original in zip(blocks, original_attn):
            block.attn.forward = original
        report["completed"] = True
        save()
    elif args.extended == "attention":
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from vllm_omni.diffusion.mixfusion.packed_attention import (
            MIXFUSION_PLAN_KEY,
            MIXFUSION_STREAMS_KEY,
        )

        states = prepare(SHAPES["homogeneous"])
        report["initial_latent_sha256"] = [tensor_hash(s.latents) for s in states]
        module = pipeline.transformer.transformer_blocks[0].attn
        layer = module.attn
        original_module, original_layer = module.forward, layer.forward
        for intervention in ("default", "matched_qk_rope"):
            if intervention == "matched_qk_rope":

                @functools.wraps(original_module)
                def matched(*a, **kw):
                    kw["qk_norm_rope_table"] = None
                    return original_module(*a, **kw)

                module.forward = matched
            captures = {}
            for mode in ("dense", "mixfusion"):
                branch = [0]
                depth = [0]

                def capture(q, k, v, attn_metadata=None):
                    if depth[0]:
                        return original_layer(q, k, v, attn_metadata)
                    depth[0] += 1
                    try:
                        bidx = branch[0]
                        branch[0] += 1
                        lens = [
                            int(s.prompt_embeds_mask.sum())
                            if bidx == 0
                            else int(s.negative_prompt_embeds_mask.sum())
                            for s in states
                        ]
                        packed = (
                            attn_metadata is not None
                            and MIXFUSION_PLAN_KEY in attn_metadata.extra
                        )
                        if packed:
                            texts = attn_metadata.extra[MIXFUSION_STREAMS_KEY]["text"]
                            canonical = [
                                [
                                    torch.cat([text[i, :n], img[i]], dim=0)
                                    .detach()
                                    .clone()
                                    for i, n in enumerate(lens)
                                ]
                                for img, text in zip((q, k, v), texts)
                            ]
                        else:
                            padded = q.shape[1] - states[0].latents.shape[1]
                            canonical = [
                                [
                                    torch.cat([t[i, :n], t[i, padded:]], dim=0)
                                    .detach()
                                    .clone()
                                    for i, n in enumerate(lens)
                                ]
                                for t in (q, k, v)
                            ]
                        out = original_layer(q, k, v, attn_metadata)
                        valid_out = (
                            [
                                torch.cat([out["text"][i, :n], out["image"][i]], dim=0)
                                .detach()
                                .clone()
                                for i, n in enumerate(lens)
                            ]
                            if packed
                            else [
                                torch.cat([out[i, :n], out[i, padded:]], dim=0)
                                .detach()
                                .clone()
                                for i, n in enumerate(lens)
                            ]
                        )
                        captures[mode, bidx] = {
                            "qkv": canonical,
                            "output": valid_out,
                            "original": (
                                [x.detach().clone() for x in (q, k, v)],
                                attn_metadata,
                            )
                            if not packed
                            else None,
                        }
                        return out
                    finally:
                        depth[0] -= 1

                layer.forward = capture
                try:
                    step(states, mode)
                finally:
                    layer.forward = original_layer
            for bidx in (0, 1):
                dense, packed = captures["dense", bidx], captures["mixfusion", bidx]
                row = {
                    "name": intervention,
                    "cfg_branch": bidx,
                    "post_qk_rope_error": {
                        name: [error(a, b) for a, b in zip(got, ref)]
                        for name, got, ref in zip(
                            ("q", "k", "v"), packed["qkv"], dense["qkv"]
                        )
                    },
                    "original_attention_output_error": [
                        error(a, b) for a, b in zip(packed["output"], dense["output"])
                    ],
                }
                q, k, v = dense["qkv"]
                lengths = [x.shape[0] for x in q]
                cumulative = [0]
                for length in lengths:
                    cumulative.append(cumulative[-1] + length)
                cu = torch.tensor(cumulative, device=q[0].device, dtype=torch.int32)
                with context():
                    replay = layer.forward_packed(
                        torch.cat(q),
                        torch.cat(k),
                        torch.cat(v),
                        cu_seqlens=cu,
                        max_seqlen=max(lengths),
                    )
                replay = list(replay.split(lengths))
                row["identical_qkv_varlen_vs_dense"] = [
                    error(a, b) for a, b in zip(replay, dense["output"])
                ]
                reference = []
                previous_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    with sdpa_kernel(SDPBackend.MATH):
                        for qi, ki, vi in zip(q, k, v):
                            reference.append(
                                torch.nn.functional.scaled_dot_product_attention(
                                    qi.float().unsqueeze(0).transpose(1, 2),
                                    ki.float().unsqueeze(0).transpose(1, 2),
                                    vi.float().unsqueeze(0).transpose(1, 2),
                                )
                                .transpose(1, 2)
                                .squeeze(0)
                            )
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
                row["dense_vs_fp32_math"] = [
                    error(a, b) for a, b in zip(dense["output"], reference)
                ]
                row["varlen_vs_fp32_math"] = [
                    error(a, b) for a, b in zip(replay, reference)
                ]
                report["scenarios"].append(row)
                save()
                print("attention replay completed", intervention, bidx, flush=True)
            del captures, reference, replay
            torch.cuda.empty_cache()
        module.forward = original_module
        report["completed"] = True
        save()
    elif args.extended == "projection":
        states = prepare(SHAPES["homogeneous"])
        module = pipeline.transformer.transformer_blocks[0].attn
        original_attention = module.forward
        for intervention in ("default", "matched_qk_rope"):
            if intervention == "matched_qk_rope":

                @functools.wraps(original_attention)
                def matched(*a, **kw):
                    kw["qk_norm_rope_table"] = None
                    return original_attention(*a, **kw)

                module.forward = matched
            captures = {}
            for mode in ("dense", "mixfusion"):
                replaced = []
                calls = defaultdict(int)
                for name in ("to_out", "to_add_out"):
                    proj = getattr(module, name)
                    original = proj.forward

                    @functools.wraps(original)
                    def traced(x, *a, _name=name, _forward=original, **kw):
                        branch = calls[_name]
                        calls[_name] += 1
                        out = _forward(x, *a, **kw)
                        captures[mode, _name, branch] = {
                            "input": x.detach().clone(),
                            "output": out.detach().clone(),
                            "shape": list(x.shape),
                            "stride": list(x.stride()),
                            "contiguous": x.is_contiguous(),
                        }
                        return out

                    proj.forward = traced
                    replaced.append((proj, original))
                try:
                    step(states, mode)
                finally:
                    for proj, original in replaced:
                        proj.forward = original
            for name in ("to_out", "to_add_out"):
                proj = getattr(module, name)
                for branch in (0, 1):
                    dense, packed = (
                        captures["dense", name, branch],
                        captures["mixfusion", name, branch],
                    )
                    with context():
                        dense_contig = proj(dense["input"].contiguous())
                        packed_contig = proj(packed["input"].contiguous())
                    row = {
                        "name": intervention,
                        "module": name,
                        "cfg_branch": branch,
                        "dense_layout": {
                            k: dense[k] for k in ("shape", "stride", "contiguous")
                        },
                        "packed_layout": {
                            k: packed[k] for k in ("shape", "stride", "contiguous")
                        },
                        "input_error": [
                            error(a, b) for a, b in zip(packed["input"], dense["input"])
                        ],
                        "original_output_error": [
                            error(a, b)
                            for a, b in zip(packed["output"], dense["output"])
                        ],
                        "both_contiguous_output_error": [
                            error(a, b) for a, b in zip(packed_contig, dense_contig)
                        ],
                        "dense_contiguous_vs_original": [
                            error(a, b) for a, b in zip(dense_contig, dense["output"])
                        ],
                    }
                    report["scenarios"].append(row)
                    save()
            print("projection probe completed", intervention, flush=True)
        module.forward = original_attention
        report["completed"] = True
        save()
    elif args.extended == "turnover":
        import vllm_omni.diffusion.mixfusion.chunked as chunked
        from vllm_omni.diffusion.hooks.mixfusion import MixFusionRootHook

        base = prepare(SHAPES["mixed"])
        replacement = prepare(SHAPES["mixed"], seed_base=8101)
        short_text = prepare(SHAPES["mixed"], prompt_override=["A cat.", *PROMPTS[1:4]])
        layouts = [
            ("initial", base),
            ("repeat", base),
            ("replace_values_same_layout", replacement),
            ("change_one_text_length", [short_text[0], *replacement[1:]]),
            ("remove_last", replacement[:3]),
            ("restore_four", replacement),
            (
                "swap_equal_latent_shapes",
                [replacement[0], replacement[2], replacement[1], replacement[3]],
            ),
            ("reverse_order", list(reversed(replacement))),
            ("return_initial", base),
        ]
        root_hooks = [
            h
            for h in pipeline.transformer._hook_registry._hooks.values()
            if isinstance(h, MixFusionRootHook)
        ]
        assert len(root_hooks) == 1
        adapter = pipeline.mixfusion_driver.adapter
        original_pack, original_build = adapter.pack_inputs, chunked._build_plan
        for sync_before in (False, True):
            for repeat in range(3):
                root_hooks[0].reset_state(pipeline.transformer)
                for label, states in layouts:
                    calls, builds = [], []

                    def built(*a, **kw):
                        start = time.perf_counter()
                        plan = original_build(*a, **kw)
                        builds.append((time.perf_counter() - start) * 1000)
                        return plan

                    def packed(module, bound, *, adapter_state):
                        wait = 0.0
                        if sync_before:
                            start = time.perf_counter()
                            torch.cuda.synchronize()
                            wait = (time.perf_counter() - start) * 1000
                        start = time.perf_counter()
                        out = original_pack(module, bound, adapter_state=adapter_state)
                        calls.append(
                            {
                                "hit": adapter_state is not None
                                and out.plan is adapter_state[1],
                                "host_ms": (time.perf_counter() - start) * 1000,
                                "wait_before_ms": wait,
                                "key": out.adapter_state[0],
                            }
                        )
                        return out

                    adapter.pack_inputs, chunked._build_plan = packed, built
                    try:
                        step(states, "mixfusion")
                        torch.cuda.synchronize()
                    finally:
                        adapter.pack_inputs, chunked._build_plan = (
                            original_pack,
                            original_build,
                        )
                    report["scenarios"].append(
                        {
                            "name": label,
                            "sync_before": sync_before,
                            "repeat": repeat,
                            "calls": calls,
                            "actual_build_host_ms": builds,
                        }
                    )
                    save()
        report["completed"] = True
        save()
    elif args.extended.startswith("compile"):
        from vllm_omni.diffusion.compile import regionally_compile
        from vllm_omni.diffusion.graph import warn_if_denoise_graph_unsupported
        from torch._dynamo.utils import counters
        from torch._inductor import metrics as inductor_metrics

        modes = (
            ("dense",)
            if args.extended == "compile_dense"
            else (
                ("mixfusion",)
                if args.extended == "compile_mixfusion"
                else ("dense", "mixfusion")
            )
        )
        if args.extended == "compile_dense":
            from vllm_omni.diffusion.hooks.mixfusion import remove_mixfusion

            remove_mixfusion(pipeline.transformer, pipeline.transformer._mixfusion_plan)
            pipeline.od_config.enable_mixfusion = False
        report["mixfusion_hooks_mounted"] = bool(
            getattr(pipeline.transformer, "_mixfusion_hooks_applied", False)
        )

        graph_config = copy.copy(pipeline.od_config)
        graph_config.diffusion_use_graph = True
        graph_config.enforce_eager = False
        warn_if_denoise_graph_unsupported(graph_config, pipeline)
        report["production_denoise_graph"] = {
            "requested": True,
            "pipeline_has_runner": hasattr(pipeline, "_denoise_graph_runner"),
            "engaged": getattr(pipeline, "_denoise_graph_runner", None) is not None,
        }
        assert not report["production_denoise_graph"]["engaged"]
        prepared = {name: prepare(shapes) for name, shapes in SHAPES.items()}
        refs = {}
        for name, states in prepared.items():
            row = {"name": name, "eager": {}, "compiled": {}}
            report["scenarios"].append(row)
            for mode in modes:
                for _ in range(2):
                    refs[name, mode] = step(states, mode)
                refs[name, mode] = [p.detach().clone() for p in refs[name, mode]]
            for repeat in range(6):
                for mode in modes if repeat % 2 == 0 else tuple(reversed(modes)):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    step(states, mode)
                    torch.cuda.synchronize()
                    row["eager"].setdefault(mode, []).append(
                        (time.perf_counter() - start) * 1000
                    )
        save()
        counters.clear()
        inductor_metrics.reset()
        torch._dynamo.config.suppress_errors = False
        report["compile_options"] = {
            "dynamic": True,
            "backend": "inductor",
            "triton.cudagraphs": False,
            "helper": "vllm_omni.diffusion.compile.regionally_compile",
        }
        with context():
            regionally_compile(
                pipeline.transformer, dynamic=True, options={"triton.cudagraphs": False}
            )

        def compiler_stats():
            return {
                "counters": {k: dict(v) for k, v in counters.items()},
                "generated_kernel_count": inductor_metrics.generated_kernel_count,
            }

        for row in report["scenarios"]:
            states = prepared[row["name"]]
            for mode in modes:
                result = {"status": "running", "warmup_ms": [], "milliseconds": []}
                row["compiled"][mode] = result
                save()
                try:
                    for _ in range(3):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        pred = step(states, mode)
                        torch.cuda.synchronize()
                        result["warmup_ms"].append((time.perf_counter() - start) * 1000)
                        save()
                    result["error_vs_same_mode_eager"] = [
                        error(a, b) for a, b in zip(pred, refs[row["name"], mode])
                    ]
                    result["compiler_after_warmup"] = compiler_stats()
                    result["status"] = "warmed"
                except Exception as exc:
                    result["status"] = "failed"
                    result["error"] = f"{type(exc).__name__}: {exc}"
                    result["traceback"] = traceback.format_exc()
                    result["compiler_after_failure"] = compiler_stats()
                    print(result["traceback"], flush=True)
                save()
                print("compile result", row["name"], mode, result["status"], flush=True)
            row["compiler_before_alternating_timing"] = compiler_stats()
            for repeat in range(6):
                for mode in modes if repeat % 2 == 0 else tuple(reversed(modes)):
                    result = row["compiled"][mode]
                    if result["status"] != "warmed":
                        continue
                    try:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        step(states, mode)
                        torch.cuda.synchronize()
                        result["milliseconds"].append(
                            (time.perf_counter() - start) * 1000
                        )
                    except Exception as exc:
                        result["status"] = "failed"
                        result["error"] = f"{type(exc).__name__}: {exc}"
                        result["traceback"] = traceback.format_exc()
                    save()
            row["compiler_after_alternating_timing"] = compiler_stats()
            for result in row["compiled"].values():
                if result["status"] == "warmed":
                    result["status"] = "completed"
                    result["compiler_after_timing"] = compiler_stats()
            save()
        report["completed"] = True
        save()
    else:
        raise NotImplementedError(args.extended)
