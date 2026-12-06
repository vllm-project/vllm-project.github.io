"""Paired Qwen-Image correctness and denoise-step timing, not HTTP throughput.

Run under the host's GPU scheduler with vLLM-Omni f56cd71 on PYTHONPATH.
Uses an existing local Qwen-Image checkpoint. Never downloads model weights.
All modes start from cloned encoded states, including identical noise and schedulers.
"""

import argparse
import copy
import hashlib
import functools
import json
import os
import platform
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config

from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
from vllm_omni.diffusion.mixfusion.scheduling import (
    MixFusionRequestInfo,
    fits_chunk_budget,
)
from vllm_omni.diffusion.mixfusion.setup import (
    mount_mixfusion,
    packing_unavailable_reason,
)
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def weights(path):
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                yield name, handle.get_tensor(name)


def error(a, b):
    a, b = a.float(), b.float()
    rmse = (a - b).square().mean().sqrt()
    return {
        "max_abs": (a - b).abs().max().item(),
        "rmse": rmse.item(),
        "relative_rmse": (rmse / b.square().mean().sqrt().clamp_min(1e-12)).item(),
    }


def tensor_hash(x):
    return hashlib.sha256(
        x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument(
        "--scenario", choices=["all", "mixed", "homogeneous"], default="all"
    )
    parser.add_argument("--disable-joint-qk-fusion", action="store_true")
    parser.add_argument("--dense-singletons", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--review-controls", action="store_true")
    parser.add_argument(
        "--extended",
        choices=[
            "quality",
            "localize",
            "attention",
            "projection",
            "compile",
            "compile_dense",
            "compile_mixfusion",
            "turnover",
        ],
    )
    args = parser.parse_args()
    if args.review_controls and (args.disable_joint_qk_fusion or args.dense_singletons):
        parser.error(
            "--review-controls requires the default QK/RoPE and dense batching paths"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.bfloat16)
    config = OmniDiffusionConfig(
        model=str(args.model),
        model_class_name="QwenImagePipeline",
        enforce_eager=True,
        enable_mixfusion=True,
        diffusion_attention_config={"default": {"backend": "FLASH_ATTN"}},
    )
    config.set_tf_model_config(
        TransformerConfig.from_dict(
            json.loads((args.model / "transformer/config.json").read_text())
        )
    )
    init_distributed_environment(
        1, 0, f"file:///tmp/mixfusion-blog-{os.getpid()}", 0, backend="nccl"
    )
    initialize_model_parallel()
    vc = VllmConfig()

    @contextmanager
    def context():
        with (
            set_current_vllm_config(vc),
            set_current_diffusion_config(config),
            override_forward_context(ForwardContext(omni_diffusion_config=config)),
        ):
            yield

    with context(), torch.device("cuda"):
        pipeline = QwenImagePipeline(od_config=config).eval()
    with context():
        loaded = pipeline.transformer.load_weights(weights(args.model / "transformer"))
    mount_mixfusion(pipeline, config, supported=True)
    assert packing_unavailable_reason(pipeline) is None
    if args.disable_joint_qk_fusion:
        # Controlled diagnostic: use the existing per-stream QK/RoPE route in
        # both modes. Never used for the default performance/quality results.
        for block in pipeline.transformer.transformer_blocks:
            original = block.attn.forward

            def no_joint_table(*a, _forward=original, **kw):
                kw["qk_norm_rope_table"] = None
                return _forward(*a, **kw)

            block.attn.forward = functools.wraps(original)(no_joint_table)
    print(
        f"loaded {len(loaded)} parameters; {torch.cuda.get_device_name()}", flush=True
    )
    metadata = {
        "source_sha": "f56cd7103dfbded4c39e1ffb5404b484fed376fa",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(),
        "device_capability": torch.cuda.get_device_capability(),
        "memory_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "dtype": "bfloat16",
        "backend": "FLASH_ATTN",
        "tp": 1,
        "eager": True,
        "true_cfg_scale": 4.0,
        "steps": args.steps,
        "timing_scope": "synchronized wall clock, InputBatch construction + driver + CFG DiT forwards; excludes prompt encoding, scheduler update, VAE, HTTP and queueing",
        "checkpoint_config_sha256": hashlib.sha256(
            (args.model / "transformer/config.json").read_bytes()
        ).hexdigest(),
    }
    import vllm

    metadata["vllm"] = vllm.__version__
    metadata["diagnostic_disable_joint_qk_fusion"] = args.disable_joint_qk_fusion
    metadata["diagnostic_dense_singletons"] = args.dense_singletons
    metadata["review_controls"] = args.review_controls
    metadata["extended"] = args.extended
    metadata["cudnn"] = torch.backends.cudnn.version()
    metadata["parameter_dtypes"] = {
        name: str(next(getattr(pipeline, name).parameters()).dtype)
        for name in ["transformer", "text_encoder", "vae"]
    }
    report = {"environment": metadata, "scenarios": []}

    def save():
        (args.output / "model-results.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    save()

    prompts = [
        "A red ceramic teapot on a wooden table in soft sunlight.",
        "A portrait of a small brown dog wearing a blue scarf, detailed fur, studio light.",
        "A tranquil mountain lake at sunrise with pine trees and a wooden pier.",
        "A street market at night, colorful fruit stalls, warm lanterns, wet cobblestones.",
    ]

    def prepare(shapes, *, prompt_override=None, seed_base=6711):
        result = []
        for i, (h, w) in enumerate(shapes):
            sampling = OmniDiffusionSamplingParams(
                height=h,
                width=w,
                num_inference_steps=args.steps,
                true_cfg_scale=4.0,
                generator=torch.Generator(device="cuda").manual_seed(seed_base + i),
            )
            state = StepRequestState(
                request_id=str(i),
                sampling=sampling,
                prompt={
                    "prompt": (prompt_override or prompts)[i],
                    "negative_prompt": "blurry, low quality, distorted",
                },
            )
            with context():
                pipeline.prepare_encode(state)
            state.mixfusion_info = MixFusionRequestInfo(
                state.latents.shape[0], state.latents.shape[1], 256, 128, (True,)
            )
            result.append(state)
        assert fits_chunk_budget([s.mixfusion_info for s in result])
        return result

    def step(states, mode):
        with context():
            if mode == "mixfusion":
                batch = InputBatch.make_batch(states, use_mixfusion=True)
                return pipeline.mixfusion_driver.run(
                    batch, states, pipeline.denoise_step
                )
            # Same-resolution requests can batch, with the same four-image cap.
            groups = defaultdict(list)
            for i, s in enumerate(states):
                groups[
                    (
                        i if args.dense_singletons or mode == "singleton" else None,
                        s.sampling.height,
                        s.sampling.width,
                    )
                ].append((i, s))
            outputs = [None] * len(states)
            for group in groups.values():
                members = [s for _, s in group]
                batch = InputBatch.make_batch(members)
                prediction = pipeline.denoise_step(batch)
                for j, (i, s) in enumerate(group):
                    outputs[i] = prediction[j : j + 1]
            return outputs

    def profile_step(states, mode):
        # Only the diagnostic forward is instrumented; timed forwards above
        # use the untouched methods. Ranges are inclusive and may nest.
        import vllm_omni.diffusion.mixfusion.packed_attention as packing
        import vllm_omni.diffusion.attention.layer as attention_layer
        from vllm_omni.diffusion.attention.layer import Attention
        import vllm_omni.diffusion.mixfusion.chunked as chunked

        replaced = []

        def wrap(owner, name, label):
            original = getattr(owner, name)

            @functools.wraps(original)
            def measured(*a, **kw):
                with torch.profiler.record_function("mixfusion_blog::" + label):
                    return original(*a, **kw)

            setattr(owner, name, measured)
            replaced.append((owner, name, original))

        wrap(
            attention_layer, "run_mixfusion_packed_attention", "pack_attention_restore"
        )
        wrap(packing, "_stream_rows", "gather_sample_streams")
        wrap(Attention, "forward_packed", "backend_packed_attention")
        # Count only the outer Attention.forward boundary; packed attention
        # re-enters forward for its backend call. Use the same boundary in dense.
        original_attention = Attention.forward
        depth = 0

        @functools.wraps(original_attention)
        def outer_attention(*a, **kw):
            nonlocal depth
            if depth:
                return original_attention(*a, **kw)
            depth += 1
            try:
                with torch.profiler.record_function(
                    "mixfusion_blog::attention_boundary"
                ):
                    return original_attention(*a, **kw)
            finally:
                depth -= 1

        Attention.forward = outer_attention
        replaced.append((Attention, "forward", original_attention))
        wrap(chunked, "_build_plan", "actual_plan_build")
        wrap(pipeline.mixfusion_driver.adapter, "pack_inputs", "build_or_reuse_plan")
        wrap(pipeline.transformer.image_rope_prepare, "forward", "image_input_and_rope")
        for block in pipeline.transformer.transformer_blocks:
            wrap(block.img_mlp, "forward", "image_mlp")
            wrap(block.attn.to_qkv, "forward", "image_qkv_projection")
            wrap(block.attn, "forward", "joint_attention_module")
        try:
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                step(states, mode)
                torch.cuda.synchronize()
            return [
                {
                    "range": e.key,
                    "calls": e.count,
                    "cpu_total_us": e.cpu_time_total,
                    "device_total_us": e.device_time_total,
                }
                for e in prof.key_averages()
                if e.key.startswith("mixfusion_blog::")
                and e.device_type == torch.autograd.DeviceType.CPU
            ]
        finally:
            for owner, name, original in reversed(replaced):
                setattr(owner, name, original)

    @contextmanager
    def audit_plans(records, *, sync_before=False):
        adapter = pipeline.mixfusion_driver.adapter
        original = adapter.pack_inputs

        @functools.wraps(original)
        def measured(module, bound, *, adapter_state):
            wait_ms = 0.0
            if sync_before:
                start = time.perf_counter()
                torch.cuda.synchronize()
                wait_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            result = original(module, bound, adapter_state=adapter_state)
            records.append(
                {
                    "hit": adapter_state is not None
                    and result.plan is adapter_state[1],
                    "pack_inputs_host_ms": (time.perf_counter() - start) * 1000,
                    "synchronize_before_ms": wait_ms,
                    "text_lengths": list(result.adapter_state[0][2]),
                }
            )
            return result

        adapter.pack_inputs = measured
        try:
            yield
        finally:
            adapter.pack_inputs = original

    def review_controls(states, row):
        # Predeclared comparisons: exact repeatability, batch-shape sensitivity,
        # and MixFusion differences. Keep the existing 25 dB image gate.
        row["controls"] = {"plan_audit": [], "trajectory": [], "images": []}
        control = row["controls"]
        for repeat in range(3):
            for sync_before in [False, True] if repeat % 2 == 0 else [True, False]:
                calls = []
                with audit_plans(calls, sync_before=sync_before):
                    step(states, "mixfusion")
                torch.cuda.synchronize()
                control["plan_audit"].append(
                    {
                        "repeat": repeat,
                        "sync_before": sync_before,
                        "calls": calls,
                    }
                )
        if row["name"] != "homogeneous":
            return
        modes = {
            "dense": "dense",
            "dense_repeat": "dense",
            "singleton": "singleton",
            "mixfusion": "mixfusion",
            "mixfusion_repeat": "mixfusion",
        }
        arms = {name: copy.deepcopy(states) for name in modes}
        pairs = [
            ("dense_repeat", "dense"),
            ("singleton", "dense"),
            ("mixfusion", "dense"),
            ("mixfusion_repeat", "mixfusion"),
            ("mixfusion", "singleton"),
        ]
        control["comparisons"] = [{"candidate": a, "reference": b} for a, b in pairs]
        control["initial_hashes_by_arm"] = {
            k: [tensor_hash(s.latents) for s in group] for k, group in arms.items()
        }
        for n in range(args.steps):
            predictions = {}
            plan_calls = []
            order = list(modes) if n % 2 == 0 else list(reversed(modes))
            for name in order:
                with audit_plans(plan_calls):
                    predictions[name] = step(arms[name], modes[name])
            metrics = {
                f"{a}_vs_{b}": [
                    error(x, y) for x, y in zip(predictions[a], predictions[b])
                ]
                for a, b in pairs
            }
            with context():
                for name, group in arms.items():
                    for s, p in zip(group, predictions[name]):
                        pipeline.step_scheduler(s, p)
            control["trajectory"].append(
                {
                    "step": n,
                    "noise_prediction_error": metrics,
                    "plan_calls": plan_calls,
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
            print("review controls step", n, flush=True)
            save()
        for i in range(len(states)):
            decoded = {}
            for name, group in arms.items():
                with context():
                    rgb = pipeline.post_decode(group[i]).output.float().cpu()
                decoded[name] = ((rgb + 1) / 2).clamp(0, 1)
                Image.fromarray(
                    (decoded[name][0].permute(1, 2, 0).numpy() * 255)
                    .round()
                    .astype(np.uint8)
                ).save(args.output / f"control-{i}-{name}.png")
            for a, b in pairs:
                mse = (decoded[a] - decoded[b]).square().mean().item()
                control["images"].append(
                    {
                        "sample": i,
                        "candidate": a,
                        "reference": b,
                        "psnr_db": None if mse == 0 else float(-10 * np.log10(mse)),
                        "exactly_equal": mse == 0,
                        "display_rmse": mse**0.5,
                        "meets_prior_25db_gate": bool(
                            mse == 0 or -10 * np.log10(mse) >= 25
                        ),
                    }
                )
            torch.save(
                {name: group[i].latents.cpu() for name, group in arms.items()},
                args.output / f"control-{i}-latents.pt",
            )
            save()

    if args.extended:
        from extended_probe import run_suite

        run_suite(
            args, pipeline, context, prepare, step, error, tensor_hash, report, save
        )
        destroy_model_parallel()
        destroy_distributed_environment()
        print("extended validation complete", flush=True)
        return

    for scenario, shapes in [
        ("mixed", [(512, 512), (1024, 768), (768, 1024), (1024, 1024)]),
        ("homogeneous", [(768, 768)] * 4),
    ]:
        if args.scenario != "all" and args.scenario != scenario:
            continue
        states = prepare(shapes)
        row = {
            "name": scenario,
            "shapes": shapes,
            "initial_latent_sha256": [tensor_hash(s.latents) for s in states],
            "text_lengths": [s.prompt_embeds_mask.sum().item() for s in states],
            "negative_text_lengths": [
                s.negative_prompt_embeds_mask.sum().item() for s in states
            ],
            "timings": {},
            "trajectory": [],
        }
        report["scenarios"].append(row)
        for _ in range(2):
            for mode in ["dense", "mixfusion"]:
                step(states, mode)
        torch.cuda.synchronize()
        raw = {"dense": [], "mixfusion": []}
        peaks = {"dense": [], "mixfusion": []}
        for r in range(args.repeats):
            for mode in (
                ["dense", "mixfusion"] if r % 2 == 0 else ["mixfusion", "dense"]
            ):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                pred = step(states, mode)
                torch.cuda.synchronize()
                raw[mode].append((time.perf_counter() - start) * 1000)
                peaks[mode].append(torch.cuda.max_memory_allocated())
                del pred
        row["timings"] = {
            m: {
                "milliseconds": raw[m],
                "median_ms": float(np.median(raw[m])),
                "peak_allocated_bytes": max(peaks[m]),
            }
            for m in raw
        }
        print(scenario, row["timings"], flush=True)
        save()
        if not args.skip_profile:
            row["profile_inclusive_ranges"] = {
                m: profile_step(states, m) for m in ["dense", "mixfusion"]
            }
        save()
        if args.review_controls:
            review_controls(states, row)
            save()
            del states
            torch.cuda.empty_cache()
            continue
        # Clone the fully encoded state; do not rely on equal seeds in different layouts.
        dense = copy.deepcopy(states)
        packed = copy.deepcopy(states)
        for i, (a, b) in enumerate(zip(dense, packed)):
            assert torch.equal(a.latents, b.latents) and torch.equal(
                a.prompt_embeds, b.prompt_embeds
            )
            assert a.scheduler is not b.scheduler
        del states
        for n in range(args.steps):
            # Same-input prediction comparison at step 0, trajectory comparison thereafter.
            pred_dense = step(dense, "dense")
            pred_packed = step(packed, "mixfusion")
            metrics = [error(a, b) for a, b in zip(pred_packed, pred_dense)]
            with context():
                for s, p in zip(dense, pred_dense):
                    pipeline.step_scheduler(s, p)
                for s, p in zip(packed, pred_packed):
                    pipeline.step_scheduler(s, p)
            row["trajectory"].append(
                {
                    "step": n,
                    "noise_prediction_error": metrics,
                    "latent_error": [
                        error(a.latents, b.latents) for a, b in zip(packed, dense)
                    ],
                }
            )
            assert all(torch.isfinite(s.latents).all() for s in packed + dense)
            print(
                scenario,
                "step",
                n,
                "max relative noise error",
                max(x["relative_rmse"] for x in metrics),
                flush=True,
            )
            save()
        row["images"] = []
        for i, (a, b) in enumerate(zip(packed, dense)):
            torch.save(
                {"dense": b.latents.cpu(), "mixfusion": a.latents.cpu()},
                args.output / f"{scenario}-{i}-latents.pt",
            )
            with context():
                got = pipeline.post_decode(a).output.float().cpu()
                ref = pipeline.post_decode(b).output.float().cpu()
            # Clamp to the display range before computing image PSNR.
            got = ((got + 1) / 2).clamp(0, 1)
            ref = ((ref + 1) / 2).clamp(0, 1)
            mse = (got - ref).square().mean().item()
            psnr = float("inf") if mse == 0 else float(-10 * np.log10(mse))
            row["images"].append(
                {
                    "sample": i,
                    "psnr_db": psnr,
                    "meets_prior_25db_gate": psnr >= 25,
                    "display_rmse": mse**0.5,
                }
            )
            for name, img in [("dense", ref), ("mixfusion", got)]:
                Image.fromarray(
                    (img[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                ).save(args.output / f"{scenario}-{i}-{name}.png")
            save()
        del dense, packed, pred_dense, pred_packed
        torch.cuda.empty_cache()
    destroy_model_parallel()
    destroy_distributed_environment()
    print("validation complete", flush=True)


if __name__ == "__main__":
    main()
