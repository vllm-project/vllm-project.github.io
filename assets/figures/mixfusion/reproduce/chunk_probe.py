"""Chunk-size ablation on a pretrained DiT with synthetic fixed inputs.

This overrides only the adapter's exact common divisor in an isolated test.
It is NOT a public CLI configuration, an optimized flat baseline, or an image
quality benchmark. All three layouts retain full per-sample joint attention.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
    destroy_model_parallel,
    destroy_distributed_environment,
)
from vllm_omni.diffusion.forward_context import (
    ForwardContext,
    MixFusionStep,
    override_forward_context,
)
from vllm_omni.diffusion.hooks.mixfusion import apply_mixfusion
from vllm_omni.diffusion.mixfusion.chunked import ChunkedJointAdapter, _build_plan
from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import (
    QwenImageTransformer2DModel,
)
from model_probe import weights, error


class ExactDivisorAdapter(ChunkedJointAdapter):
    chunk_tokens = 1024

    def pack_inputs(self, module, bound, *, adapter_state):
        packed = super().pack_inputs(module, bound, adapter_state=adapter_state)
        if packed.plan.chunk_size != self.chunk_tokens:
            xs = bound.arguments[self.root.ragged_arg]
            assert all(x.shape[1] % self.chunk_tokens == 0 for x in xs)
            rows = [x[i : i + 1] for x in xs for i in range(x.shape[0])]
            old = packed.plan
            packed.plan = _build_plan(
                xs,
                rows,
                list(old.request_stream_lens["text"]),
                old.stream_padded_lens["text"],
                chunk_size=self.chunk_tokens,
                device=xs[0].device,
            )
            packed.adapter_state = (packed.adapter_state[0], packed.plan)
        return packed


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.bfloat16)
    config = OmniDiffusionConfig(
        model=str(args.model),
        enforce_eager=True,
        diffusion_attention_config={"default": {"backend": "FLASH_ATTN"}},
    )
    init_distributed_environment(
        1, 0, f"file:///tmp/mixfusion-chunks-{os.getpid()}", 0, backend="nccl"
    )
    initialize_model_parallel()
    vc = VllmConfig()
    kwargs = {
        k: v
        for k, v in json.loads(
            (args.model / "transformer/config.json").read_text()
        ).items()
        if not k.startswith("_")
    }
    kwargs.pop("pooled_projection_dim", None)
    with (
        set_current_vllm_config(vc),
        set_current_diffusion_config(config),
        torch.device("cuda"),
    ):
        model = QwenImageTransformer2DModel(config, **kwargs).eval()
    model.load_weights(weights(args.model / "transformer"))
    adapter = ExactDivisorAdapter(model._mixfusion_plan[""])
    apply_mixfusion(model, model._mixfusion_plan, adapter)
    gen = torch.Generator(device="cuda").manual_seed(6711)
    xs = [
        torch.randn(1, n, 64, device="cuda", generator=gen) for n in [4096, 3072, 3072]
    ]
    text = torch.randn(3, 128, 3584, device="cuda", generator=gen)
    mask = (
        torch.arange(128, device="cuda")[None, :]
        < torch.tensor([127, 112, 128], device="cuda")[:, None]
    )

    def run(g):
        adapter.chunk_tokens = g
        with (
            set_current_vllm_config(vc),
            set_current_diffusion_config(config),
            override_forward_context(
                ForwardContext(
                    omni_diffusion_config=config, mixfusion_step=MixFusionStep()
                )
            ),
        ):
            return model(
                hidden_states=xs,
                timestep=torch.tensor([0.5, 0.5, 0.5], device="cuda"),
                encoder_hidden_states=text,
                encoder_hidden_states_mask=mask,
                img_shapes=[(1, 64, 64), (1, 64, 48), (1, 48, 64)],
                txt_seq_lens=[128] * 3,
            )

    rows = {
        g: {"chunk_tokens": g, "chunk_rows": 10240 // g, "milliseconds": []}
        for g in [256, 512, 1024]
    }
    for g in rows:
        for _ in range(2):
            run(g)
    reference = run(1024)
    for r in range(6):
        # Rotate the order; exclude the first call after changing the layout,
        # so steady-state timings don't conflate chunk size and plan rebuild.
        order = [256, 512, 1024]
        order = order[r % 3 :] + order[: r % 3]
        for g in order:
            run(g)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = run(g)
            torch.cuda.synchronize()
            rows[g]["milliseconds"].append((time.perf_counter() - start) * 1000)
            rows[g]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            rows[g]["error_vs_gcd"] = [error(a, b) for a, b in zip(result, reference)]
            del result
    for row in rows.values():
        row["median_ms"] = float(np.median(row["milliseconds"]))
    result = {
        "source_sha": "f56cd7103dfbded4c39e1ffb5404b484fed376fa",
        "scope": "pretrained Qwen-Image DiT, fixed synthetic latents and text, one forward, no CFG or VAE; forced exact divisors; steady state after plan rebuild",
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "torch": torch.__version__,
        "image_tokens": [4096, 3072, 3072],
        "text_lengths": [127, 112, 128],
        "seed": 6711,
        "rows": list(rows.values()),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    destroy_model_parallel()
    destroy_distributed_environment()


if __name__ == "__main__":
    main()
