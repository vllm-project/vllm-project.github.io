---
layout: post
title: "Muse Glimmer 1.5 on vLLM: From DGX Spark to the Datacenter"
author: "vLLM Team and Inferact"
date: 2026-12-21 09:00:00 +0000
summary: "vLLM supports Meta's Muse Glimmer 1.5 from day 0, locally on DGX Spark and RTX 5090 and at scale on NVIDIA and AMD GPUs. With NVFP4 and DFlash2, one GB300 serves 9,919 output tokens/s at 128 concurrent requests."
image: /assets/figures/muse-glimmer-1-5/architecture.png
social_image: /assets/figures/muse-glimmer-1-5/architecture.png
tags:
  - model-support
  - performance
  - multimodal
  - speculative-decoding
---

<p align="center">
<picture>
<source media="(max-width: 560px)" srcset="/assets/figures/muse-glimmer-1-5/architecture-small.png">
<img src="/assets/figures/muse-glimmer-1-5/architecture.png" width="100%" alt="Muse Glimmer 1.5 on vLLM: 29.6B parameters and a 1M-token context. Three sliding-window layers and one global layer, repeated 13 times for 52 layers.">
</picture>
</p>

Meta released [Muse Glimmer 1.5](https://research.meta.ai/blog/muse-glimmer-1-5), a 30B multimodal model built for agentic work and coding on a single GPU, and vLLM supports it from day 0. It keeps the efficient architecture of Muse Glimmer 1.0 and makes a major leap in capability. At `xhigh` reasoning effort, Meta reports **74.1 on DeepSWE v1.1**, **65.0 on AutomationBench-AA** and **32.1 on OSWorld v2.1**, performance it says was previously possible only with hundreds of billions of parameters. Glimmer also gets there with fewer tokens, using shorter reasoning traces and fewer tool calls. It reads images and video, lets you set its reasoning effort from `low` to `xhigh`, and holds up to a million tokens of context. Meta releases it under Apache 2.0 in BF16 and two 4-bit checkpoints, each with a DFlash2 drafter for speculative decoding.

vLLM serves Muse Glimmer 1.5 wherever you want to run it: locally on an NVIDIA DGX Spark or a GeForce RTX 5090, and at scale on NVIDIA and AMD datacenter GPUs, with the same OpenAI-compatible API, tool calling, reasoning and DFlash2 speculative decoding on every one of them.

## TL;DR

- **Local AI on DGX Spark and RTX 5090.** The NVFP4 checkpoint (17.4 GB) and its DFlash2 drafter (1.9 GB) fit on one 32 GB RTX 5090 with room for the KV cache. For a single user, vLLM decodes **413.5 tokens/s on an RTX 5090** and **64.7 tokens/s on a DGX Spark**.
- **At scale on NVIDIA and AMD.** At 128 concurrent requests, one GPU serves **9,919 output tokens/s on GB300**, 8,805 on GB200 and **5,072 on AMD Instinct MI355X**.
- **DFlash2 that adapts to load.** For a single user on GB300, Glimmer advances 4.7 tokens per verification step (median of 31 runs). As the batch grows, vLLM checks fewer draft tokens per request, going from 15 to 3.
- **MXFP4 on AMD.** On MI355X, vLLM converts the NVFP4 checkpoint’s feed-forward layers to MXFP4 at load time, so AITER runs them in MXFP4.

We provide Docker images with Muse Glimmer 1.5 support: `vllm/vllm-openai:muse-glimmer-15` for NVIDIA (x86_64 and arm64) and `vllm/vllm-openai-rocm:muse-glimmer-15` for AMD. On NVIDIA Blackwell datacenter GPUs:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:muse-glimmer-15 meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --max-model-len auto --max-num-seqs 128 --generation-config auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "num_speculative_tokens": 15, "num_speculative_tokens_per_batch_size": [[1, 7, 15], [8, 31, 7], [32, 128, 3]]}'
```

On a DGX Spark, which shares its memory between the CPU and the GPU, cap vLLM's share of it:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:muse-glimmer-15 meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --max-model-len auto --max-num-seqs 64 --gpu-memory-utilization 0.7 --generation-config auto \
  --kernel-config '{"linear_backend_per_quant": {"nvfp4_w4a16": "humming"}}' \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "num_speculative_tokens": 15, "num_speculative_tokens_per_batch_size": [[1, 3, 15], [4, 15, 7], [16, 31, 3], [32, 64, 2]]}'
```

On AMD Instinct MI355X or MI350X:

```bash
docker run --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_ROCM_USE_AITER=1 \
  vllm/vllm-openai-rocm:muse-glimmer-15 meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --max-model-len auto --max-num-seqs 128 --generation-config auto \
  --attention-backend ROCM_AITER_FA \
  --quantization-config '{"targets": {"model.layers.*.mlp.*": "mxfp4"}}' \
  --kernel-config '{"linear_backend_per_quant": {"mxfp4": "aiter"}}' \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "num_speculative_tokens": 15, "num_speculative_tokens_per_batch_size": [[1, 3, 15], [4, 9, 7], [10, 128, 3]]}'
```

The release images include [Glimmer support](https://github.com/vllm-project/vllm/pull/75696) and the [decoder optimizations](https://github.com/vllm-project/vllm/pull/76086). See the [vLLM recipe](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B) for other configurations.

## Model Architecture

Muse Glimmer 1.5 keeps the architecture of Muse Glimmer 1.0.

| Item | Details |
| --- | --- |
| **Parameters** | 29.6B, including a 1.8B ViT-G/14 encoder for images and video |
| **Layers** | 52: three sliding-window layers (2,048 tokens) and one global layer, repeated 13 times |
| **Attention** | 32 query heads and 2 KV heads, with a learned gate on the attention output |
| **Context** | 1M tokens |
| **Checkpoints** | BF16, NVFP4 and INT4, each with a DFlash2 drafter; vLLM serves BF16 and NVFP4 |

Only the 13 global layers keep keys and values for the whole context, and each keeps just 2 KV heads, so long contexts stay cheap. Meta reports that the NVFP4 weights plus a 4-bit KV cache for a full 1M-token context take about 22 GiB.

## Serving Muse Glimmer 1.5 in vLLM

**DFlash2 speculative decoding.** A small DFlash2 drafter reads Glimmer's hidden states and proposes 15 tokens at once. Glimmer checks all of them in one forward pass and keeps the correct prefix plus one token of its own. Checking 15 drafts per request is cheap for one user, but at 128 requests it would mean 2,048 positions per step. vLLM's `num_speculative_tokens_per_batch_size` verifies fewer drafts as the batch grows, so each request gets the most out of DFlash2 at every load.

<p align="center">
<picture>
<source media="(max-width: 560px)" srcset="/assets/figures/muse-glimmer-1-5/verification-small.png">
<img src="/assets/figures/muse-glimmer-1-5/verification.png" width="100%" alt="For GB200, GB300 and RTX 5090, the target checks 15 predictions per request at batch sizes 1 to 7, seven at 8 to 31 and three at 32 to 128.">
</picture>
</p>

*Figure 1. How many drafts Glimmer verifies per request on GB200, GB300 and RTX 5090. DGX Spark and MI355X use their own schedules, shown in the commands above.*

**A leaner decoder.** Most of the work went into the decoder itself:

- **Fewer, fused kernels.** The query, key, value and gate projections run as one matrix multiplication. Normalization, rotary embeddings, the attention gate and NVFP4 quantization run fused with the operations around them.
- **Graphs without `torch.compile`.** vLLM replays each decode step as one CUDA or HIP graph without compiling the model. On MI355X, worker startup fell from 96 to 39 seconds.

Compared with [upstream vLLM](https://github.com/vllm-project/vllm/commit/5abeebdb5b181f4c625f00d58ae0cabb58c179d0) using the same DFlash2 schedule, the decoder changes made single-user decoding 29% faster on GB200 and 22% faster on GB300. Throughput at 128 requests rose by 14% and 17%, respectively.

**Reasoning, tool calls and video.** The `muse_glimmer` parsers separate Glimmer's reasoning from its answer and return tool calls as structured `tool_calls`. vLLM samples video frames the way Glimmer's own processor does, so video works without extra flags.

## Performance

We ran the same mix of coding and math prompts on one GPU at a time, with DFlash2, medium reasoning effort and a 1,024-token output limit. All five systems serve the NVFP4 checkpoint.

| GPU | One user, decode | 32 requests, total | 64 requests, total | 128 requests, total |
| --- | ---: | ---: | ---: | ---: |
| GB200 | 838.9 | 4,995 | 7,291 | 8,805 |
| GB300 | 804.3 | 5,850 | 7,728 | 9,919 |
| MI355X (MXFP4 MLPs) | 548.1 | 3,091 | 3,956 | 5,072 |
| DGX Spark | 64.7 | 393 | 492 | — |
| RTX 5090 | 413.5 | 1,454 | — | — |

*Median output tokens/s. The first column measures decode speed after the first token. The others measure total output across all requests, including time spent processing prompts. The RTX 5090 ran at a 400 W power limit.*

<iframe class="vllm-embed" src="/assets/interactive_pages/muse-glimmer-1-5-throughput.html" title="Muse Glimmer 1.5 NVFP4 per-user and aggregate throughput with DFlash2 on GB200, GB300, MI355X with MXFP4 MLPs, DGX Spark and RTX 5090" loading="lazy" scrolling="no" style="display:block; width:100%; height:660px; border:0; overflow:hidden;"></iframe>

*Figure 2. Aggregate output throughput against per-user decode speed on one GPU, one point per concurrency. Pick a GPU and a concurrency, or [open it full-screen](/assets/interactive_pages/muse-glimmer-1-5-throughput.html).*

**On your desk.** A single RTX 5090 serves 16 concurrent requests at about 120 tokens/s each, and a DGX Spark serves 492 tokens/s across 64 requests.

**In the datacenter.** One GB300 gives a single user 804 tokens/s. At 64 concurrent requests, each user still gets 213 tokens/s, for 7,728 tokens/s in total.

**Accuracy.** Across five passes over the 198 GPQA Diamond questions, Glimmer scored 87.6% on GB200, 88.0% on GB300 and 87.1% on MI355X.

## Usage

The server exposes an OpenAI-compatible API. For coding and tool use, Meta recommends `high` or `xhigh` reasoning effort:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[{
        "role": "user",
        "content": (
            "My dashboard counts a $120 annual subscription as $120 per month. "
            "Write a Python function that returns the monthly cost in cents, "
            "with a regression test for this case."
        ),
    }],
    reasoning_effort="high",
    temperature=1.0,
    top_p=0.95,
    extra_body={"top_k": 64},
)
print(response.choices[0].message.content)
```

To give Glimmer tools, pass their schemas in `tools`; it returns function calls in `message.tool_calls`.

## Acknowledgements

Thanks to the Meta team for releasing Muse Glimmer 1.5 and its DFlash2 drafters; to the FlashInfer and AITER teams for the kernels this support builds on; and to the vLLM community, including the contributors who brought [Glimmer support](https://github.com/vllm-project/vllm/pull/75696) to vLLM.
