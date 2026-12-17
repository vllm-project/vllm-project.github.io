---
layout: post
title: "Introducing vLLM-Omni TorchTPU: Image and Video Generation on Cloud TPU"
author: "Google and Inferact Teams"
summary: "vllm-omni-torchtpu is the Google Cloud TPU platform plugin for vLLM-Omni. It serves FLUX, Qwen-Image, Wan, and LTX-2 on Cloud TPU v7x with Pallas attention, sequence and CFG parallelism, and opt-in compilation for FLUX, Qwen-Image, and Wan."
image: /assets/figures/2026-12-16-vllm-omni-torchtpu/hero.png
social_image: /assets/figures/2026-12-16-vllm-omni-torchtpu/hero.png
tags:
  - hardware
  - multimodal
  - vllm-omni
  - diffusion
---

<p align="center">
<picture>
<img src="/assets/figures/2026-12-16-vllm-omni-torchtpu/hero.png" width="100%">
</picture><br>
</p>

Today we're introducing [vllm-omni-torchtpu](https://github.com/vllm-project/vllm-omni-torchtpu/tree/releases/v0.34.0) 0.34.0, the Google Cloud TPU platform plugin for [vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni extends vLLM to omni-modality models across text, image, video, and audio, and this plugin brings that serving stack to Cloud TPU. `vllm-omni-torchtpu` builds on Google's [TorchTPU](https://developers.googleblog.com/torchtpu-running-pytorch-natively-on-tpus-at-google-scale/) stack and [vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu), continues the TPU support from our [October 2026 vllm-torchtpu launch post](https://vllm.ai/blog/2026-10-20-vllm-torchtpu), and aims to match vLLM-Omni's model coverage on TPU.

This first release lays the foundation for TPU support on vLLM-Omni. vLLM-Omni's pipelines and schedulers now run unmodified on TPU v7x (Ironwood) without changes to the model code, with diffusion stage support for four key model families: FLUX, Qwen-Image, Wan, and LTX-2. Inference acceleration is driven by Pallas attention kernels, opt-in compilation, and parallel execution scalable up to 8 TPU v7x devices on a single host. You can install it with `pip` or pull the release image from Docker Hub.

## Supported Models

This release validates image and video models from four families on TPU v7x.

| Task | Models | PR CI | Nightly |
| ----- | ----- | ----- | ----- |
| Text-to-image | FLUX.1 schnell | Yes | Yes |
| Text-to-image | FLUX.1 dev, FLUX.2 klein 4B, Qwen-Image | No | Yes |
| Image editing | Qwen-Image-Edit | Yes | Yes |
| Image editing | Qwen-Image-Edit-2511 | No | Yes |
| Text-to-video | Wan 2.1 T2V 1.3B | Yes | Yes |
| Text-to-video | Wan 2.1 T2V 14B, LTX-2 | No | Yes |
| Image-to-video and VACE | Wan 2.1 (I2V 480P/720P, VACE 1.3B), Wan 2.2 (I2V A14B, TI2V 5B) | No | Yes |

The [Supported Models & Features](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/supported_models.md) page lists every validated checkpoint with its validation details.

## Getting Started

### Install

The plugin requires Python 3.12 on Cloud TPU v7x.

```sh
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  "vllm-torchtpu==0.34.0" "vllm-omni-torchtpu==0.34.0"
```

Install `vllm-torchtpu` and `vllm-omni-torchtpu` at the same version. Both patch vLLM at runtime, so they must be built for the same vLLM release. The PyTorch CPU index keeps CUDA wheels off your TPU host.

You can also pull the release image from [Docker Hub](https://hub.docker.com/r/vllm/vllm-omni-torchtpu/tags):

```sh
docker pull vllm/vllm-omni-torchtpu:v0.34.0
```

The [installation guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/installation.md) covers `pip` and plugin settings.

### Serve a Model

This command serves Wan2.2 image-to-video on a `v7x-8` host (8 devices). It splits the work with CFG and Ulysses parallelism (explained in [Parallelism](#parallelism) below).

```sh
vllm serve Wan-AI/Wan2.2-I2V-A14B-Diffusers --omni \
  --cfg-parallel-size 2 --ulysses-degree 4 \
  --stage-init-timeout 600 --init-timeout 1800 --port 8000
```

### Send a Request

This request generates a video from a local `input.png` through the `/v1/videos/sync` endpoint.

```sh
curl -s http://localhost:8000/v1/videos/sync \
  -F "prompt=A serene cinematic drone shot gliding smoothly over ancient snow-covered pagodas in the mist, golden sunrise reflections on river ice, photorealistic, 4k" \
  -F "input_reference=@input.png" \
  -F "width=832" \
  -F "height=480" \
  -F "num_frames=81" \
  -F "fps=16" \
  -F "num_inference_steps=40" \
  -F "guidance_scale=5.0" \
  -F "seed=42" \
  -o output.mp4
```

TPU compiles the model on the first request at each new resolution, frame count, or step count. Send one warm-up request before you measure latency. The [TPU v7x serving recipes](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/v7x_recipes.md) cover FLUX, Qwen-Image, Wan, and LTX-2.

## How It Works

The plugin is an out-of-tree platform plugin for vLLM-Omni. It sits on top of `vllm-torchtpu-core`, which provides the TPU platform for vLLM. vLLM-Omni detects the plugin automatically once you install it.

vLLM-Omni's diffusion engine, workers, model runner, schedulers, and OpenAI-compatible API server all run unmodified. The plugin supplies the TPU-specific layer underneath them: TPU attention, Pallas kernels, and distributed setup. The [plugin overview](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/omni_plugin.md) documents the details and environment variables.

## Kernels and Compilation

The plugin uses custom Pallas kernels for diffusion operations that benefit from hand-tuning on TPU. Two examples:

* Pallas flash attention is the default diffusion attention backend. PyTorch SDPA is the fallback.
* A fused QK-norm and RoPE kernel for Wan.

Models run in eager mode by default. To compile the FLUX, Qwen-Image, and Wan transformers with `torch.compile`, set `VLLM_OMNI_COMPILE`:

```sh
export VLLM_OMNI_COMPILE=regional  # or full
```

Compilation for LTX-2 is on the roadmap. The [feature support matrix](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/supported_models.md#feature-support) shows how to enable each feature and how it is validated.

## Parallelism

Serving scales to up to 8 devices on a single TPU v7x host. Multi-host serving isn't supported yet.

| Dimension | What it splits | Flag |
| ----- | ----- | ----- |
| Tensor parallelism (TP) | Model weights across devices | `--tensor-parallel-size` |
| CFG parallelism | Conditional and unconditional guidance passes | `--cfg-parallel-size` |
| Ulysses sequence parallelism | Sequence, with attention heads exchanged across devices | `--ulysses-degree` |
| Ring attention | Sequence, with key and value blocks passed around a ring | `--ring-degree` |

CFG stands for classifier-free guidance. The [parallelism guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/parallelism.md) lists the validated layouts for each model.

## Testing

Every pull request is automatically tested on TPU v7x within our CI pipeline. It also runs nightly single-chip and multichip jobs. Outputs are verified against reference results from diffusers across both test suites. For complete details, see the [testing guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/testing.md).

## What's Next

We want to support more popular models on TPU, such as MiniMax-H3 and HunyuanVideo 1.5. This work is directly driven by ongoing development in our codebase and tracked in our [project roadmap](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/ROADMAP.md):

* Multi-host serving beyond a single TPU v7x host.
* Diffusion serving recipes for TPU v6e.
* `torch.compile` for LTX-2.
* Shape bucketing, TeaCache and Cache-DiT caching after quality checks, and FP8 support.
* Support for speech models.

## Try It Out

* [vllm-omni-torchtpu repository (releases/v0.34.0)](https://github.com/vllm-project/vllm-omni-torchtpu/tree/releases/v0.34.0)
* [Installation Guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/installation.md)
* [TPU v7x Diffusion Serving Recipes](https://github.com/vllm-project/vllm-omni-torchtpu/blob/releases/v0.34.0/docs/v7x_recipes.md)
* [Docker Hub (vllm/vllm-omni-torchtpu tags)](https://hub.docker.com/r/vllm/vllm-omni-torchtpu/tags)
* [Introducing vLLM TorchTPU (October 20, 2026)](https://vllm.ai/blog/2026-10-20-vllm-torchtpu)

If you have questions or want to get involved, find us in `#sig-tpu` and `#sig-omni` on the [vLLM Developer Slack](https://slack.vllm.ai).
