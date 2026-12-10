---
layout: post
title: "How vLLM and NVIDIA NIM Accelerate Open Model Inference"
author: "NVIDIA NIM Team and vLLM Team"
date: 2026-12-09 00:00:00 +0000
summary: "vLLM powers NVIDIA NIM deployments for a wide range of open models, with validated profiles for NVIDIA GPUs and Kubernetes deployment options through NVIDIA Dynamo."
image: /assets/figures/2026-12-09-vllm-nim/hero_vllm_nim.png
social_image: /assets/figures/2026-12-09-vllm-nim/hero_vllm_nim.png
tags:
  - ecosystem
  - large-scale-serving
---

vLLM powers NVIDIA NIM deployments for a wide range of open language and vision-language models, including NVIDIA Nemotron 3.5 Super VL, MiniMax-M3, Qwen3.8-Flash-Next, and Kimi K3. NVIDIA NIM packages vLLM with validated profiles for specific models and GPUs, so developers can start with a tuned serving configuration when a compatible optimized profile is available.

![vLLM and NVIDIA NIM: accelerating open model inference from vLLM Recipes to validated NIM profiles and enterprise deployment](/assets/figures/2026-12-09-vllm-nim/hero_vllm_nim.png)

## Community recipes and joint engineering efforts

When open model weights land, the hard question every team asks next is: how do I run and serve this model, on my hardware, for my workload efficiently? Answering it has traditionally meant reading a model card, guessing at engine flags, benchmarking, and repeating until the numbers look acceptable.

Through [vLLM Recipes](https://recipes.vllm.ai/), the community maintains structured, per-model serving guides that specify the exact configuration for a given model and hardware target, covering NVIDIA H100, H200, B200, B300, and Grace Blackwell systems. Each recipe captures what actually matters in practice: the quantization format, parallelism strategy, context length, whether speculative decoding applies, and whether prefill and decode should be disaggregated. Developers pick a model and a hardware target and copy the vllm serve command that runs. The recipes are also published as machine-readable JSON so tools and agents can consume them directly, and [serve\_with\_recipe.sh](https://github.com/vllm-project/vllm/blob/main/tools/recipes/README.md) fetches the current recipe at runtime and launches the engine in one step.

Much of the performance those recipes encode comes from joint engineering efforts between vLLM and NVIDIA engineering teams. Enabling NVIDIA Blackwell in vLLM spanned [more than a hundred pull requests](https://vllm.ai/blog/2025-10-09-blackwell-inferencemax) developed with NVIDIA engineers: FlashInfer kernels for FP8 attention and NVFP4 GEMMs, MoE backends, FP8 KV cache, async scheduling, and disaggregated serving. The result is that a recipe calling for NVFP4 on a B200 is not an aspiration. It is a tested path built on kernels both teams worked on together.

## Packaging vLLM recipes as NVIDIA NIM profiles

Performance-optimized NVIDIA NIM microservices build on vLLM and its community recipes, turning tested serving configurations into defaults. An automated optimization workflow starts with vLLM engine defaults, existing NIM profiles, and published recipes, tunes each model and GPU combination, and ships the result as a validated NIM profile developers can use out of the box.

![Diagram showing engine defaults, an existing NIM profile, and vLLM recipes feeding an optimization search that produces a validated NIM profile and tuned deployment, with findings contributed upstream](/assets/figures/2026-12-09-vllm-nim/vllm_nim_recipe_pipeline_nvidia.png)

At startup, vLLM-based NIM uses [hardware-aware profile selection](https://docs.nvidia.com/nim/large-language-models/latest/deployment/model-profiles-and-selection.html) to choose a profile for the detected hardware and launch vLLM with that profile’s settings. When a compatible optimized profile is available, NIM can select it automatically. NVIDIA publishes [verified configurations](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html) by model, GPU, precision, and tensor parallelism.

## Scaling and enterprise deployment options

An interactive assistant and a batch generation service can need different vLLM settings for the same model. Disaggregated deployments also need to place and scale separate prefill and decode workers. NVIDIA Dynamo extends the approach to Kubernetes, where teams can start with [tuned deployment manifests](https://docs.nvidia.com/dynamo/kubernetes-deployment/deploy-models/model-deployment-guide) for their model, engine, and hardware. Dynamo can orchestrate vLLM workers across nodes and profile the model on the available cluster hardware to help generate a deployment configuration when no recipe matches.

Teams serving their own model weights can use the [model-free vLLM NIM container](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/collections/certified-nim-model-free/-) with model architectures supported by the vLLM version in the container. The container exposes an OpenAI-compatible API and vLLM’s native metrics, and developers can adjust [vLLM settings](https://docs.nvidia.com/nim/large-language-models/latest/reference/advanced-configuration.html) for their workloads.

For production, NVIDIA packages vLLM in validated NIM releases with [vulnerability scanning and remediation](https://docs.nvidia.com/nim/large-language-models/latest/about-nim-llm/enterprise-grade.html). [Production Branch images](https://docs.nvidia.com/nim/large-language-models/latest/about-nim-llm/nim-offerings.html) offer a fixed software baseline and monthly security fixes for regulated environments. NIM Certified Production Branch requires an active [NVIDIA AI Enterprise subscription](https://docs.nvidia.com/ai-enterprise/planning-resource/licensing-guide/latest/licensing.html), which includes enterprise support.

## Contributing back to vLLM

The work flows back upstream. Validating NIM profiles across supported NVIDIA GPUs helps the teams find issues in vLLM and identify serving settings that work well in practice. Contributing engine fixes to vLLM and sharing tested configurations through vLLM Recipes gives the community a better starting point for the next open model launch.

## Get started

- **Serve directly with vLLM.** Browse [vLLM Recipes](https://recipes.vllm.ai/) for a serving command tuned for your model and hardware, or use the [recipe launcher](https://github.com/vllm-project/vllm/blob/main/tools/recipes/README.md) to fetch and run it.
- **Deploy with NVIDIA NIM.** Check the [NIM support matrix](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html) for validated profiles or use the [model-free vLLM NIM container](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/collections/certified-nim-model-free/-) to serve your own weights.
