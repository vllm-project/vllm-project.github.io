---
layout: post
title: "Scaling Vision Understanding on AWS Trainium with vLLM"
author: 
summary: "How vLLM-Neuron uses an on-device encoder cache, fully disaggregated encoder-prefill-decode serving, and video sharding to increase Qwen3-VL throughput and serve hour-long videos on AWS Trainium."
image: /assets/figures/2026-12-23-scaling-vision-understanding-trainium/vlm-serving-pipeline.png
social_image: /assets/figures/2026-12-23-scaling-vision-understanding-trainium/vlm-serving-pipeline.png
tags:
  - multimodal
  - disaggregation
  - performance
  - hardware
---

Vision-language models (VLMs) can summarize a meeting, answer questions about a recording, or find a specific moment in hours of video. Serving these requests involves three stages. The vision encoder (E) turns frames into embeddings, prefill (P) processes those embeddings with the text prompt, and decode (D) generates the answer one token at a time.

Video makes the first two stages unusually large. In the one-minute benchmark, each video produces about 7,800 prompt tokens. In the long-video benchmark, each one-hour video produces about 240,000 prompt tokens. The longer request takes more time to encode and prefill, occupies more device memory, and can interrupt answers already being decoded on the same server. Users also tend to ask several questions about the same video, making repeated encoding unnecessary work.

In this post, we describe how [vLLM-Neuron](https://github.com/vllm-project/vllm-neuron) uses an on-device encoder cache, fully disaggregated encode-prefill-decode serving, and video sharding to improve throughput and serve videos up to one hour long on AWS Trainium.

<p align="center">
<img src="/assets/figures/2026-12-23-scaling-vision-understanding-trainium/vlm-serving-pipeline.png" alt="A video request passes through encode, an on-device encoder cache, prefill, and decode. A repeated question can reuse the cached video embeddings, fully disaggregated serving places each stage on separate servers, and long-context serving processes video one shard at a time." width="100%">
<br>
<em>Figure 1: The encode, prefill, and decode stages of VLM serving.</em>
</p>

vLLM-Neuron first addresses repeated work with an [on-device encoder cache](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/design/multimodal/on_device_encoder_cache.html). A repeated request can skip encoding, and prefill consumes the cached embeddings without moving them through host memory or making another device-side copy. For a one-minute video on a `trn2.48xlarge` Amazon Elastic Compute Cloud (Amazon EC2) instance, this cache increased throughput by about 6% on the initial request and by another 3% when the video was reused.

vLLM-Neuron extends this cache across the serving pipeline in two directions. A prefill server can read embeddings directly from an encoder server's cache, allowing encode, prefill, and decode to run in independently sized server pools. Video sharding also uses the cache to process long videos incrementally, making hour-long inputs practical without reducing the frame count or the number of tokens per frame.

## Reusing embeddings with the on-device encoder cache

Encoder caching is valuable because multimedia embeddings are large. [Qwen3-VL-32B](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking) turns the 30 frames sampled from a one-minute, 512 × 512 video into about 300 MB of embeddings. Each request can contain a different number of multimedia tokens at different positions in the prompt, so compiling a graph for every possible input arrangement is not practical. Gathering embeddings into a fixed-shape input on the host avoids that compilation problem, but costs about 300 ms per request on Neuron. The vLLM-Neuron [on-device encoder cache design](https://github.com/vllm-project/vllm-neuron/blob/main/docs/design/multimodal/on_device_encoder_cache.md) describes the cache architecture and its read and write paths in detail.

The vLLM-Neuron cache keeps this work on the device. The encoder graph writes embeddings in place into a preallocated buffer made of fixed-size blocks. Each item can occupy any available blocks, whether or not they are contiguous, so the cache does not require one large free region for every entry. The blocks also have stable addresses, which lets a disaggregated prefill server read them directly over RDMA instead of first copying each entry into a separate registered transfer buffer.

<p align="center">
<img src="/assets/figures/2026-12-23-scaling-vision-understanding-trainium/on-device-encoder-cache.png" alt="The encoder writes image and video embeddings into noncontiguous fixed-size blocks in device memory. During prefill, an NKI kernel gathers the blocks into the correct positions for each request." width="100%">
<br>
<em>Figure 2: The encoder writes embeddings into fixed cache blocks, and prefill gathers them into each prompt.</em>
</p>

At prefill time, the compiled graph receives the complete cache and a slot mapping with one integer for each prompt position. A [Neuron Kernel Interface](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html) (NKI) kernel uses that mapping to place every embedding at the correct position inside the graph. One compiled graph can therefore handle different numbers of images and videos at arbitrary prompt positions. vLLM-Neuron also makes the cache block size independent of the encoder's attention block size, reducing padding waste for small images.

## Separating encode, prefill, and decode

Encode and prefill are large bursts of computation. Decode is a longer sequence of small, repeated steps. When prefill and decode share a language-model server, each new prefill can pause the answers already being generated there. As concurrency rises and prefills arrive more often, these interruptions increase time per output token (TPOT) and can limit request throughput.

vLLM-Neuron supports separate prefill and decode servers for text models and extends the same split to VLMs by placing a separate encoder pool beside them. One router endpoint preprocesses each video once, selects a server for each stage, and returns the generated answer. Encoder servers run only the vision encoder, while prefill and decode servers run only the language model.

<p align="center">
<img src="/assets/figures/2026-12-23-scaling-vision-understanding-trainium/fully-disaggregated-epd.png" alt="A router sends each request through separate encoder, prefill, and decode server pools. NIXL transfers embeddings from the encoder cache to prefill and the KV cache from prefill to decode. A separate placement policy selects servers." width="100%">
<br>
<em>Figure 3: Fully disaggregated E-P-D serving with separate server pools and device-to-device transfers.</em>
</p>

After CPU preprocessing, embeddings and KV-cache data remain on the accelerators. A prefill server reads embeddings directly from the selected encoder server's cache, and a decode server reads the KV cache directly from the prefill server. Both transfers use NIXL. Placement is separate from data movement: the router coordinates the direct server-to-server transfers, while a placement policy chooses the servers. Deployments can supply a policy with `--placement-policy` or delegate placement to [llm-d's Endpoint Picker (EPP)](https://llm-d.ai/docs/dev/architecture/router/epp) without changing the transfer path.

We measured Qwen3-VL-32B on one `trn3.48xlarge` node with 64 concurrent users. Each user submitted a one-minute video containing about 7,800 prompt tokens and requested a 256-token answer. The E-PD configuration, labeled “2-way” in Figure 4, used four encoder servers and 12 combined prefill-decode servers. The fully disaggregated E-P-D configuration, labeled “3-way,” used three encoder, five prefill, and eight decode servers.

<p align="center">
<img src="/assets/figures/2026-12-23-scaling-vision-understanding-trainium/epd-performance.png" alt="For Qwen3-VL-32B at 64 concurrent users, fully disaggregated E-P-D serving increases throughput from 4.90 to 5.32 requests per second and reduces mean request time from 12.7 to 11.4 seconds." width="100%">
<br>
<em>Figure 4: Fully disaggregated serving improves throughput by 9% at 64 concurrent users.</em>
</p>

Separating prefill from decode increased throughput from 4.90 to 5.32 requests per second, a 9% gain, while mean request time fell from 12.7 to 11.4 seconds. The higher throughput reduced the serving cost per video by about 8%. This gain depends on sustained concurrency. At light load, the two-way deployment uses fewer server roles and avoids the KV-cache transfer, making it the simpler choice. The [E-P-D tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/tutorials/tutorial-epd-1e-1pd-xeypd.html) provides the full configuration under “Step 6: Split prefill from decode (xEyPzD).”

## Processing long video one shard at a time

A one-hour video produces about 240,000 prompt tokens in the long-video configuration. Serving engines ordinarily treat the complete video as one multimodal item: the vision encoder processes all frames in one pass, and all embeddings remain in memory until prefill consumes them. For 1,800 frames sampled at one frame every two seconds, the encoder graph required about 60 GB, or approximately 56 GiB, per NeuronCore. That exceeds the 36 GiB available on a Trainium3 NeuronCore, so the one-hour video could not run as a single request. Reducing the frame count or the number of tokens per frame would make it fit, but would also change the model input.

Video sharding avoids that tradeoff. The preprocessor divides the video into 64-frame shards and represents each shard as a separate multimodal item. The scheduler encodes a shard shortly before prefill reaches it, then releases that shard's cache blocks after prefill has consumed them. At most two 64-frame shards need to remain in the encoder cache. They occupy 0.63 GiB per NeuronCore, compared with 8.8 GiB for the embeddings from all 1,800 frames.

<p align="center">
<img src="/assets/figures/2026-12-23-scaling-vision-understanding-trainium/video-sharding.png" alt="A long video is split into shards. The server alternates encoding and prefilling each shard, freeing cache entries as prefill advances, and begins decode after the final shard." width="100%">
<br>
<em>Figure 5: Video sharding bounds memory use by encoding and prefilling the video incrementally.</em>
</p>

Sharding also reduces the resources needed by each replica. A server handling a ten-minute video requires four NeuronCores instead of 16, so one `trn3.48xlarge` node can run 16 servers instead of four and process four times as many videos concurrently. The transformation preserves the original token IDs, timestamps, and 3D positions for every frame. In our tests, a sharded ten-minute video produced the same output text as the unsplit request.

We measured one Qwen3-VL-32B server configuration at a time and estimated per-node throughput by multiplying server throughput by the number of replicas that fit on one `trn3.48xlarge` node. For ten-minute videos, estimated per-node throughput increased from 0.186 requests per second without sharding to 0.45–0.47 requests per second with sharding. This reduces the cost per video by about 60%. A one-hour video did not fit without sharding; with sharding, estimated throughput reached 0.0725 requests per second per node, or about 261 one-hour video requests per hour.

<p align="center">
<img src="/assets/figures/2026-12-23-scaling-vision-understanding-trainium/long-video-performance.png" alt="Video sharding increases ten-minute video throughput from 0.186 to 0.45–0.47 requests per second per node and enables one-hour videos at 0.0725 requests per second per node." width="100%">
<br>
<em>Figure 6: Estimated per-node Qwen3-VL-32B throughput, calculated from single-server measurements and the number of replicas that fit on one node.</em>
</p>

Set `"video_sharding": true` in `encoder_neuron_config` to enable this path. The [Qwen3-VL model recipe](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/model-recipes/qwen3-vl.html) lists the complete settings.

## Summary

vLLM-Neuron extends its on-device encoder cache across the VLM serving pipeline. Fully disaggregated E-P-D serving increased Qwen3-VL-32B throughput by 9% at 64 concurrent users on one `trn3.48xlarge` node. Video sharding increased estimated ten-minute video throughput from 0.186 to 0.45–0.47 requests per second per node and enabled one-hour video at an estimated 0.0725 requests per second per node, without dropping frames or multimedia tokens.
