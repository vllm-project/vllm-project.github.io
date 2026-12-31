---
layout: post
title: 'Serving 4-Bit GLM-5.3-Flash and Kimi-K3 in Production on 640+ AMD Instinct™ MI300X GPUs'
author: Tesla and AMD
date: '2026-12-15'
math: true
summary: 'Tesla serves MXFP4 GLM-5.3-Flash and Kimi-K3 on 640+ AMD Instinct™ MI300X GPUs with disaggregated vLLM, at FP8-level accuracy with 31% more decode KV cache in our tests, after profiling-driven fixes that roughly halve long-context TTFT.'
description: 'Tesla serves MXFP4 GLM-5.3-Flash and Kimi-K3 on 640+ AMD Instinct™ MI300X GPUs with disaggregated vLLM, at FP8-level accuracy with 31% more decode KV cache in our tests, after profiling-driven fixes that roughly halve long-context TTFT.'
image: /assets/figures/2026-12-15-mxfp4-mi300x-production/glm-capacity-results.png
social_image: /assets/figures/2026-12-15-mxfp4-mi300x-production/glm-capacity-results.png
tags:
- models
- performance
- rocm
- amd
- quantization
- disaggregation
---

<style>
/* The website wraps each image in its own figure with an alt-text caption; keep only ours. */
.mxfp4-figure figure { margin: 0; }
.mxfp4-figure figure > figcaption { display: none; }
.mxfp4-figure > figcaption { font-size: 0.875em; line-height: 1.55; margin-top: 0.65rem; }
</style>

<div style="display: flex; flex-wrap: wrap; gap: 16px 48px; margin: 0 0 2rem;">
  <div style="flex: 1 1 260px;">
    <p style="margin: 0 0 8px; font-size: 0.8em; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #6b7280;">Tesla</p>
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0;">
      <a href="https://www.linkedin.com/in/viren-khandal/" aria-label="Viren Khandal on LinkedIn" style="flex: none; width: 56px; height: 56px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/viren-khandal-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/viren-khandal-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Viren Khandal</span>
      <a href="https://www.linkedin.com/in/viren-khandal/" aria-label="Viren Khandal on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0;">
      <a href="https://www.linkedin.com/in/mark-gerges-9899967a/" aria-label="Mark Gerges on LinkedIn" style="flex: none; width: 56px; height: 56px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/mark-gerges-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/mark-gerges-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Mark Gerges</span>
      <a href="https://www.linkedin.com/in/mark-gerges-9899967a/" aria-label="Mark Gerges on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0;">
      <a href="https://www.linkedin.com/in/reza-katebi/" aria-label="Reza Katebi on LinkedIn" style="flex: none; width: 56px; height: 56px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/reza-katebi-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/reza-katebi-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Reza Katebi</span>
      <a href="https://www.linkedin.com/in/reza-katebi/" aria-label="Reza Katebi on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
  </div>
  <div style="flex: 1 1 260px;">
    <p style="margin: 0 0 8px; font-size: 0.8em; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #6b7280;">AMD</p>
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0;">
      <a href="https://www.linkedin.com/in/mohitdeopujari" aria-label="Mohit Deopujari on LinkedIn" style="flex: none; width: 56px; height: 56px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/mohit-deopujari-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/mohit-deopujari-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Mohit Deopujari</span>
      <a href="https://www.linkedin.com/in/mohitdeopujari" aria-label="Mohit Deopujari on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0;">
      <a href="https://www.linkedin.com/in/anuyawelling" aria-label="Anuya Welling on LinkedIn" style="flex: none; width: 56px; height: 56px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/anuya-welling-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/anuya-welling-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Anuya Welling</span>
      <a href="https://www.linkedin.com/in/anuyawelling" aria-label="Anuya Welling on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
  </div>
</div>

<div style="margin: 0 0 2rem; padding: 12px 16px; border-left: 3px solid #0a66c2; background: rgba(127, 127, 127, 0.12); border-radius: 4px;">
  <p style="margin: 0 0 8px;"><strong>Acknowledgments</strong></p>
  <p style="margin: 0 0 8px;">The authors are deeply grateful to <strong>Ravi Gupta</strong> for the foundational work published in his AMD ROCm™ blog posts <a href="https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html" title="DI Series: Serve More Long-Context Sessions on MI300X and MI325X with 4-bit GLM-5.3-Flash at FP8 Accuracy">[1]</a> <a href="https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html" title="DI Series: Serving Kimi-K3 MXFP4 Wide-EP Disaggregated on AMD Instinct MI300X and MI325X">[2]</a>, and for his expert guidance in turning those recipes into production-ready serving.</p>
  <p style="margin: 0 0 8px;">We thank <strong>Mir Ali</strong> for establishing the AgentX benchmarking methodology and accuracy tests that let us measure performance at every step and carry the improvements through to production.</p>
  <p style="margin: 0;">We also thank the vLLM, AITER and MoRI communities for their reviews and upstream support.</p>
  <div style="display: flex; flex-wrap: wrap; gap: 8px 40px; margin-top: 14px;">
    <div style="display: flex; align-items: center; gap: 12px;">
      <a href="https://www.linkedin.com/in/ravi-g-a717b157" aria-label="Ravi Gupta on LinkedIn" style="flex: none; width: 48px; height: 48px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/ravi-gupta-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/ravi-gupta-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Ravi Gupta</span>
      <a href="https://www.linkedin.com/in/ravi-g-a717b157" aria-label="Ravi Gupta on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
    <div style="display: flex; align-items: center; gap: 12px;">
      <a href="https://www.linkedin.com/in/alimirmustafa" aria-label="Mir Ali on LinkedIn" style="flex: none; width: 48px; height: 48px; border-radius: 50%; background-color: rgba(127, 127, 127, 0.25); background-image: url('/blog-assets/figures/2026-12-15-mxfp4-mi300x-production/authors/mir-ali-v2.jpg'), url('/assets/figures/2026-12-15-mxfp4-mi300x-production/authors/mir-ali-v2.jpg'); background-size: cover; background-position: center;"></a>
      <span>Mir Ali</span>
      <a href="https://www.linkedin.com/in/alimirmustafa" aria-label="Mir Ali on LinkedIn" style="display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; border-radius: 3px; background: #0a66c2; color: #fff; font: 700 11px/1 Arial, Helvetica, sans-serif; text-decoration: none;">in</a>
    </div>
  </div>
</div>

**Summary:** Tesla serves two families of large mixture-of-experts (MoE) models, GLM-5.3-Flash and Kimi-K3, from their 4-bit MXFP4 checkpoints on AMD Instinct™ MI300X GPUs with vLLM. MI300X runs FP8 and BF16 matrix instructions, and on it MXFP4 is a storage format, so the same checkpoint is run two ways. The prompt-processing phase (prefill) computes on exact 8-bit copies of the 4-bit weights. The token-generation phase (decode) keeps the weights in 4 bits, which leaves more GPU memory for conversation state.

* **In production.** GLM-5.3-Flash runs on 30+ eight-GPU MI300X nodes (240+ GPUs in 15+ serving pools), and Kimi-K3 family models run on 50+ MI300X nodes (400+ GPUs). The GLM-5.3-Flash fleet serves **500+ concurrent long-context agentic sessions**, has room for more than 1,000 at peak, and generates **30K+ output tokens/s** in total while keeping conversations interactive at **over 40 tok/s per user** with low tail TTFT and inter-token latency.
* **4 bits at 8-bit accuracy.** In our tests on MI300X, the 4-bit checkpoint matches the 8-bit (FP8) checkpoint on GSM8K (97.35% against 97.19%) and answers all 178 long-context recall probes identically, while leaving **31% more memory per GPU for conversation state**.
* **Four profiling-driven fixes.** In these tests, for GLM-5.3-Flash, the time to the first token of a 128K–512K-token prompt fell **2.0–2.2×** and generation became **18–53%** faster. For the 2.8-trillion-parameter Kimi-K3.1-Pro on 32 MI300X GPUs, generation became **49–100%** faster and the slowest 1% of gaps between tokens at 256K became **13.9×** shorter.

This post first previews the ideas behind the deployment, drawn from two AMD ROCm blog posts [[1]](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html) [[2]](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html), and then covers what Tesla changed to run it in production. Each section links to the ROCm posts, code and pull requests for the full details.

## Terms used in this post

| Term | Meaning |
| --- | --- |
| Prefill, decode | The two phases of serving a request. Prefill reads the whole prompt at once and is limited by compute. Decode then generates one token per step and is limited by memory. |
| TTFT | Time to first token: how long a user waits before the answer starts. It is dominated by prefill. |
| TPOT, ITL | Time per output token and inter-token latency: how quickly the answer streams once it starts. |
| KV cache | The per-request memory of everything the model has read so far. It grows with context length and competes with the model weights for GPU memory. |
| P/D disaggregation | Running prefill and decode on separate nodes. 1P1D means one prefill node and one decode node; 2P2D means two of each. |
| TP, DP, EP, PP | Ways to split a model across GPUs: tensor parallelism splits each layer, data parallelism runs independent replicas, expert parallelism spreads the MoE experts, and pipeline parallelism splits the layers across nodes. TP4 × DP2 means two replicas of four GPUs each. |
| MXFP4, FP8, BF16 | 4-bit, 8-bit and 16-bit number formats. MI300X has matrix instructions for FP8 and BF16; on it, MXFP4 is a storage format. |
| GEMM | General matrix multiply, the core operation of every linear layer. |
| HBM | The GPU's high-bandwidth memory: 192 GB per MI300X. |
| XGMI, RoCEv2, RDMA | The GPU-to-GPU links inside a node, the Ethernet fabric between nodes, and direct memory-to-memory transfers over that fabric. |
| AITER, FlyDSL, MoRI | AMD's library of tuned GPU kernels for AMD ROCm software, the language some of those kernels are written in, and AMD's communication library. MoRIIO is the part of MoRI that moves caches from prefill to decode. |
| AgentX, NIAH | A benchmark harness in [ROCm/MAD](https://github.com/ROCm/MAD) that replays recorded multi-turn coding-agent sessions from SemiAnalysis's InferenceX traces, and needle-in-a-haystack tests that check whether a model can recall a fact buried deep in a long prompt. |

## The models, and why memory is the limit

Both model families mix two kinds of attention layer with a large MoE block:

* **Multi-head Latent Attention (MLA)** layers keep a compressed KV cache that grows with every token in the conversation. In both models, an indexer (DeepSeek Sparse Attention) picks the 2,048 most relevant earlier positions for each new token, so attention cost stays bounded even at very long context.
* **Kimi Delta Attention (KDA)** layers keep a fixed-size recurrent state instead, which does not grow with context.
* **MoE layers** send each token to a few of many expert networks. Experts hold most of the model's weights.

| | GLM-5.3-Flash | Kimi-K3.1-Pro |
| --- | --- | --- |
| Layers | 45: 34 KDA and 11 MLA | 93: 69 KDA and 24 MLA |
| Routed experts | 288; each token uses 8, plus one shared expert | 896 |
| Size in MXFP4 | 173 GiB (306 GiB in FP8) | 1,454 GiB, about 2.8T parameters |
| Extra | One multi-token prediction (MTP) layer drafts an extra token per step | |

For long agentic sessions, memory is the constraint, not compute. Every concurrent session holds its own KV cache on the decode GPU, and every byte used by weights is a byte that cannot hold sessions. For Kimi-K3, the weights alone almost fill a node: 1,454 GiB of checkpoint against about 1,504 GiB of usable HBM on an eight-GPU MI300X node. The ROCm Kimi-K3 post [[2]](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html) works through this arithmetic and shows why at least two nodes per phase (2P2D) are needed just to leave room for KV cache.

## Why prefill and decode run on separate nodes

Prefill and decode behave very differently. Prefill processes thousands of prompt tokens at once, in bursts, and is limited by compute. Decode produces one token per step, steadily, and is limited by memory bandwidth and capacity. On shared GPUs, a burst of prefill work stalls every session that is decoding. P/D disaggregation runs the two phases on separate nodes, so that each can use its own parallel layout and weight format, and the fleet can add prefill or decode capacity independently.

The price is a handoff: when prefill finishes, the request's state must move to the decode node over RDMA. For these hybrid models, that state has three parts: the MLA KV cache, the indexer's keys, and the KDA recurrent state. A pure-attention model never has to move a recurrent state. The ROCm Kimi-K3 post [[2]](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html) describes two concurrency bugs this exposed, a cache write race and a recycled KDA state, and how both were fixed before any performance number was accepted.

The serving unit for GLM-5.3-Flash is one eight-GPU prefill node and one eight-GPU decode node (1P1D). For Kimi-K3.1-Pro, it is two prefill nodes and two decode nodes, with each model copy split across the two nodes of a phase (PP2 × TP8, with the experts spread over eight GPUs). A router in front pins each session to one decode replica, so that later turns can reuse the cached start of the conversation.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/deployment-1p1d-v2.png" alt="1P1D deployment: both nodes load the 173 GiB MXFP4 checkpoint; the prefill node converts experts exactly to FP8 128x128 blocks and runs FP8 MoE; MLA KV cache, DSA indexer keys and KDA state cross to the decode node over MoRIIO RDMA READ; the decode node keeps experts 4-bit in the FlyDSL W4A16 kernel, freeing 15.5 GiB per GPU for KV cache." width="100%" loading="lazy">
  <figcaption><em>Figure 1. The baseline GLM-5.3-Flash serving unit. Both nodes load the same MXFP4 checkpoint. Prefill runs the experts as exact FP8 blocks, the three kinds of request state cross to decode over RDMA, and decode keeps the experts in 4 bits. In production, the prefill node uses the TP4 × DP2 layout of fix 1 below instead of EP8.</em></figcaption>
</figure>

## Running 4-bit weights on a GPU without 4-bit matrix instructions

MI300X (the CDNA 3 architecture, `gfx942`) multiplies FP8 and BF16 matrices in hardware; on this GPU, MXFP4 is a storage format. This section previews how the ROCm GLM-5.3-Flash post [[1]](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html) gets the memory benefit of 4 bits without losing accuracy or speed.

### What MXFP4 stores

MXFP4, defined by the Open Compute Project's Microscaling specification, stores each weight in 4 bits: one sign bit, two exponent bits and one mantissa bit (the `e2m1` format). So each weight is one of only eight magnitudes, 0, 0.5, 1, 1.5, 2, 3, 4 or 6, with a sign. To cover a wider range, every group of 32 consecutive weights shares one power-of-two scale $2^{e_g}$, stored in 8 bits. That works out to 4.25 bits per weight, about half of FP8.

Decoding the weights exactly inside the matrix kernel, just before the multiply, can keep both accuracy and 4-bit storage; the ROCm post covers the options in detail. The deployment here uses in-kernel decoding for the decode phase, and a different, exact trick for prefill.

### Every expert converts exactly to FP8

The trick for prefill is that, for this checkpoint, every 4-bit expert can be rewritten as FP8 without changing a single value. FP8 block quantization, which the FP8 checkpoint already uses, stores 8-bit values (`e4m3`: four exponent bits, three mantissa bits) with one scale for each 128 × 128 block. Such a block of an MXFP4 matrix contains 512 groups, each with its own exponent $e_g$. Give the FP8 block the single scale $2^{e_{\max}-5}$, where $e_{\max}$ is the largest group exponent in the block. Then:

* The largest MXFP4 value, $6 \cdot 2^{e_{\max}}$, becomes $6 \cdot 2^{5} = 192$, which fits under the FP8 (`e4m3fnuz`) maximum of 240.
* The smallest nonzero value in a group, $0.5 \cdot 2^{e_g}$, becomes $2^{e_g - e_{\max} + 4}$. It stays a normal FP8 number (at least $2^{-7}$) as long as $e_{\max} - e_g \le 11$.
* MXFP4 values have one mantissa bit and FP8 values have three, so every value in between also fits exactly.

In words: the conversion is exact whenever the group scales inside a 128 × 128 block differ by at most a factor of $2^{11}$. That is a property of the checkpoint, not of the format, so it was checked for every block. Across all 37,152 routed-expert matrices (18.6 million blocks) of GLM-5.3-Flash, the largest spread is 8, and almost every block spans only one or two.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/scale-spread.png" alt="Histogram of the spread of group scale exponents inside each 128x128 block across all 37,152 routed-expert matrices of GLM-5.3-Flash; the maximum spread is 8, below the bound of 11 for exact FP8 conversion." width="100%" loading="lazy">
  <figcaption><em>Figure 2. How far the group scales inside each 128 × 128 block spread, over every routed-expert matrix of GLM-5.3-Flash. Exact conversion to FP8 holds up to a spread of 11.</em></figcaption>
</figure>

### One checkpoint, two execution modes

Because the conversion is exact, each phase can use the format that suits its bottleneck while both work from identical weights:

* **Prefill, which is limited by compute,** converts the routed and shared experts to FP8 blocks when the model loads (`VLLM_ROCM_MXFP4_MOE_FP8BLOCK=1`, `VLLM_ROCM_MXFP4_DENSE_FP8BLOCK=1`) and then runs the FP8 checkpoint's tuned kernels on MI300X's FP8 matrix units. The loader checks every converted value for exact equality.
* **Decode, which is limited by memory,** keeps the routed experts in 4 bits and decodes them to BF16 inside AITER's FlyDSL W4A16 MoE kernel (`AITER_FLYDSL_W4_FP4=1`); shared experts run as FP8 blocks. Decode weights shrink from 54.32 GiB to 38.84 GiB per GPU, and the freed 15.5 GiB becomes KV cache.

Model size decides whether the prefill trick fits in memory:

| Model and serving unit | Weights in MXFP4 | Prefill routed experts | Decode routed experts | Why |
| --- | --- | --- | --- | --- |
| GLM-5.3-Flash, 16 × MI300X (1P1D) | 173 GiB | Exact FP8 blocks | 4-bit FlyDSL W4A16 | The prefill node has room for the roughly 306 GiB FP8 form. |
| Kimi-K3.1-Pro, 32 × MI300X (2P2D, PP2 × TP8) | 1,454 GiB | 4-bit FlyDSL W4A16 | 4-bit FlyDSL W4A16 | The roughly 2.8 TiB FP8 form would take almost all of the prefill pair's 3,008 GiB of usable HBM, leaving no room for KV cache. Dense and shared layers still run as FP8 blocks. |

### Baseline: 4-bit against 8-bit on MI300X

With the standard 1P1D recipe and EP8 on both nodes ([ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288)), the MXFP4 checkpoint matches FP8 accuracy and leaves 31% more room for KV cache:

| MI300X, 1P1D, EP8 on both nodes | FP8 checkpoint | MXFP4 checkpoint |
| --- | --- | --- |
| KV cache per decode GPU (`gpu-memory-utilization 0.6`) | 3,708,131 tokens | 4,852,307 tokens (+31%) |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k), full set, strict match | 97.19% | 97.35% |
| Paired NIAH, 160 probes at 16K–128K and 18 at 241K–704K | 178 of 178 | 178 of 178, none answered differently |
| 256K-token prompt, 1K output, one request: TTFT / TPOT | 34.0 s / 10.61 ms | 33.9 s / 10.94 ms |
| 512K-token prompt, 1K output, one request: TTFT / TPOT | 74.2 s / 11.01 ms | 74.4 s / 11.29 ms |
| 72 concurrent sessions sharing a 480K-token prefix: sessions running on decode | 56 (the rest wait) | 72 |

TTFT is unchanged because prefill runs FP8 either way. Each output token takes 2.5–3.1% longer with 4-bit experts. AMD's profiling traced that gap to the 4-bit expert kernel itself, which leaves room for kernel tuning; it is not a limit of the format.

Profiling the whole model on MI300X showed bigger opportunities elsewhere: shared-expert GEMM shapes that were not yet in the tuning table, the Sparse-MLA attention kernels, and communication. The fixes below apply equally to the FP8 and MXFP4 checkpoints, so all results after this point compare MXFP4 configurations with each other.

## Four fixes found by profiling

We profiled the production configuration with PyTorch's profiler and per-kernel benchmarks on MI300X, for both GLM-5.3-Flash and Kimi-K3.1-Pro. Four bottlenecks stood out:

| Fix | What was wrong | What changed | Effect |
| --- | --- | --- | --- |
| 1. Tensor-parallel prefill | Each long prompt ran on a single GPU, and the attention kernel read the same data four times | Spread each prompt across four GPUs (TP4 × DP2) | GLM-5.3-Flash 256K TTFT: 32.5 s → 15.7 s |
| 2. Shared-expert GEMM tuning | Two GEMM shapes were missing from AITER's tuning table, so a default kernel configuration ran | Added 30 tuned entries | GLM-5.3-Flash decode about 11% faster |
| 3. Sparse-MLA kernels | Decode used the prefill kernel, which runs few workgroups at low concurrency | A decode kernel that splits the work 16 ways, plus faster Top-K and prefill tiling | GLM-5.3-Flash decode 12–14% faster |
| 4. Communication | Kimi-K3.1-Pro's cross-node traffic was using TCP instead of RoCEv2 | Corrected the RCCL transport setting | Kimi-K3.1-Pro cross-node transfers 18× faster |

For each fix below, we separate how much faster the operation became from how much that changed the whole model.

### 1. Tensor-parallel prefill, and a hidden 4× KV reload

With EP8 and DP8 on the prefill node, each prompt is processed by a single GPU. A 256K-token prompt takes 32.5 s while the other seven GPUs sit idle at low concurrency. Splitting prefill four ways with two replicas (**TP4 × DP2**) cuts that to 15.7 s. Decode stays at TP1 × DP8, which keeps eight independent replicas and avoids about 90 cross-GPU reductions per token (two in each of 45 layers). Because a decode replica still needs the whole KDA state, a MoRIIO extension gathers the pieces from the four prefill GPUs into one decode GPU (`GLM53_HETERO_TP_FANIN=1`, part of the TP4 × DP2 card in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288)).

Profiling showed a second, less obvious reason why TP4 helps so much. GLM-5.3-Flash has 64 MLA attention heads, and vLLM's sparse-attention kernel handles 16 heads per workgroup (`BLOCK_H=16`). With all 64 heads on one GPU, four workgroups each **read the same 2,048 selected KV vectors from HBM**, taking 58.0 ms per launch, a third (33.5%) of prefill GPU time. Under TP4, each GPU holds exactly 16 heads, so a single workgroup reads the data once, and the kernel takes 14.44 ms.

The trade-off is prefill concurrency. TP4 × DP2 gives a node two prefill replicas instead of eight, so EP8 is still the better layout when many long prompts arrive at once. In production, the fleet handles this by sizing prefill pools separately from decode pools.

### 2. Shared-expert GEMMs missing from the tuning table

AITER picks a kernel configuration for each matrix shape from a table of tuned entries. With `VLLM_ROCM_MXFP4_DENSE_FP8BLOCK=1`, the shared experts in all 46 GLM-5.3-Flash layers (45 transformer layers plus MTP) call AITER's `gemm_a8w8_blockscale` with two shapes: `gate_up_proj` (`N=24576, K=4096`) and `down_proj` (`N=4096, K=12288`). Neither was in the MI300X table (`a8w8_blockscale_tuned_gemm.csv`), so every batch size fell back to a default configuration: a 16 × 64 tile with no splitting along K.

* **Decode** (`M=2, N=4096, K=12288`): the default launches only about 32 workgroups on MI300X's 304 compute units, leaving about 90% of the GPU idle. It reads weights at 1.02 TB/s and takes 48.7 µs per layer, or 2.24 ms per token across 46 layers, about 15% of each decode step.
* **Prefill** (`M=4096`): the small decode-sized tile forces the same weights to be read from HBM over and over.

Without changing any kernel code, we tried all 16 of AITER's precompiled Composable Kernel candidates, with K split from zero to four times, and added 30 tuned entries for MI300X to the table. For decode, splitting K eight ways (`splitK=3`, meaning 2³ pieces) with 64-wide tiles launches 64 × 8 = 512 workgroups, enough to occupy all 304 compute units. The kernel then reads weights at **3.58 TB/s** and takes 14.2 µs per layer, **3.43× faster**. That saves 1.59 ms per token, about **11% of the whole decode step**. For prefill, a 128 × 128 tile makes the shared-expert GEMMs **2.87–3.13× faster**.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/shared-expert-splitk.svg" alt="Before: the default kernel for down_proj at M=2 uses 32 of 304 compute units, 48.7 microseconds per layer at 1.02 TB/s. After: splitK=3 with 64 N-tiles launches 512 workgroups on all 304 compute units, 14.2 microseconds per layer at 3.58 TB/s." width="100%" loading="lazy">
  <figcaption><em>Figure 3. The shared-expert <code>down_proj</code> GEMM during decode, before and after adding tuned entries for its shape.</em></figcaption>
</figure>

Kimi-K3.1-Pro had a similar gap elsewhere. vLLM splits the tokens of its `KimiRoutedInputLinear` projection, used in 92 layers, across eight GPUs only on AMD Instinct™ MI350 Series GPUs (`gfx950`). Enabling the same path on MI300X made that projection **2.38× faster** (249.2 → 104.7 ms per chunk).

### 3. Sparse-MLA attention for decode and prefill

Both model families use Sparse-MLA attention over the 2,048 positions the indexer selects. Profiling found three gaps in vLLM's ROCm implementation (`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`):

* **Decode used the prefill kernel (GLM-5.3-Flash).** With MTP, each decode step sends two query tokens per user, and these went to the prefill kernel, which launches one workgroup per query and head group. At one user, about 97% of MI300X sat idle. A two-stage decode kernel instead splits each query's 2,048 keys into 16 chunks of 128 and combines the partial results at the end. That gives 128 workgroups for a single user and fills all 304 compute units with two or three users. Kernel time fell from 300.5 to 48.3 µs per layer, **6.2× faster**. Moving the Top-K selection, a separate kernel, to AITER's assembly version (`aiter.top_k_per_row_decode`) cut it from 39.2 to 26.8 µs. Together these save about 1.5–2.0 ms per output token, **12–14% of the whole decode step**.
* **Prefill ran out of on-chip memory (both models).** Using one pipeline stage instead of two (`num_stages=2` → 1) stopped registers and local memory from spilling on the 512-wide KV tiles. That freed enough room to double the tile depth (`BLOCK_K` 16 → 32) and write results in place. Kernel time fell from 14.44 to 11.46 ms per launch, reading 3.00 TB/s from HBM.
* **Padded heads (Kimi-K3.1-Pro).** With TP8, each GPU holds 8 attention heads. vLLM's wrapper duplicated them to 16 (`repeat_interleave(2)`) before calling the kernel and then threw half of the output away. Letting the kernel handle 8 heads directly made Kimi's Sparse-MLA **1.77× faster in prefill** (216.4 → 122.5 ms) and **1.56× faster in decode** (134.8 → 86.4 µs per layer).

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/sparse-mla-splitk.svg" alt="Before: one workgroup per head group scans all 2,048 keys, 300.5 microseconds per layer with about 97% of compute units idle at concurrency 1. After: 16 parallel chunks of 128 keys plus a second-stage reduction, 48.3 microseconds per layer." width="100%" loading="lazy">
  <figcaption><em>Figure 4. Decode Sparse-MLA before and after the two-stage kernel. Splitting each query's 2,048 keys into 16 chunks gives 128 workgroups even for a single user.</em></figcaption>
</figure>

### 4. Compute against communication, inside and across nodes

Once the kernels were faster, communication became a larger share of each step.

* **Inside a node (GLM-5.3-Flash).** With TP1 × DP8, a 256K prefill spent 91.1% of GPU time computing and 8.9% in XGMI communication, the exchanges of tokens before and after each MoE layer. After moving to TP4 × DP2 and tuning the kernels, compute shrank about 3×, while TP4 added cross-GPU reductions of its own. On a 120K prompt, XGMI communication now takes **32.3%** of prefill time (2.46 of 7.60 s), and 15.8% of decode with eight streams.
* **Across nodes (Kimi-K3.1-Pro).** Each Kimi model copy spans two nodes, so activations cross between them at every step. Traces showed RCCL, AMD's collective communication library, moving 470 MB per 8K-token prefill chunk over plain TCP on `eth0`, at **2.12 GB/s** (221.3 ms per chunk). With `NCCL_NET_GDR_LEVEL=SYS` on these nodes, RCCL's PCIe peer check did not pass, and RCCL used TCP. Setting `NCCL_NET_GDR_LEVEL=0`, which turns off GPUDirect RDMA and stages data through host memory, brought up the 4 × 400G RoCEv2 links at **38.4 GB/s**. Transfer time per prefill chunk fell **18.1×** (221.3 → 12.2 ms, under 1.2% of the step), and the per-token round trip in decode fell **4.4×** (0.694 → 0.159 ms).
* **The prefill-to-decode handoff (both models).** GLM-5.3-Flash uses MoRIIO in READ mode, where the decode node pulls each finished request's state from the prefill node. Kimi-K3.1-Pro uses NIXL over UCX. In both cases, the handoff adds under 2% to TTFT, and decode keeps streaming smoothly during prefill bursts.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/compute-vs-comm.svg" alt="A: GLM-5.3-Flash prefill, TP1xDP8 is 91.1% compute and 8.9% XGMI; optimized TP4xDP2 is 67.7% compute and 32.3% XGMI. B: Kimi-K3.1-Pro cross-node transfer of 470 MB per 8K chunk takes 221.3 ms at 2.12 GB/s over TCP and 12.2 ms at 38.4 GB/s over RoCEv2." width="100%" loading="lazy">
  <figcaption><em>Figure 5. Compute against communication. Panel A: GLM-5.3-Flash prefill, where communication becomes a large share of the remaining time once compute is tuned. Panel B: Kimi-K3.1-Pro cross-node transfers before and after the transport fix.</em></figcaption>
</figure>

## End-to-end results

Two kinds of test measure different things. Capacity runs send full prompts with no cache reuse, which shows the cost of a cold request. AgentX replays recorded coding-agent sessions with prefix caching on, which is closer to real agentic traffic.

### GLM-5.3-Flash on 16 × MI300X (1P1D)

| Capacity run (1,024 output tokens, 1 user, no cache reuse) | Base MXFP4 (EP8 prefill) | + TP4 × DP2 prefill | + GEMM tuning and Sparse-MLA | Change from base |
| --- | --- | --- | --- | --- |
| 128K prompt: TTFT / decode speed | 15.40 s / 71.1 tok/s | 7.20 s / 75.8 tok/s | 7.02 s / 84.0 tok/s | 2.19× lower TTFT, +18% decode |
| 256K prompt: TTFT / decode speed | 32.51 s / 64.9 tok/s | 15.67 s / 76.2 tok/s | 15.44 s / 87.1 tok/s | 2.11× lower TTFT, +34% decode |
| 512K prompt: TTFT / decode speed | 70.18 s / 55.4 tok/s | 36.40 s / 75.1 tok/s | 35.84 s / 84.8 tok/s | 1.96× lower TTFT, +53% decode |

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/glm-capacity-results.png" alt="GLM-5.3-Flash capacity runs on 16 MI300X at 128K, 256K and 512K: TTFT falls from 15.4, 32.5 and 70.2 seconds to 7.0, 15.4 and 35.8 seconds; decode speed rises from 71, 65 and 55 to 84, 87 and 85 tokens per second." width="100%" loading="lazy">
  <figcaption><em>Figure 6. GLM-5.3-Flash capacity runs on 16 × MI300X. Tensor-parallel prefill accounts for most of the TTFT gain; GEMM tuning and the Sparse-MLA kernels account for most of the decode gain at 128K and 256K.</em></figcaption>
</figure>

| AgentX replay, prefix caching on | Base MXFP4 (EP8 prefill) | + TP4 × DP2 prefill | + GEMM tuning and Sparse-MLA |
| --- | --- | --- | --- |
| 128K: decode speed with 1 / 2 users | 71.8 / 68.4 tok/s | 75.2 / 74.8 tok/s | 89.0 / 81.0 tok/s |
| 256K: decode speed with 1 / 2 users | 64.2 / not measured | 78.9 / 75.4 tok/s | 90.0 / 88.0 tok/s |
| 256K: median TTFT with 1 user | 9.53 s | 3.17 s | 3.57 s |

On AgentX at 256K, single-user decode is 40% faster than the base recipe and median TTFT is 2.7× lower. Compared with tensor-parallel prefill alone, the final configuration decodes 14% faster, with a slightly higher median TTFT (3.57 s against 3.17 s).

On the needle-in-a-haystack sweep from 8K to 512K tokens used for these runs, the final configuration recalled 100% of needles through 256K and 18 of 18 at 512K, with no crashes.

### Kimi-K3.1-Pro on 32 × MI300X (2P2D)

We applied the Kimi-relevant fixes to the 2.8T-parameter model: unpadded Sparse-MLA heads, eight-way splitting of `KimiRoutedInputLinear`, the Sparse-MLA prefill tuning and the RoCEv2 transport between nodes. The baseline is the same two-prefill, two-decode deployment before these fixes.

| AgentX replay, 32 × MI300X | Baseline | Optimized | Change |
| --- | --- | --- | --- |
| 128K: decode speed / median TTFT | 24.1 tok/s / 4.12 s | 35.8 tok/s / 3.18 s | +48.5% decode, −22.8% TTFT |
| 256K, 2 users: decode speed / median TTFT | 18.3 tok/s / 11.53 s | 33.5 tok/s / 8.26 s | +83.1% decode, −28.4% TTFT |
| 256K: slowest 1% of gaps between tokens (p99 ITL) | 738.7 ms | 53.2 ms | 13.9× lower |
| 512K: decode speed / median TTFT | 18.6 tok/s / 29.40 s | 37.2 tok/s / 21.80 s | 2.0× decode, −25.9% TTFT |
| NIAH recall, 8K–512K | 100% | 100% | unchanged |

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/kimi-agentx-results.png" alt="Kimi-K3.1-Pro AgentX on 32 MI300X at 128K, 256K and 512K: TTFT p50 falls from 4.1, 11.5 and 29.4 seconds to 3.2, 8.3 and 21.8 seconds; decode speed rises from 24.1, 18.3 and 18.6 to 35.8, 33.5 and 37.2 tokens per second." width="100%" loading="lazy">
  <figcaption><em>Figure 7. Kimi-K3.1-Pro on 32 × MI300X, AgentX replay. The 256K points are with two users.</em></figcaption>
</figure>

## Running it in production

The 1P1D unit is the building block of the GLM-5.3-Flash fleet. Tesla replicates it behind a disaggregated router over 400G RoCEv2, and runs Kimi-K3 family models on the same architecture:

| Model | Nodes | GPUs | Serving unit |
| --- | --- | --- | --- |
| GLM-5.3-Flash | 30+ | 240+ | 15+ pools of 1P1D, 16 × MI300X each |
| Kimi-K3 family | 50+ | 400+ | Disaggregated prefill and decode pools |

In production, the GLM-5.3-Flash fleet serves **500+ concurrent long-context agentic sessions** and generates **30K+ output tokens/s** in total, while keeping conversations interactive at **over 40 tok/s per user** and minimizing tail TTFT and inter-token latency.

The extra decode memory from 4-bit weights helps make this concurrency possible. At peak fill, the fleet has room for more than 1,000 sessions. That matches the lab capacity of one pool: in the baseline test above, a 4-bit decode node holds 72 concurrent sessions over a 480K-token shared prefix, where an FP8 decode node holds 56. Across 15 pools, that is about 1,080 sessions against about 840.

Because prefill and decode are separate pools, the fleet can shift capacity without changing the checkpoint or the per-node configuration. It adds TP4 × DP2 prefill nodes for bursts of long prompts, and 4-bit TP1 × DP8 decode nodes for long-running sessions. The transport setting in fix 4 is the main operational lesson so far: checking which transport RCCL selected is now part of bringing up every node.

## What comes next

* **Faster 4-bit expert kernels.** Tuning the 4-bit expert kernel toward the 3.58 TB/s that the tuned shared-expert GEMM already reaches on MI300X aims to close the remaining 2.5–3.1% decode gap.
* **Overlapping communication with compute.** At 32.3% of prefill time, XGMI communication is now a major remaining target on the prefill node.
* **Reusing KDA state across agentic turns.** KDA state can only be reused from positions where it was saved. vLLM's `--prefix-cache-retention-interval` ([vllm-project/vllm#52216](https://github.com/vllm-project/vllm/pull/52216)) and prompt-end checkpoints ([vllm-project/vllm#59146](https://github.com/vllm-project/vllm/pull/59146)) let a session's next turn resume from its shared prefix instead of recomputing it. Bringing this onto the optimized stack at 128K and above aims to cut the TTFT of repeated turns.

## Conclusion

In these tests, MI300X served these 4-bit checkpoints at FP8-level accuracy using its FP8 and BF16 matrix instructions. For these checkpoints, every 4-bit expert converts exactly to FP8, so prefill runs on MI300X's FP8 hardware while decode keeps the 4-bit weights and gains 31% more memory for sessions. Profiling then found most of the remaining time outside the 4-bit kernels, in GEMM tuning, attention kernels and communication, and fixing those roughly halved long-context TTFT. The result runs in production at Tesla on more than 640 MI300X GPUs, and the recipes, kernels and pull requests below let others reproduce it.

## Go deeper

| Topic | Where to read more |
| --- | --- |
| Exact MXFP4-to-FP8 conversion, 4-bit decode, FP8 baseline on AMD Instinct™ MI300X and MI325X GPUs | ROCm GLM-5.3-Flash post [[1]](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html) |
| Memory arithmetic for a 1.4 TiB model, wide expert parallelism, the 2P2D layout, hybrid-state handoff bugs | ROCm Kimi-K3 post [[2]](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html) |
| Container image, serving recipes and the TP4 × DP2 prefill card | [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288) |
| 4-bit decode kernel for MI300X (FlyDSL A16W4 MoE with `e2m1` decode) | [ROCm/aiter#6995](https://github.com/ROCm/aiter/pull/6995), exposed in vLLM by [vllm-project/vllm#64640](https://github.com/vllm-project/vllm/pull/64640) |
| KDA prefix-state retention | [vllm-project/vllm#52216](https://github.com/vllm-project/vllm/pull/52216), [vllm-project/vllm#59146](https://github.com/vllm-project/vllm/pull/59146) |
| KV transfer and expert communication | [ROCm/mori](https://github.com/ROCm/mori) |

The 30 tuned `a8w8_blockscale` entries and the Sparse-MLA changes are being upstreamed to AITER and vLLM. Note that the ROCm Kimi-K3 post [[2]](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html) describes AMD's reference layout (TP2 × DP8 attention with the experts spread over 16 GPUs), while Tesla's production deployment uses PP2 × TP8.

## Benchmark notes

* **GLM-5.3-Flash optimization results:** Tesla, 16 × AMD Instinct™ MI300X GPUs (192 GB HBM3), one prefill and one decode node, MoRIIO READ over 400G RoCEv2. Capacity runs use 1,024 output tokens (`ignore_eos`), concurrency 1 at 128K–512K, and disable prefix caching; AgentX replay enables it.
* **Kimi-K3.1-Pro results:** Tesla, 32 × AMD Instinct™ MI300X GPUs, two prefill and two decode nodes, PP2 × TP8 with EP8, NIXL over UCX, 4 × 400G RoCEv2 per node.
* **FP8 against MXFP4 baseline (KV capacity, GSM8K, paired NIAH, shared-prefix test):** AMD, 16 × AMD Instinct™ MI300X GPUs, 1P1D with EP8 on both nodes, NVIDIA ConnectX-7 fabric, as described in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288) and the ROCm GLM-5.3-Flash post [[1]](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html).
* **Production figures:** Tesla production telemetry.
* **Results:** Results are based on specific test configurations and may vary.
* **Units:** Hardware specifications and bandwidth use decimal GB/TB (192 GB HBM3, TB/s, GB/s); checkpoint and GPU memory sizes use binary GiB/TiB.
* **Software for the baseline:** vLLM `raviguptaamd/vllm@439eabe5c`, AITER `raviguptaamd/aiter@11a6be6e` with FlyDSL 0.2.2, MoRI `ROCm/mori@78b7a5f3`, on AMD ROCm 7.2, as pinned by the Dockerfile in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288).

## References

1. Ravi Gupta, Mir Ali, Mohit Deopujari, Anuya Welling, et al. [DI Series: Serve More Long-Context Sessions on MI300X and MI325X with 4-bit GLM-5.3-Flash at FP8 Accuracy](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html). AMD ROCm Blogs, December 2, 2026.
2. Ravi Gupta, Mir Ali, Doug Lehr, et al. [DI Series: Serving Kimi-K3 MXFP4 Wide-EP Disaggregated on AMD Instinct MI300X and MI325X](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html). AMD ROCm Blogs, October 8, 2026.

## Disclaimers

Performance testing conducted by Tesla and AMD in 2026 on AMD Instinct™ MI300X GPUs; configurations and software are listed in the benchmark notes above. Results are based on specific test configurations and may vary. Factors include hardware configuration, software versions, and workload characteristics.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.
