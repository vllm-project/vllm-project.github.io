---
layout: post
title: 'Serving 4-Bit GLM-5.3-Flash and Kimi-K3 in Production on 640+ AMD Instinct MI300X GPUs'
author: Tesla and AMD
date: '2026-12-15'
math: true
summary: 'Tesla serves MXFP4 GLM-5.3-Flash and Kimi-K3 on 640+ AMD Instinct MI300X GPUs with disaggregated vLLM, at FP8 accuracy with 31% more decode KV cache, after profiling-driven fixes that halve long-context TTFT.'
description: 'Tesla serves MXFP4 GLM-5.3-Flash and Kimi-K3 on 640+ AMD Instinct MI300X GPUs with disaggregated vLLM, at FP8 accuracy with 31% more decode KV cache, after profiling-driven fixes that halve long-context TTFT.'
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
  <p style="margin: 0 0 8px;">The authors are deeply grateful to <strong>Ravi Gupta</strong> for the foundational work published in his ROCm blog posts <a href="https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html" title="DI Series: Serve More Long-Context Sessions on MI300X and MI325X with 4-bit GLM-5.3-Flash at FP8 Accuracy">[1]</a> <a href="https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html" title="DI Series: Serving Kimi-K3 MXFP4 Wide-EP Disaggregated on AMD Instinct MI300X and MI325X">[2]</a>, and for his expert guidance in turning those recipes into production-ready serving.</p>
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

**TL;DR:** Tesla serves two families of hybrid-attention mixture-of-experts (MoE) models from their 4-bit MXFP4 checkpoints on AMD Instinct™ MI300X GPUs, using vLLM with prefill-decode (P/D) disaggregation. MI300X has no FP4 matrix instructions, so the same checkpoint runs two ways: prefill computes on exact FP8 copies of the 4-bit weights, while decode keeps the experts in 4 bits to free memory for KV cache.

* **Production scale.** GLM-5.3-Flash runs on 30+ 8-GPU MI300X nodes (240+ GPUs, 15+ one-prefill/one-decode pools), and Kimi-K3 family models run on 50+ MI300X nodes (400+ GPUs), all on the same disaggregated architecture over 400G RoCEv2. The GLM-5.3-Flash fleet serves **500+ concurrent long-context agentic sessions**, with KV headroom past 1,000 at peak fill, and **30K+ aggregate output tokens/s** within interactive TTFT and tail inter-token latency (ITL) SLOs.
* **4-bit at FP8 accuracy.** On MI300X, the MXFP4 checkpoint matches the FP8 checkpoint on GSM8K (97.35% against 97.19%) and on 178 of 178 paired needle-in-a-haystack (NIAH) probes, with **31% more decode KV cache per GPU**.
* **Profiling-driven fixes.** A tensor-parallel prefill layout, tuned shared-expert GEMMs, faster Sparse-MLA attention kernels and a corrected inter-node transport cut GLM-5.3-Flash full-prompt TTFT **2.0–2.2×** and raised decode speed **18–53%** at 128K–512K tokens. On 2.8T-parameter Kimi-K3.1-Pro across 32 MI300X GPUs, decode speed rose **49–100%** and 256K p99 ITL fell **13.9×**.
## The workload and the serving unit

Both model families combine three kinds of attention state with a large MoE block:

* **GLM-5.3-Flash** has 45 layers: 34 Kimi Delta Attention (KDA) layers with a fixed-size recurrent state, and 11 Multi-head Latent Attention (MLA) layers whose DeepSeek Sparse Attention (DSA) indexer selects the top 2,048 positions for each query. Each MoE layer routes a token to 8 of 288 experts plus one shared expert, and a multi-token prediction (MTP) layer drafts one extra token per step. The MXFP4 checkpoint is 173 GB, against 306 GB for FP8.
* **Kimi-K3.1-Pro** uses the same layer types at larger scale: 69 KDA layers, 24 MLA layers and 896 routed experts, for 2.8T parameters and about 1.4 TB in MXFP4.

Every request therefore carries three kinds of state: the MLA KV cache, the indexer keys and the KDA recurrent state. Long agentic sessions make that state large, and it is what limits how many sessions a decode GPU can hold.

Prefill and decode stress the hardware differently. Prefill is compute-bound and bursty, while decode is memory-bound and steady. Running them on separate nodes lets each leg choose its own parallel layout and weight format, and lets the fleet grow prefill and decode capacity independently. The serving unit for GLM-5.3-Flash is one 8-GPU prefill node and one 8-GPU decode node (1P1D). For Kimi-K3.1-Pro, it is two prefill nodes and two decode nodes, with pipeline parallelism across the node pair (PP2 × TP8, plus EP8 for the experts). A router in front pins each session to one data-parallel rank, so that later turns can reuse its cached prefix.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/deployment-1p1d.png" alt="1P1D deployment: both nodes load the 173 GB MXFP4 checkpoint; the prefill node converts experts exactly to FP8 128x128 blocks and runs FP8 MoE; MLA KV cache, DSA indexer keys and KDA state cross to the decode node over MoRIIO RDMA READ; the decode node keeps experts 4-bit in the FlyDSL W4A16 kernel, freeing 15.5 GiB per GPU for KV cache." width="100%" loading="lazy">
  <figcaption><em>Figure 1. The baseline GLM-5.3-Flash serving unit. Both nodes load the same MXFP4 checkpoint. Prefill runs the experts as exact FP8 blocks, three kinds of cache cross to decode over RDMA, and decode keeps the experts in 4 bits. In production, the prefill node uses the TP4 × DP2 layout of fix 1 below instead of EP8.</em></figcaption>
</figure>

## Running 4-bit weights on a GPU without FP4 matrix cores

MI300X (the CDNA 3 architecture, `gfx942`) has matrix instructions for FP8 and BF16 but not for FP4, so MXFP4 is only a storage format on this GPU. The full analysis is in AMD's ROCm blog posts on [GLM-5.3-Flash MXFP4](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html) and [Kimi-K3 MXFP4 Wide-EP](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html); this section summarizes the parts the production deployment depends on.

### What MXFP4 stores

MXFP4, from the OCP Microscaling specification, stores each weight as a 4-bit `e2m1` value: one sign bit, two exponent bits and one mantissa bit, so the magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Each group of 32 consecutive weights shares one 8-bit power-of-two scale $2^{e_g}$. That is 4.25 bits per weight, against about 8 for FP8.

### Every expert converts exactly to FP8 blocks

FP8 block quantization, as used by the GLM-5.3-Flash FP8 checkpoint, stores `e4m3` values with one scale per 128 × 128 block. A 128 × 128 block of an MXFP4 matrix contains 512 groups, each with its own exponent $e_g$. Give the FP8 block the single scale $2^{e_{\max}-5}$, where $e_{\max}$ is the largest group exponent in the block. Then:

* The largest MXFP4 value, $6 \cdot 2^{e_{\max}}$, becomes $6 \cdot 2^{5} = 192$, which fits under the `e4m3fnuz` maximum of 240.
* The smallest nonzero value in a group, $0.5 \cdot 2^{e_g}$, becomes $2^{e_g - e_{\max} + 4}$. It remains a normal `e4m3fnuz` number (at least $2^{-7}$) as long as $e_{\max} - e_g \le 11$.
* `e2m1` has one mantissa bit and `e4m3` has three, so every value in between is also represented exactly.

The conversion is therefore exact whenever the group exponents within a block span at most 11 binades. This property belongs to the checkpoint, not the format, so it was checked exhaustively. Across all 37,152 routed-expert matrices (18.6 million blocks) of GLM-5.3-Flash, the largest spread is 8, and almost every block spans one or two.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/scale-spread.png" alt="Histogram of the spread of group scale exponents inside each 128x128 block across all 37,152 routed-expert matrices of GLM-5.3-Flash; the maximum spread is 8, below the bound of 11 for exact FP8 conversion." width="100%" loading="lazy">
  <figcaption><em>Figure 2. Spread of group scale exponents inside each 128 × 128 block, over every routed-expert matrix of GLM-5.3-Flash. Exact conversion holds up to 11.</em></figcaption>
</figure>

### One checkpoint, two execution modes

Because the conversion is exact, each leg can pick the format that suits its bottleneck without changing the model's weights:

* **Prefill (compute-bound)** converts the routed and shared experts to FP8 128 × 128 blocks at load time (`VLLM_ROCM_MXFP4_MOE_FP8BLOCK=1`, `VLLM_ROCM_MXFP4_DENSE_FP8BLOCK=1`) and runs the FP8 checkpoint's tuned kernels on MI300X FP8 matrix cores. The loader checks every converted value for exact equality.
* **Decode (memory-bound)** keeps the routed experts in 4 bits and decodes `e2m1` to BF16 in registers inside AITER's FlyDSL W4A16 MoE kernel (`AITER_FLYDSL_W4_FP4=1`), while shared experts run as FP8 blocks. Decode weights drop from 54.32 GiB to 38.84 GiB per GPU, and the freed 15.5 GiB becomes KV cache.

Model size changes where this split pays off:

| Model and serving unit | MXFP4 weights | Prefill routed experts | Decode routed experts | Why |
| --- | --- | --- | --- | --- |
| GLM-5.3-Flash, 16 × MI300X (1P1D) | 173 GB | Exact FP8 blocks | 4-bit FlyDSL W4A16 | The prefill node has room for the roughly 306 GB FP8 form. |
| Kimi-K3.1-Pro, 32 × MI300X (2P2D, PP2 × TP8) | ~1.4 TB | 4-bit FlyDSL W4A16 | 4-bit FlyDSL W4A16 | The roughly 2.8 TB FP8 form would take almost all of the prefill pair's 3.07 TB of HBM, leaving no room for KV cache and activations. Dense and shared layers still run as FP8 blocks. |

### Baseline: MXFP4 against FP8 on MI300X

On the standard 1P1D recipe with EP8 on both legs ([ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288)), the MXFP4 checkpoint matches FP8 accuracy and adds 31% decode KV cache:

| MI300X, 1P1D, EP8 on both legs | FP8 checkpoint | MXFP4 checkpoint |
| --- | --- | --- |
| Decode KV cache per GPU (`gpu-memory-utilization 0.6`) | 3,708,131 tokens | 4,852,307 tokens (+31%) |
| GSM8K, full set, strict match | 97.19% | 97.35% |
| Paired NIAH, 160 probes at 16K–128K and 18 at 241K–704K | 178 of 178 | 178 of 178, 0 answered differently |
| 256K / 1K, concurrency 1: TTFT / TPOT | 34.0 s / 10.61 ms | 33.9 s / 10.94 ms |
| 512K / 1K, concurrency 1: TTFT / TPOT | 74.2 s / 11.01 ms | 74.4 s / 11.29 ms |
| KV-bound test, 72 concurrent 480K-prefix sessions: requests running on decode | 56 (rest queued) | 72 |

TTFT is at parity because prefill runs FP8 either way. Single-request TPOT is 2.5–3.1% higher with 4-bit experts. On MI325X, AMD's profile traces the same gap to kernel efficiency: the 4-bit expert kernel streams weights at about 1.6 TB/s against about 5.2 TB/s for the tuned FP8 kernel.

Profiling the whole model on MI300X showed that most of the remaining headroom was outside the routed-expert kernel: in untuned shared-expert GEMMs, in the Sparse-MLA attention kernels, and in communication. The four fixes below apply to the FP8 and MXFP4 checkpoints alike. All results after this point compare MXFP4 configurations with each other, not with FP8.

## Four fixes found by profiling

PyTorch profiler (Kineto) traces of the production configuration and kernel microbenchmarks on MI300X, across both GLM-5.3-Flash and Kimi-K3.1-Pro, pointed to four bottlenecks. For each one, we separate the speedup of the operation from its effect on the whole model.

### 1. Tensor-parallel prefill, and a hidden 4× KV reload

With EP8 and DP8 on the prefill node, each prompt prefills on a single GPU, with no tensor parallelism. A 256K prompt takes 32.5 s while the other seven GPUs sit idle at low concurrency. Switching prefill to four-way tensor parallelism with two data-parallel replicas (**TP4 × DP2**) cuts 256K TTFT to 15.7 s. Decode stays at TP1 × DP8, which keeps eight independent KV lanes and avoids about 90 tensor-parallel all-reduces per token (two in each of 45 layers). The decode rank still needs the full KDA state, so a MoRIIO extension gathers the head-sharded KDA state from the four prefill ranks into one decode rank (`GLM53_HETERO_TP_FANIN=1`, part of the TP4 × DP2 card in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288)).

Profiling showed a second reason why TP4 helps so much. GLM-5.3-Flash has 64 MLA attention heads (`head_dim=512`, no RoPE dimension), and vLLM's sparse-attention kernel processes `BLOCK_H=16` heads per workgroup. With all 64 heads on one GPU, four workgroups each **read the same 2,048 selected KV vectors from HBM**: 58.0 ms per launch, or 33.5% of prefill GPU time. Under TP4, each GPU holds exactly 16 heads, one workgroup's worth, so the duplicate reads disappear and the kernel takes 14.44 ms per launch.

The trade-off is prefill concurrency. TP4 × DP2 gives the node two prefill replicas instead of eight, so EP8 remains the better layout when many long prompts arrive at once. In production, the fleet absorbs this by sizing prefill pools separately from decode pools.

### 2. Shared-expert FP8 GEMMs missing from the tuning table

With `VLLM_ROCM_MXFP4_DENSE_FP8BLOCK=1`, the shared experts in all 46 GLM-5.3-Flash layers (45 transformer layers plus MTP) call AITER's `gemm_a8w8_blockscale` with two shapes: `gate_up_proj` (`N=24576, K=4096`) and `down_proj` (`N=4096, K=12288`). Neither shape was in AITER's MI300X table `a8w8_blockscale_tuned_gemm.csv`, so every batch size from `M=1` to `M=16384` fell back to the default kernel: a 16 × 64 tile with no split along K.

* **Decode** (`M=2, N=4096, K=12288`): the default kernel launches about 32 workgroups on MI300X's 304 compute units, leaving roughly 90% of the GPU idle. It reaches 1.02 TB/s, taking 48.7 µs per layer, or 2.24 ms per token across 46 layers, about 15% of the decode step.
* **Prefill** (`M=4096`): the small decode-sized tile forces repeated weight reads from HBM.

Without changing any kernel code, we swept AITER's 16 precompiled Composable Kernel candidates with `splitK` from 0 to 4 on MI300X and added the 30 winning rows for `gfx942` with 304 compute units to the table. For decode, `splitK=3` (2³ = 8 splits along K) with 64-wide N tiles launches 64 × 8 = 512 workgroups across all 304 compute units. The kernel then reaches **3.58 TB/s**, taking 14.2 µs per layer, **3.43× faster**. That saves 1.59 ms per token, about **11% of end-to-end decode**. For prefill, the 128 × 128 tile without K splitting makes the shared-expert GEMMs **2.87–3.13× faster**.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/shared-expert-splitk.svg" alt="Before: the default kernel for down_proj at M=2 uses 32 of 304 compute units, 48.7 microseconds per layer at 1.02 TB/s. After: splitK=3 with 64 N-tiles launches 512 workgroups on all 304 compute units, 14.2 microseconds per layer at 3.58 TB/s." width="100%" loading="lazy">
  <figcaption><em>Figure 3. The shared-expert <code>down_proj</code> GEMM at decode, before and after adding tuned rows for its shape.</em></figcaption>
</figure>

Kimi-K3.1-Pro had the same kind of gap in a different place. vLLM shards the tokens of its `KimiRoutedInputLinear` projection, used in 92 layers, across TP8 only on `gfx950` (MI350 Series). Enabling the same path on `gfx942` made that projection **2.38× faster** (249.2 → 104.7 ms per chunk).

### 3. Sparse-MLA attention for decode and prefill

Both model families use 512-dimensional Sparse-MLA attention over the 2,048 positions selected by the indexer. Profiling found three gaps in `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`:

* **Decode used the prefill kernel (GLM-5.3-Flash).** With MTP, each decode step submits two query tokens per user. These were routed into the single-pass prefill kernel, which launches one workgroup per query and head group, so about 97% of MI300X sat idle at concurrency 1. A two-stage BF16 decode kernel splits each query's 2,048 keys into 16 chunks of 128. That exposes 128 workgroups for a single user and fills all 304 compute units with two to three users. Kernel time fell from 300.5 to 48.3 µs per layer, **6.2× faster**. Moving decode Top-K selection, a separate kernel, to AITER's assembly implementation (`aiter.top_k_per_row_decode`) cut it from 39.2 to 26.8 µs. Together these save about 1.5–2.0 ms per output token, **12–14% of end-to-end decode**.
* **Prefill was limited by on-chip memory (both models).** Reducing software pipelining from `num_stages=2` to 1 removed register and LDS spilling on the 512-wide KV tiles. That freed enough on-chip memory to double `BLOCK_K` from 16 to 32 and write outputs in place. Kernel time fell from 14.44 to 11.46 ms per launch, at 3.00 TB/s of HBM traffic.
* **Padded heads (Kimi-K3.1-Pro).** Under TP8, each GPU holds 8 heads. vLLM's wrapper padded them to 16 with `repeat_interleave(2)` before calling the Triton kernel, then discarded half the output. Relying on the kernel's boundary mask instead made Kimi's Sparse-MLA **1.77× faster in prefill** (216.4 → 122.5 ms) and **1.56× faster in decode** (134.8 → 86.4 µs per layer).

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/sparse-mla-splitk.svg" alt="Before: one workgroup per head group scans all 2,048 keys, 300.5 microseconds per layer with about 97% of compute units idle at concurrency 1. After: 16 parallel chunks of 128 keys plus a second-stage reduction, 48.3 microseconds per layer." width="100%" loading="lazy">
  <figcaption><em>Figure 4. Decode Sparse-MLA before and after the two-stage kernel. Splitting each query's 2,048 keys into 16 chunks gives 128 workgroups even at concurrency 1.</em></figcaption>
</figure>

### 4. Compute against communication, inside and across nodes

Once the kernels were faster, communication became a larger share of each step.

* **Inside a node (GLM-5.3-Flash).** With TP1 × DP8, a 256K prefill spent 91.1% of GPU time computing and 8.9% in XGMI collectives, the all-gather and reduce-scatter around each MoE layer. After moving to TP4 × DP2 and tuning the kernels, compute shrank about 3×, while TP4 added all-reduces of its own. On a 120K prompt, XGMI collectives now take **32.3%** of prefill time (2.46 of 7.60 s), and 15.8% of decode with eight streams.
* **Across nodes (Kimi-K3.1-Pro, PP2).** Traces of the pipeline transfers between the two nodes of each leg showed RCCL moving 470 MB per 8K-token prefill chunk over TCP on `eth0`, at **2.12 GB/s** (221.3 ms per chunk). With `NCCL_NET_GDR_LEVEL=SYS`, a PCIe peer check failed without an error, and the transfers fell back to TCP. Setting `NCCL_NET_GDR_LEVEL=0`, which disables GPUDirect RDMA and stages buffers in host memory, brought up the 4 × 400G RoCEv2 path at **38.4 GB/s**. Pipeline transfer time per prefill chunk fell **18.1×** (221.3 → 12.2 ms, under 1.2% of the step), and the decode round trip fell **4.4×** (0.694 → 0.159 ms per token).
* **P/D KV handoff (both models).** GLM-5.3-Flash uses MoRIIO in READ mode, where the decode node pulls each request's completed caches from the prefill node. Kimi-K3.1-Pro uses NIXL over UCX. In both cases, the handoff adds under 2% to TTFT, and decode ITL is isolated from prefill bursts.

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/compute-vs-comm.svg" alt="A: GLM-5.3-Flash prefill, TP1xDP8 is 91.1% compute and 8.9% XGMI; optimized TP4xDP2 is 67.7% compute and 32.3% XGMI. B: Kimi-K3.1-Pro cross-node transfer of 470 MB per 8K chunk takes 221.3 ms at 2.12 GB/s over TCP and 12.2 ms at 38.4 GB/s over RoCEv2." width="100%" loading="lazy">
  <figcaption><em>Figure 5. Compute against communication. Panel A: GLM-5.3-Flash prefill, where XGMI collectives become the largest remaining cost once compute is tuned. Panel B: Kimi-K3.1-Pro cross-node pipeline transfers before and after the transport fix.</em></figcaption>
</figure>

## End-to-end results

### GLM-5.3-Flash on 16 × MI300X (1P1D)

Capacity runs send full, uncached prompts and measure the cost of a cold request:

| Capacity run, prefix caching disabled | Base MXFP4 (EP8 prefill) | + TP4 × DP2 prefill | + GEMM tuning and Sparse-MLA | Change from base |
| --- | --- | --- | --- | --- |
| 128K: TTFT / decode | 15.40 s / 71.1 tok/s | 7.20 s / 75.8 tok/s | 7.02 s / 84.0 tok/s | 2.19× lower TTFT, +18% decode |
| 256K: TTFT / decode | 32.51 s / 64.9 tok/s | 15.67 s / 76.2 tok/s | 15.44 s / 87.1 tok/s | 2.11× lower TTFT, +34% decode |
| 512K: TTFT / decode | 70.18 s / 55.4 tok/s | 36.40 s / 75.1 tok/s | 35.84 s / 84.8 tok/s | 1.96× lower TTFT, +53% decode |

<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/glm-capacity-results.png" alt="GLM-5.3-Flash capacity runs on 16 MI300X at 128K, 256K and 512K: TTFT falls from 15.4, 32.5 and 70.2 seconds to 7.0, 15.4 and 35.8 seconds; decode speed rises from 71, 65 and 55 to 84, 87 and 85 tokens per second." width="100%" loading="lazy">
  <figcaption><em>Figure 6. GLM-5.3-Flash capacity runs on 16 × MI300X. TP4 × DP2 prefill accounts for most of the TTFT gain; GEMM tuning and Sparse-MLA account for most of the decode gain at 128K and 256K.</em></figcaption>
</figure>

AgentX replays recorded multi-turn coding-agent sessions, with prefix caching enabled:

| AgentX replay, prefix caching enabled | Base MXFP4 (EP8 prefill) | + TP4 × DP2 prefill | + GEMM tuning and Sparse-MLA |
| --- | --- | --- | --- |
| 128K: decode, concurrency 1 / 2 | 71.8 / 68.4 tok/s | 75.2 / 74.8 tok/s | 89.0 / 81.0 tok/s |
| 256K: decode, concurrency 1 / 2 | 64.2 / not measured | 78.9 / 75.4 tok/s | 90.0 / 88.0 tok/s |
| 256K: TTFT p50, concurrency 1 | 9.53 s | 3.17 s | 3.57 s |

On AgentX, single-stream decode at 256K rose 40% and median TTFT fell 2.7×. Compared with the TP4 × DP2 step alone, the final configuration decodes 14% faster at 256K, with a slightly higher median TTFT (3.57 s against 3.17 s).

On Tesla's NIAH sweep from 8K to 256K tokens, the final configuration recalled 100% of needles at 256K and 18 of 18 at 512K, with no crashes through 512K. The base configuration recalled 89% at 256K on this sweep, which uses a different harness from the paired probes in the baseline table, where MXFP4 and FP8 both scored 178 of 178.

### Kimi-K3.1-Pro on 32 × MI300X (2P2D)

Applying the same fixes (unpadded Sparse-MLA heads, TP8 sharding of `KimiRoutedInputLinear`, the Sparse-MLA prefill tuning and the RoCEv2 transport for PP2) to the 2.8T-parameter model gives these AgentX results. The baseline is the same two-prefill, two-decode deployment before these fixes.

| AgentX replay, 32 × MI300X | Baseline | Optimized | Change |
| --- | --- | --- | --- |
| 128K: decode / TTFT p50 | 24.1 tok/s / 4.12 s | 35.8 tok/s / 3.18 s | +48.5% decode, −22.8% TTFT |
| 256K, concurrency 2: decode / TTFT p50 | 18.3 tok/s / 11.53 s | 33.5 tok/s / 8.26 s | +83.1% decode, −28.4% TTFT |
| 256K: p99 ITL | 738.7 ms | 53.2 ms | 13.9× lower |
| 512K: decode / TTFT p50 | 18.6 tok/s / 29.40 s | 37.2 tok/s / 21.80 s | 2.0× decode, −25.9% TTFT |
| NIAH recall, 8K–512K | 100% | 100% | unchanged |
<figure class="mxfp4-figure">
  <img src="/assets/figures/2026-12-15-mxfp4-mi300x-production/kimi-agentx-results.png" alt="Kimi-K3.1-Pro AgentX on 32 MI300X at 128K, 256K and 512K: TTFT p50 falls from 4.1, 11.5 and 29.4 seconds to 3.2, 8.3 and 21.8 seconds; decode speed rises from 24.1, 18.3 and 18.6 to 35.8, 33.5 and 37.2 tokens per second." width="100%" loading="lazy">
  <figcaption><em>Figure 7. Kimi-K3.1-Pro on 32 × MI300X, AgentX replay. The 256K points are at concurrency 2.</em></figcaption>
</figure>

## Running it in production

The 1P1D unit is the building block of the GLM-5.3-Flash fleet. Tesla replicates it behind a disaggregated router over 400G RoCEv2, and runs Kimi-K3 family models on the same architecture:

| Model | Nodes | GPUs | Serving unit |
| --- | --- | --- | --- |
| GLM-5.3-Flash | 30+ | 240+ | 15+ pools of 1P1D, 16 × MI300X each |
| Kimi-K3 family | 50+ | 400+ | Disaggregated prefill and decode pools |

In production, the GLM-5.3-Flash fleet serves **500+ concurrent long-context agentic sessions** and **30K+ aggregate output tokens/s** while keeping TTFT and tail ITL within interactive SLOs.

The decode KV headroom is what makes this concurrency possible. At peak fill the fleet has KV headroom past 1,000 sessions. That is consistent with the lab capacity of one pool: in the KV-bound test above, a 4-bit decode node admits 72 concurrent sessions over a 480K-token prefix, where an FP8 decode node admits 56. Across 15 pools, that is about 1,080 sessions against about 840.

Because prefill and decode are separate pools, the fleet can shift capacity without changing the checkpoint or the per-node configuration. It adds TP4 × DP2 prefill nodes for bursts of long prompts, and 4-bit TP1 × DP8 decode nodes for long-lived generation. The silent TCP fallback in fix 4 is the main operational lesson so far: a transport misconfiguration cost Kimi-K3.1-Pro an 18× slowdown in cross-node transfers without any error. Checking the selected transport in RCCL's logs is now part of bringing up a node.

## What comes next

* **Faster 4-bit expert kernels.** The 4-bit routed-expert kernel streams weights at well under half the bandwidth of the tuned FP8 kernel. Bringing it toward the 3.58 TB/s that the tuned shared-expert GEMM reaches on MI300X should remove the remaining 2.5–3.1% decode gap and add further decode speed.
* **Overlapping XGMI collectives with compute.** At 32.3% of prefill time, the TP4 all-reduces and the MoE all-gather and reduce-scatter are now the largest remaining target on the prefill node.
* **Prefix-state retention for long agentic turns.** KDA state can only be reused from positions where it was saved. vLLM's `--prefix-cache-retention-interval` ([vllm-project/vllm#52216](https://github.com/vllm-project/vllm/pull/52216)), with prompt-end checkpoints ([vllm-project/vllm#59146](https://github.com/vllm-project/vllm/pull/59146)), lets a session's next turn resume from its shared prefix. Bringing it onto the optimized stack at 128K and above should cut repeated-turn TTFT further.

## Reproducing the stack

The baseline recipes and container image for GLM-5.3-Flash on MI300X, including the TP4 × DP2 prefill card, are in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288). The 4-bit decode path is upstream in AITER as the FlyDSL A16W4 MoE kernel with `gfx942` `e2m1` decode ([ROCm/aiter#6995](https://github.com/ROCm/aiter/pull/6995)), and [vllm-project/vllm#64640](https://github.com/vllm-project/vllm/pull/64640) exposes it as an opt-in MoE backend. The 30 tuned `a8w8_blockscale` rows and the Sparse-MLA changes are being upstreamed to AITER and vLLM.

## Benchmark notes

* **GLM-5.3-Flash optimization results:** Tesla, 16 × AMD Instinct MI300X (192 GB HBM3), one prefill and one decode node, MoRIIO READ over 400G RoCEv2. Capacity runs disable prefix caching; AgentX replay enables it.
* **Kimi-K3.1-Pro results:** Tesla, 32 × AMD Instinct MI300X, two prefill and two decode nodes, PP2 × TP8 with EP8, NIXL over UCX, 4 × 400G RoCEv2 per node.
* **FP8 against MXFP4 baseline (KV capacity, GSM8K, paired NIAH, KV-bound test):** AMD, 16 × AMD Instinct MI300X, 1P1D with EP8 on both legs, NVIDIA ConnectX-7 fabric, as described in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288) and the [ROCm blog post](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html).
* **Production figures:** Tesla production telemetry.
* **Software for the baseline:** vLLM `raviguptaamd/vllm@439eabe5c`, AITER `raviguptaamd/aiter@11a6be6e` with FlyDSL 0.2.2, MoRI `ROCm/mori@78b7a5f3`, on ROCm 7.2, as pinned by the Dockerfile in [ROCm/MAD PR #288](https://github.com/ROCm/MAD/pull/288).

## References

1. Ravi Gupta, Mir Ali, Mohit Deopujari, Anuya Welling, et al. [DI Series: Serve More Long-Context Sessions on MI300X and MI325X with 4-bit GLM-5.3-Flash at FP8 Accuracy](https://rocm.blogs.amd.com/software-tools-optimization/di-glm53-mxfp4/README.html). AMD ROCm Blogs, December 2, 2026.
2. Ravi Gupta, Mir Ali, Doug Lehr, et al. [DI Series: Serving Kimi-K3 MXFP4 Wide-EP Disaggregated on AMD Instinct MI300X and MI325X](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html). AMD ROCm Blogs, October 8, 2026.
