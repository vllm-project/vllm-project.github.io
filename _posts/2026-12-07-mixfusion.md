---
layout: post
title: "MixFusion in vLLM-Omni: Mixed-Resolution Batching for Diffusion Serving"
author: "Yunyang Deng, Desen Sun, Yongxing Ren, Fuyin Wang"
date: 2026-12-07 00:00:00 +0000
last_modified_at: 2026-12-12
summary: "MixFusion separates reusable mixed-resolution batching machinery from model adaptation in vLLM-Omni. We explain the shared abstractions and evaluate the current Qwen-Image integration."
description: "MixFusion separates reusable mixed-resolution batching machinery from model adaptation in vLLM-Omni. We explain the shared abstractions and evaluate the current Qwen-Image integration."
image: /assets/figures/mixfusion/overview.png
social_image: /assets/figures/mixfusion/overview.png
tags:
  - performance
  - vllm-omni
  - diffusion
---

*Authors: [Yunyang Deng](https://github.com/Bounty-hunter), [Desen Sun](https://github.com/desenSunUBW), [Yongxing Ren](https://github.com/renyongxing), [Fuyin Wang](https://github.com/Acerak01-fy)*

![Ordinary batching separates three image grids; MixFusion shares execution across their chunks.](/assets/figures/mixfusion/batching-problem.svg)

*Figure 1. Three otherwise compatible requests form three ordinary resolution groups or one MixFusion group. Colors identify samples; the diagram shows grouping, not elapsed time.*

<a id="tldr"></a>

## Summary

MixFusion lets compatible diffusion requests with different resolutions share a denoising step. It provides a reusable batching runtime, with **Qwen-Image as the current model integration**. We explain the design and report measurements on **NVIDIA H200 and Ascend 910B1**. MixFusion is disabled by default. The [PPoPP 2026 paper](https://doi.org/10.1145/3774934.3786420) covers a broader serving system.

In separate mixed four-image tests, MixFusion reduces denoising-step time by **13.7% on H200** and **5.8% on Ascend 910B1**. The H200 HTTP test improves throughput by **5.9–6.6%**, with smaller images finishing sooner and large-image latency increasing. The opportunity is traffic that ordinary batching fragments into small resolution groups. Uniform-resolution traffic gained no speed in our control.

<a id="worked-example"></a>

## Follow three images through one step

An image service might receive a square cover, a landscape illustration and a portrait poster together. They share weights, but ordinary step batching includes height, width and resolution in its compatibility key. Each grid therefore forms a separate execution group.

An image token represents a patch of the latent grid. For Qwen-Image, the VAE scale factor of 8 and latent patch size of 2 give one token per 16 pixels along each axis:

| Sample | Output H×W | Token grid | Image tokens |
| --- | --- | --- | --- |
| A | 1024×1024 | 64×64 | 4096 |
| B | 1024×768 | 64×48 | 3072 |
| C | 768×1024 | 48×64 | 3072 |

A diffusion transformer (**DiT**) alternates operations that transform each token independently with attention that exchanges information between tokens. This distinction lets us share execution without changing which tokens interact.

<a id="six-step-example"></a>

> [!NOTE]
>
> **One batch, six steps**
>
> 1. Count A, B and C's image tokens: **4096, 3072, 3072**.
> 2. Choose their greatest common divisor: **1024** tokens per chunk.
> 3. Split A into four rows, B into three and C into three.
> 4. Stack the ten rows as **`[10, 1024, D]`**, where `D` is the feature dimension. Share token-wise operations while retaining each row's sample conditions and positions.
> 5. At each joint-attention boundary, restore A's text and all four A chunks as one sequence; do the same independently for B and C. Return outputs to the chunk layout afterward.
> 6. After the transformer finishes, join each sample's chunks and return its output to the original request.

![Chunked token-wise computation alternates with complete per-image attention.](/assets/figures/mixfusion/overview.svg)

*Figure 2. Follow A's blue chunks: they share token-wise computation with B/C, then rejoin A's text for attention. This conversion repeats through the transformer.*

### Keep conditions and attention attached to each sample

Projections and token-wise normalization can consume equal-length rows because each token is transformed independently. **Modulation**—adjusting features with a sample's conditioning parameters—must still follow ownership. A's four rows all receive A's conditions:

```text
A0 A1 A2 A3 : sA sA sA sA
B0 B1 B2    : sB sB sB
C0 C1 C2    : sC sC sC
```

Rotary position embeddings (**RoPE**) also retain the original spatial grid. B and C have equal token counts but different positions. These chunks are pieces of token sequences, not independently generated crops.

Attention needs a different layout: an A0 token must read A1–A3 and A's text. It must never read B or C. With 128 illustrative text tokens per sample, the complete sequences have lengths 4224, 3200 and 3200. A variable-length (**varlen**) attention call can process their flat buffer with cumulative boundaries `cu_seqlens = [0, 4224, 7424, 10624]`. The boundaries preserve sample isolation.

The runtime chooses the attention route from backend capabilities:

| Capability | Attention execution |
| --- | --- |
| Multiple independent varlen sequences | One packed call, with sequence boundaries |
| Fixed-length attention with masks | Group equal image lengths; pad and mask text within each group |
| Fixed-length attention without masks | Group exact combined text-and-image lengths |

Fixed-length routes can create several groups **inside attention** while image projections and other adapted token-wise operations retain the shared chunk layout.

### Why chunks rather than padding or a flat stream?

Directly stacking unequal sequences cannot produce a rectangular batch. Padding the example to A's length would process 12,288 image-token positions instead of 10,240: **20% extra**. Ordinary resolution-grouped batching already avoids image padding, so MixFusion's opportunity against that baseline comes from sharing execution across groups.

A flat `[sum(tokens), D]` stream is also valid. It needs sample boundaries and sample-specific conditions throughout the model. Chunks preserve Qwen-Image's existing `[rows, tokens, features]` operations: compute modulation once per sample, then repeat it over the sample's rows. The common adapter handles these transformations at declared boundaries. Varlen attention itself uses a flat representation.

Both layouts apply the same weights to the same real tokens. Equal arithmetic does not imply equal runtime: larger matrix operations can use hardware differently, while fewer calls can reduce submission gaps. Layout conversion also costs time. Choosing the GCD minimizes padding-free row count; it is not kernel autotuning. A separate chunk-length ablation found no clear timing winner among 256, 512 and 1024, with identical outputs.

## From a fixed example to a running service

When B finishes or a new request arrives, the layout changes. **Admission** must check the running batch and candidate together. For request `i`, with `b_i` images of `n_i` tokens each:

```text
chunk_size  = gcd(n_1, ..., n_k)
chunk_count = sum(b_i * n_i / chunk_size)
```

The chunk size must meet every request's minimum, and the count must fit every request's maximum. Defaults are **256 tokens** and **128 chunks**. A/B/C uses ten chunks and fits. Adding a 1328² image introduces 6889 tokens: the GCD falls to 1, requiring 17,129 chunks. That image fits alone but cannot join this batch.

These limits control fragmentation, not total memory or attention cost. FIFO also matters: if the first waiting request cannot join, that scheduling pass stops scanning. Qwen-Image permits new requests to join older denoising steps through its default `allow_mixed_step_phases=True` setting; completion and arrival need not wait for the whole batch to empty.

### Shared runtime, model adaptation and backend

The scheduler selects members using lightweight geometry metadata. The worker then validates actual inputs against that decision. `MixFusionDriver` scopes packed execution around the existing denoise step; `ChunkedJointAdapter` builds the layout, applies shared transformations and restores outputs. A mismatch after dispatch raises an error instead of silently regrouping the batch.

![Model declarations feed a common scheduler, driver, adapter and attention path.](/assets/figures/mixfusion/design.svg)

*Figure 3. Model integration declares where layouts change. The shared runtime carries the batch from admission through computation and restoration.*

There are two distinct plans. **`_mixfusion_plan` describes the model's boundaries**: image/position preparation, condition expansion, attention and output restoration. **`PackedExecutionPlan` describes the current batch**: chunk ownership, sequence boundaries and gather/scatter indices. If B leaves, the model declaration stays fixed while the batch plan changes from ten rows to seven. Unchanged shapes and text lengths allow reuse; tensor values still change every step.

Another model in the same layout family can reuse these mechanics after declaring and validating its boundaries. Other layouts can implement the common adapter interface. Supporting a new model still requires checking positions, conditions, sample isolation and restored outputs.

### The same layout on Ascend

Ascend uses this shared scheduling and chunking path. At the tested revisions, its `FLASH_ATTN` backend [reports mask support but **does not advertise multi-document varlen support**](https://github.com/vllm-project/vllm-omni/blob/bb35947c6c629b495ed214e26d21544eaeec2761/vllm_omni/diffusion/attention/backends/flash_attn.py#L357). Its packed kernel contract cannot safely represent arbitrary independent samples, so MixFusion selects masked fixed-length attention groups.

In our example, A forms a 4096-image-token attention group; B and C can share a 3072-token group, with their own positions and separate batch rows. Text is padded and masked within the group. Outside attention, all ten chunks still share token-wise work. When every image has equal length, the shared fallback keeps batch rows directly, caches the text mask and returns contiguous streams for model projections, avoiding per-document repacking in every layer.

<a id="results"></a>

## What the measurements show

MixFusion reduces mixed-resolution denoising-step time on both H200 and Ascend 910B1, and improves HTTP throughput on H200. The results below connect those gains to shared matrix operations and fewer GPU submissions.

<a id="step-time-and-its-sources"></a>

### Denoising-step performance

**NVIDIA H200.** MixFusion reduces the mixed four-image workload's denoising-step time by **13.7%**. The equal-size control stays close to ordinary batching, which already executes all four images together.

Test configuration: Qwen-Image, eager BF16, FlashAttention, TP=1, sequential classifier-free guidance (**CFG**) of 4.0, and a four-image cap. Tested commit: `f56cd71`. Step timing includes batch construction and both CFG forwards.

| Four-image workload | Ordinary → MixFusion step time | Peak allocated memory |
| --- | --- | --- |
| 512², 1024×768, 768×1024, 1024² | 793.1 → 684.4 ms (**−13.7%**) | 52.83 → 53.38 GiB |
| Four 768² images | 543.3 → 547.3 ms | 53.22 → 53.22 GiB |

<a id="ascend-npu-comparison"></a>

**Ascend 910B1.** MixFusion reduces denoising-step time by **5.8%** for the same mixed-resolution workload on one NPU. Equal-size execution differs from ordinary batching by **0.1%**.

Test configuration: Qwen-Image, eager BF16, TP=1, sequential CFG=4, a four-image cap, PyTorch/torch-npu 2.10 and MindIE-SD 3.3.0. Tested code: `bb35947` + [PR #11865](https://github.com/vllm-project/vllm-omni/pull/11865) (`57b4214`).

| Four-image workload | Ordinary → MixFusion step time | Elapsed-time change |
| --- | --- | --- |
| Mixed sizes, as above | 2635.0 → 2483.4 ms | **−5.8%** |
| Four 768² images | 1607.2 → 1608.9 ms | **+0.1%** |

For equal image lengths, the shared attention fallback keeps batch rows directly and caches the text mask. This removes repeated per-document repacking: same-size MixFusion step time falls from **2050.5 to 1608.9 ms** (**−21.5%**) versus the earlier implementation. Across both layouts, the fix preserves the final latent tensor payloads, per-step error records and PNGs for all eight images after 20 denoising steps. The [Ascend data package](https://raw.githubusercontent.com/vllm-project/vllm-project.github.io/1420c789b31982f36c34e8d9e167741d57c4b1c8/assets/figures/mixfusion/ascend-measurements.zip) and [scripts, source hashes and paired images](https://github.com/Bounty-hunter/vllm-project.github.io/tree/92356282e628b7b56fb4371019c9325610d04e0e/experiments/2026-12-10-ascend-fix) record these results.

### Why mixed batches run faster

MixFusion combines token-wise work across resolution groups. In the H200 profile, QKV projection and MLP (feed-forward module) calls fall from **480 to 120**. This changes execution in two useful ways.

**Larger matrix operations.** Multiple small projections become one larger operation. Fixed-weight, equal-token operator tests measure this effect through graph replay: grouped QKV/MLP intervals shrink **3.2%/3.6% at 11,264 tokens**, and **22.1%/40.5% at 704 tokens**. The smaller-token case benefits more from consolidation.

**Fewer submissions.** Three paired Nsight Systems captures show **17,116 → 6,976–6,982 kernels per step**. The median gap before the host enters the next submission API falls from **155.6 to 4.5 ms**. The timeline shows work being submitted more continuously, even though accumulated CUDA activity is slightly higher. A separate twelve-pair unprofiled test reproduces a **13.0%** step-time reduction.

![Full-step activity and gaps, alongside isolated QKV/MLP comparisons.](/assets/figures/mixfusion/mechanism.svg)

*Figure 4. The three paired captures show device activity and submission gaps; the operator tests compare grouped execution at equal token counts. Activity bars summarize durations, not event order.*

These measurements connect the speedup to matrix size and submission frequency. The full-step results include layout conversion and attention execution, so the reported gains already account for that work. Detailed counters and timing definitions are in the [measurement notes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/8fa764296a006b79c1f28337c462ee8ede444128/publication/measurement-notes-20261212.md).

<a id="faster-steps-do-not-guarantee-faster-requests"></a>

### Serving throughput and earlier admission

On H200, HTTP throughput improves **5.9–6.6%** and median request latency falls in both rounds. The test keeps batch cap and client concurrency at four. Each mode replays 32 requests across 512², 768², 1024² and 1536², in two rounds with reversed mode order. All 128 requests succeed.

| HTTP replay | Throughput, requests/s | Median latency, seconds |
| --- | --- | --- |
| Round 1 | 0.1519 → 0.1620 | 22.90 → 21.30 |
| Round 2 | 0.1532 → 0.1622 | 22.74 → 21.26 |

The scheduling trace explains how MixFusion creates fuller batches. In our independent twelve-request test, both modes complete 300 requested denoising steps. Ordinary batching needs 245 executions; MixFusion needs 93, raising average batch membership from **1.22 to 3.23**. Median scheduler admission wait drops from **14.33 to 0.63 seconds**: compatible requests enter an active batch sooner.

![Latency by resolution and batch sizes from an independent scheduler trace.](/assets/figures/mixfusion/fresh-serving.svg)

*Figure 5. Left: end-to-end HTTP latency in two unprofiled rounds. Right: batch membership in the independent twelve-request trace; execution counts are not time-weighted.*

<a id="shared-step-time"></a>

Batch members share the duration of each denoising step. This gives a useful tradeoff to track by resolution: the 512² median falls from **29.9–30.3 to 20.5–20.6 seconds**, while the 1536² median rises from **40.5–40.7 to 49.5–49.6 seconds**. Evaluate both total throughput and latency by image size when choosing the batching policy.

<a id="numerical-agreement-and-image-quality"></a>

<a id="quality"></a>

### Numerical validation

The original validation includes **286 upstream CPU tests**, **12,288 independent admission cases** and **20 attention-reference seeds**, checking layout semantics and sample isolation. Full-model comparisons start from identical states and measure final float RGB outputs across eight prompts, two seed sets and two layouts on H200:

| Comparison | Images | PSNR minimum / median |
| --- | --- | --- |
| Mixed grids: MixFusion versus ordinary | 16 | 22.15 / 30.11 dB |
| Four 768²: MixFusion versus ordinary batch-4 | 16 | 17.28 / 31.09 dB |
| Four 768²: ordinary singletons versus batch-4 | 16 | 16.63 / 30.50 dB |

Ordinary batch-size changes also produce numerical differences, while same-configuration repeats are identical. BF16 kernel shapes and memory layouts affect rounding, and layer-by-layer diagnostics locate differences in joint attention and projection layouts. PSNR describes pixel agreement; **25 dB is a historical numerical reference**.

![Paired ordinary and MixFusion images with amplified differences.](/assets/figures/mixfusion/quality-pairs.webp)

*Figure 6. The same prompt and initial noise produce these pairs; differences are amplified four times.*

Use paired outputs to assess prompt adherence, artifacts and preference alongside the numerical checks. The measurement notes retain the complete comparison protocol and evaluation scope.

<a id="trying-mixfusion"></a>

## Trying MixFusion

[vLLM-Omni v0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) includes the implementation. With the platform's vLLM-Omni environment installed:

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --enable-mixfusion --max-num-seqs 4 \
  --mixfusion-min-chunk-tokens 256 --mixfusion-max-chunks 128
```

The switch enables step execution automatically. To compare ordinary batching, use `--no-enable-mixfusion --step-execution` with the same cap, concurrency and traffic. For the fixed equal-size fallback, use a build containing [PR #11865](https://github.com/vllm-project/vllm-omni/pull/11865).

The current adaptation covers Qwen-Image text-to-image. Editing/reference inputs retain ordinary execution. Sequence parallelism, CFG parallelism and conflicting hooks prevent packed execution; sequential CFG is supported. Service-level MixFusion conflicts with scheduler-paged diffusion KV. See the pinned [compatibility guide](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/docs/user_guide/feature_compatibility.md#mixfusion-mixed-resolution-step-batching) before combining features.

Start with a replay of the service's real resolution mix. Measure completed requests, latency by size, memory and paired output quality. Those measurements determine whether earlier admission and more shared execution are useful for that workload.

<a id="a100-method"></a>
<a id="chunk-ablation"></a>
<a id="compiler-notes"></a>
<a id="earlier-a100"></a>
<a id="h200-method"></a>
<a id="http-method"></a>
<a id="mechanism-method"></a>
<a id="model-declaration"></a>
<a id="numerical-notes"></a>
<a id="plan-reuse"></a>
<a id="stage-notes"></a>

## Sources and reproduction

The [measurement download](https://raw.githubusercontent.com/vllm-project/vllm-project.github.io/2fbca9299bad0499338f5c71a2bdd205b1925dfb/assets/figures/mixfusion/measurement-data.zip) retains the original raw results, protocols and checksums. The [full implementation and measurement notes](https://github.com/vllm-project/vllm-project.github.io/blob/2fbca9299bad0499338f5c71a2bdd205b1925dfb/_posts/2026-12-07-mixfusion.md#implementation-and-measurement-notes) preserve the model declaration, workload definitions, chunk/compilation/cache diagnostics and A100 setup. [Operator and timeline scripts](https://github.com/Bounty-hunter/vllm-project.github.io/tree/41f66e4388bdf8a0adc573d08b3bdc63d88ea14a/experiments/2026-12-08-mechanism) accompany the performance follow-up.

[PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711) implements the shared runtime. The PPoPP 2026 paper [MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420), by Desen Sun, Zepeng Zhao and Yuke Wang, studies a broader system including SLO-aware scheduling, cache management and latency prediction. This article evaluates vLLM-Omni's chunk-based step batching with FIFO admission.
