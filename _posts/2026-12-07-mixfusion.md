---
layout: post
title: "MixFusion in vLLM-Omni: Mixed-Resolution Batching for Diffusion Serving"
author: "Yunyang Deng, Desen Sun, Yongxing Ren, Fuyin Wang"
date: 2026-12-07 00:00:00 +0000
last_modified_at: 2026-12-11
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

In separate mixed four-image tests, MixFusion reduces denoising-step time by **13.7% on H200** and **5.8% on Ascend 910B1**. The H200 HTTP test improves throughput by **5.9–6.6%**, with smaller images finishing sooner and large-image latency increasing. The opportunity is traffic that ordinary batching fragments into small resolution groups. Uniform-resolution traffic gained no speed in our control. Visual-quality evaluation remains open.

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

### Step time and its sources

The H200 comparison uses Qwen-Image at `f56cd71`, eager BF16, FlashAttention, TP=1 and sequential classifier-free guidance (**CFG**) of 4.0: positive and negative predictions run in turn. Both modes allow four images. After warmup, six alternating samples measure batch construction, validation and both forwards; prompt encoding, scheduler updates, VAE decoding and HTTP are excluded.

| Four-image workload | Ordinary → MixFusion step time | Peak allocated memory |
| --- | --- | --- |
| 512², 1024×768, 768×1024, 1024² | 793.1 → 684.4 ms (**−13.7%**) | 52.83 → 53.38 GiB |
| Four 768² images | 543.3 → 547.3 ms | 53.22 → 53.22 GiB |

Mixed groups benefit; same-size images gain no consolidation and still pay for conversion. The host operator confirmed H200 hardware; original conflicting runtime identifiers remain in the reproduction notes.

The original profile showed QKV projection and MLP (feed-forward module) calls falling from 480 to 120, but their accumulated device times barely changed. Inclusive CPU timings contain nested work and waits, so they cannot directly explain the roughly 109 ms saved. Packed attention also became more expensive: its measured outer boundary rose from 85.6 to 144.2 ms in a separate profile.

We therefore tested both possible mechanisms directly. With fixed block-0 weights and equal token counts, isolated-operator graph replay reduced QKV/MLP intervals by **3.2%/3.6% at 11,264 tokens**, and **22.1%/40.5% at 704 tokens**. Larger grouped operations help most at small sizes in this test.

Three paired Nsight Systems traces show **17,116 → 6,976–6,982 kernels per step**. Gaps before the host enters the next submission API fall from a median **155.6 to 4.5 ms**, despite slightly more accumulated CUDA activity. A separate twelve-pair unprofiled run reproduces a **13.0%** step-time reduction.

![Full-step activity and gaps, alongside isolated QKV/MLP comparisons.](/assets/figures/mixfusion/mechanism.svg)

*Figure 4. All three paired captures are shown. Activity bars summarize durations, not event order; operator comparisons hold FLOPs fixed.*

These results support size-dependent operator gains and fewer submission gaps. Profiling perturbs timing, so they do not assign exact shares of the original speedup. The operator graph diagnostic does not establish full-pipeline graph support; all full-model results here are eager.

### Ascend NPU comparison

On December 10, we retested on **one Ascend 910B1**, eager BF16, TP=1 and sequential CFG=4, with PyTorch/torch-npu 2.10 and MindIE-SD 3.3.0. The measured source is `bb35947` with merged [PR #11865](https://github.com/vllm-project/vllm-omni/pull/11865) (`57b4214`) backported, keeping the installed stack fixed. Each process uses two warmups per mode and eight alternating timing pairs, with the same four-image cap and timing boundary as above.

| Four-image workload | Ordinary → fixed MixFusion step time | Elapsed-time change |
| --- | --- | --- |
| Mixed sizes, as above | 2635.0 → 2483.4 ms | **−5.8%** |
| Four 768² images | 1607.2 → 1608.9 ms | **+0.1%** |

Mixed batches remain faster; equal-size batches now run close to ordinary batching. The original fallback made same-size traffic 27–28% slower by rebuilding per-document layouts in every attention block. Keeping batch rows directly reduces its MixFusion step from **2050.5 to 1608.9 ms** (**−21.5%**) in this rerun. Software/backend differences keep these results separate from the H200 measurements.

Both modes complete 20-step trajectories for all eight images in each process. The fixed and baseline snapshots produce identical final latent tensor payloads, per-step error records and PNGs. Existing MixFusion-versus-ordinary differences remain; visual-quality evaluation stays open. The [Ascend data package](https://raw.githubusercontent.com/vllm-project/vllm-project.github.io/1420c789b31982f36c34e8d9e167741d57c4b1c8/assets/figures/mixfusion/ascend-measurements.zip) preserves original and follow-up observations; [scripts, source hashes and paired images](https://github.com/Bounty-hunter/vllm-project.github.io/tree/92356282e628b7b56fb4371019c9325610d04e0e/experiments/2026-12-10-ascend-fix) document the fix verification.

### Faster steps do not guarantee faster requests

The H200 HTTP test keeps batch cap and client concurrency at four. Each mode replays 32 requests across 512², 768², 1024² and 1536², in two rounds with reversed mode order. All 128 requests succeed. End-to-end latency runs from HTTP dispatch through response parsing.

| HTTP replay | Throughput, requests/s | Median latency, seconds |
| --- | --- | --- |
| Round 1 | 0.1519 → 0.1620 | 22.90 → 21.30 |
| Round 2 | 0.1532 → 0.1622 | 22.74 → 21.26 |

Throughput improves **5.9–6.6%**, but resolution changes the picture. The 512² median falls from **29.9–30.3 to 20.5–20.6 seconds**; the 1536² median rises from **40.5–40.7 to 49.5–49.6 seconds**. Each leg contains only three large images, too few to establish a tail-latency guarantee.

![Latency by resolution and batch sizes from an independent scheduler trace.](/assets/figures/mixfusion/fresh-serving.svg)

*Figure 5. Left: two unprofiled HTTP rounds. Right: an independent twelve-request scheduling trace; execution counts are not time-weighted.*

That trace is our own experiment: twelve requests per mode, with batch cap and concurrency four. Both complete 300 requested denoising steps. Ordinary batching needs 245 executions; MixFusion needs 93, raising average membership from **1.22 to 3.23**. Median scheduler admission wait falls from **14.33 to 0.63 seconds**. This measures earlier entry into a batch, not a throughput multiplier.

<a id="shared-step-time"></a>

Earlier entry can also mean longer shared steps. A separate stage profile records median per-request denoising time rising from **6.16–6.18 to 19.80–19.87 seconds**. Each request is charged the full duration of its shared steps; summing these times double-counts shared work. These are separate runs, so their medians cannot be combined into a latency decomposition.

Earlier A100 measurements in PR #6711 likewise improve throughput while increasing P99 in all four comparisons. They use different hardware, parallelism and runtime, so they are a separate dataset. Together, the results make per-resolution latency essential when evaluating a batching policy.

<a id="quality"></a>

### Numerical agreement and image quality

The original validation includes 286 upstream CPU tests, 12,288 independent admission cases and 20 attention-reference seeds. They check layout semantics and sample isolation. Full-model BF16 execution additionally changes kernel shapes and memory layouts, which can change the generation trajectory.

On H200, across eight prompts, two seed sets and two layouts, we compare final float RGB outputs from identical starting states:

| Comparison | Images | PSNR minimum / median |
| --- | --- | --- |
| Mixed grids: MixFusion versus ordinary | 16 | 22.15 / 30.11 dB |
| Four 768²: MixFusion versus ordinary batch-4 | 16 | 17.28 / 31.09 dB |
| Four 768²: ordinary singletons versus batch-4 | 16 | 16.63 / 30.50 dB |

Ordinary batch-size changes also alter images, while same-configuration repeats were identical. That control does not explain all additional MixFusion differences. PSNR measures pixel agreement, not prompt adherence or visual acceptability; **25 dB is only a historical numerical reference**.

![Paired ordinary and MixFusion images with amplified differences.](/assets/figures/mixfusion/quality-pairs.webp)

*Figure 6. The same prompt and initial noise produce these pairs; differences are amplified four times.*

Layer-by-layer diagnostics locate the first differences in joint attention and additional differences in projection layout. They help explain propagation, but do not establish a quality fix. **Blinded human evaluation remains unfinished.** Assess representative prompts for adherence, artifacts and preference alongside numerical regression checks.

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
