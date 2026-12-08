---
layout: post
title: "MixFusion in vLLM-Omni: Mixed-Resolution Batching for Diffusion Serving"
author: "Yunyang Deng, Desen Sun, Yongxing Ren, Fuyin Wang"
date: 2026-12-07 00:00:00 +0000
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

![Ordinary batching separates A, B and C by image grid; MixFusion combines their chunks into one execution group.](/assets/figures/mixfusion/batching-problem.svg)

*Figure 1. These three otherwise compatible requests form three ordinary resolution groups or one MixFusion group within a denoising forward. Colors track the original samples in this grouping schematic.*

## TL;DR

MixFusion lets compatible diffusion requests of different resolutions share a denoising step: one update of their images during generation. The batching machinery is shared across models; Qwen-Image is the current model integration. **MixFusion is disabled by default.** For this article, we ran new experiments on a single H200:

- **Requests joined the denoising batch sooner.** In our instrumented replay of the same **12 requests per mode**, mean batch size rose from **1.22 to 3.23**, and median scheduler admission wait fell from **14.33 s to 0.63 s** (batch cap and concurrency four).
- **The mixed four-image denoising step was 13.7% faster: 793.1 → 684.4 ms.** In a separate unprofiled HTTP replay—**two rounds, 32 requests per mode per round**, with the same batch cap and concurrency—throughput improved by **5.9–6.6%**. The 1536² request median increased from about **40.6 s to 49.5 s**; each mode had only three such requests per round.
- With the same prompt and starting noise, some final images change with batching layout. **Ordinary batching also shows this sensitivity**, with additional differences on the MixFusion path. [Visual-quality evaluation remains open](#quality).

The most promising workload is mixed-resolution traffic that ordinary batching splits into small groups. Start with a replay of the service's actual resolution mix, especially if large-image latency matters. For uniform-resolution traffic, ordinary batching remains a useful baseline: our homogeneous control gained no speed.

Detailed [implementation and measurement notes](#model-declaration) follow the service configuration.

## Why mixed resolutions split the batch

An image-generation service may receive a square cover, a landscape illustration, and a portrait poster at the same time. The requests share model weights, but different image grids divide them into small execution groups. MixFusion divides image-token sequences into equal-length chunks to share token-wise computation, then restores each sample's complete text-and-image sequence at attention boundaries.

The implementation is [vLLM-Omni PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711), measured at [`f56cd71`](https://github.com/vllm-project/vllm-omni/tree/f56cd7103dfbded4c39e1ffb5404b484fed376fa) and merged as [`24e8572`](https://github.com/vllm-project/vllm-omni/commit/24e85728aa75083ad31009cf25544ea6462c0aec). The PPoPP 2026 paper [MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420) studies a broader system with SLO-aware scheduling, cache management and latency prediction. Here we focus on vLLM-Omni's chunk-based step batching and its own measurements.

Throughout the measurements, **dense** means ordinary, unpacked batching by compatible image grid. It is the baseline with MixFusion disabled.

<a id="worked-example"></a>

A diffusion model repeatedly executes denoising steps. Each step contains one or more transformer forwards, so the consequences of batch composition recur throughout generation.

vLLM-Omni's step execution updates the running batch at step boundaries. Ordinary step batching uses a compatibility key that includes `height`, `width`, and `resolution`. Different sizes therefore form different compatibility groups even when the model weights are identical.

Consider three requests, each generating one image. Here an **image token** is a feature vector for a patch of the model’s latent grid. With a VAE scale factor of 8 and a latent patch size of 2, every 16 pixels along each spatial axis correspond to one image token:

| Sample | Output H×W | Image-token grid | Image tokens |
| --- | --- | --- | --- |
| A | 1024×1024 | 64×64 | 4096 |
| B | 1024×768 | 64×48 | 3072 |
| C | 768×1024 | 48×64 | 3072 |

A and B have different sequence lengths. B and C have equal lengths, but one grid is tall and the other wide. Their rotary position embeddings (**RoPE**) encode those spatial positions, so equal token counts do not make their inputs interchangeable.

A diffusion transformer (**DiT**) contains two kinds of work. A linear projection or token-wise normalization transforms each token independently; attention lets tokens exchange information. MixFusion shares the first kind across resolutions and preserves each image’s full sequence for the second. Padding can also make lengths equal, but adds work and needs masks to keep padded positions out of attention.

## How three images share a denoising step

<a id="six-step-example"></a>

> [!NOTE]
>
> **Worked example: three images, six steps**
>
> 1. **Convert pixels to a token grid, then count.** A: `1024×1024 → 64×64 → 4096`; B: `1024×768 → 64×48 → 3072`; C: `768×1024 → 48×64 → 3072`.
> 2. **Choose a common chunk length.** The greatest common divisor (GCD) is `gcd(4096, 3072, 3072) = 1024`.
> 3. **Split into equal-length rows.** A contributes four rows, B three and C three. Every row has 1,024 tokens.
> 4. **Share token-wise computation.** Stack the ten rows into `[10, 1024, D]`, where `D` is the layer's feature dimension. Each row keeps its sample's positions and conditions.
> 5. **Restore each sample for joint attention.** Joint attention lets text and image tokens exchange information. A's text and all four A chunks form one sequence; B and C form their own. Return the image outputs to the chunk layout afterward. **This layout conversion repeats at attention boundaries throughout the transformer.**
> 6. **Restore the outputs.** After the transformer finishes, join each sample's chunks and return its output to the original request.

![MixFusion shares a regular chunk layout while preserving complete per-image attention.](/assets/figures/mixfusion/overview.svg)

*Figure 2. Follow image A (blue): its four chunks share token-wise computation with B and C, then rejoin A’s text for full attention. No token from B or C enters A’s attention. The outputs return to the chunk layout, and this conversion repeats within transformer blocks.*

### Arrange token-wise work in equal-length rows

Steps 2–4 of the [worked example](#six-step-example) produce ten rows without padding. Choosing the greatest common divisor (GCD) gives the largest length that divides every image sequence exactly, and therefore the fewest rows for this batch. Projections and token-wise normalization can consume these rows because each token is transformed independently. The remaining task is to keep its original position and sample conditions attached to it.

The framework retains a mapping from chunks to samples: A owns four rows, B owns three, and C owns three. These are ten pieces of three token sequences; the images are not resized or generated as separate crops. When one request generates multiple images, each image is a separate sample, and its output returns to the corresponding request.

**All chunks of an image participate in that image's full attention.** The chunk boundary determines how token-wise work is laid out; the sample boundary determines which tokens can attend to one another.

Positions and conditioning follow each sample through this rearrangement. RoPE comes from the original grid, so B and C keep their different spatial positions. If A’s per-sample condition is `sA`, its four rows all receive `sA`:

```text
chunks        conditions
A0 A1 A2 A3 : sA sA sA sA
B0 B1 B2    : sB sB sB
C0 C1 C2    : sC sC sC
```

After the transformer, the chunk-to-sample mapping restores each request’s outputs.

### Restore complete samples for attention

Attention introduces a dependency that token-wise operations do not have: a token must read other tokens in its sample. Qwen-Image joint attention connects text and image tokens, so A’s chunks must become one complete logical sequence again:

```text
[A's valid text tokens | A0 | A1 | A2 | A3]
```

B and C each have their own sequence. An A0 token can attend to A3 and A’s text, but never to B or C. This keeps the model’s full-image attention even though the earlier operations used chunks.

A variable-length (**varlen**) attention call can process several such sequences together. For a concrete example, give each image 128 text tokens: A’s joint sequence has 4,224 tokens, while B and C each have 3,200. Their cumulative boundaries are `cu_seqlens = [0, 4224, 7424, 10624]`. The intervals tell the backend which tokens belong together; placing the sequences in one buffer does not let them attend across those boundaries. The text length is illustrative; the padding comparison below uses the same assumption.

MixFusion selects a route based on what the attention backend supports. **Fixed-length attention** below means the non-varlen route:

| Backend capability | Execution layout | Sample isolation |
| --- | --- | --- |
| Multi-sequence variable-length attention | Pack joint sequences into a flat buffer and issue one varlen attention call | Sequence boundaries such as `cu_seqlens` separate samples |
| Fixed-length attention with a mask | Group by image length and pad text within each group | Independent batch rows separate samples; the mask excludes padding |
| Other fixed-length routes, including the implementation's quantized-KV route | Group by exact combined text-and-image length | Independent batch rows separate samples; equal lengths avoid padding |

Attention outputs are mapped back to the image chunks and text streams. Fixed-length routes may create several groups inside attention, while the other adapted image-stream operations continue sharing the chunk layout. Each resolution does not need its own complete transformer execution.

These routes trade off grouping, text padding and gather/scatter work. They preserve the same sample boundaries, but batch shapes and kernels can change floating-point reduction order; we test the numerical effects later.

### Why choose chunks over padding or a flat stream?

The attention boundary shows how to preserve complete samples. Between attention calls, we still need a regular layout for the image-stream operations: `stack([A, B, C])` cannot produce a rectangular `[batch, sequence, channels]` tensor when the sequence lengths differ. Chunking supplies equal-length rows without dropping or padding image tokens. Ten rows still represent three images.

The alternatives differ in how much of the model they need to adapt, including **modulation**: adjusting a token’s features using its sample’s conditioning parameters.

| Representation | What makes it correct | Main engineering tradeoff |
| --- | --- | --- |
| Separate batches by spatial grid | Keep the model's original per-image positions and conditions | Small resolution groups may underuse the device |
| Pad images to the longest sequence | Preserve each original grid, mask padding in attention, discard padded outputs | Regular batch interface, with extra token-wise work and potentially extra attention work |
| Concatenate all real tokens into a flat stream | Carry sample boundaries, positions, and sample-specific modulation through the model | Padding-free, but requires flat/segmented equivalents of the affected model operations |
| Stack equal-length image chunks | Map each row to its sample; reconstruct complete sequences for attention | Reuses row-based image operations, at the cost of layout conversion and chunk-admission constraints |

Flat packing is equally valid. Projections on `[sum(n_i), D]` and `[sum(n_i)/g, g, D]` apply the same weights to the same real tokens, so reshaping alone does not reduce the arithmetic count. Equal FLOPs do not imply equal runtime: grouping and layout can change kernel selection, hardware efficiency and submission overhead. MixFusion itself uses a flat buffer at the variable-length (varlen) attention boundary. The reason to use chunks elsewhere is compatibility with the surrounding model operations.

The shared chunked adapter targets dual-stream DiTs with token-wise operations outside joint attention and per-row modulation. Qwen-Image fits this layout: it keeps text and image tokens in separate streams until joint attention, and its image layers accept `[rows, tokens, features]` tensors with one set of conditioning parameters per row. Repeating A’s parameters over its four chunk rows lets those layers keep working as written. In the normalization below, `c` is a chunk, `t` a token within it, and `i` the sample that owns the chunk; `scale` and `shift` are that sample’s conditioning parameters:

```text
y[c, t, :] = LayerNorm(x[c, t, :]) * (1 + scale[i, :]) + shift[i, :]
```

The framework computes modulation at sample granularity and expands the result to chunk rows. This preserves the model's `[B, S, D]` interface and its broadcast behavior. A flat implementation could instead use a segmented kernel or gather the condition per token; it need not materialize a full per-token condition tensor. The chunk design favors reuse of existing modules and kernels, with explicit adaptations at the boundaries that need sample information.

Thus A0 and A1 can share a projection without interacting, while attention must also connect A0 to A3. Figure 2 shows the layout change that preserves both behaviors.

### How much padding would this avoid?

For `B` images with lengths `n_i`, image padding to the longest sequence processes `B * max(n_i)` token positions, while exact chunking and flat packing process `sum(n_i)`. The following are **analytical operation counts**, not latency measurements. The attention columns assume 128 valid text tokens per image and count logical query–key pairs; tiled kernels need not execute exactly this many operations.

| Images, one of each unless stated | Real image tokens | Image tokens after longest-sequence padding | Extra image-token positions | Full joint-attention pairs: unpadded → padded |
| --- | --- | --- | --- | --- |
| 1024², 1024×768, 768×1024 | 10,240 | 12,288 | 20.0% | 38,322,176 → 53,526,528 |
| 512², 768², 1024², 1536² | 16,640 | 36,864 | 121.5% | 112,394,240 → 349,241,344 |
| Four 1024² images | 16,384 | 16,384 | 0% | 71,368,704 → 71,368,704 |

The three-image example would process 20% more image-token positions if padded; equal-sized images have no such padding overhead. The attention counts are `sum((n_i + 128)^2)` and `B * (max(n_i) + 128)^2`. Ordinary resolution-bucketed batching already avoids image padding, so MixFusion’s opportunity against that baseline is sharing execution across groups.

The 128-token text length is an analytical assumption. The real prompts in our model experiment have 18–24 valid positive-prompt tokens and 12 negative-prompt tokens; image tokens dominate their joint sequences even more strongly.

## Which requests can share a step?

The three-image layout is fixed so far. In a service, B may finish while another request arrives. Chunk ownership changes, and the common divisor may change as well. **Admission** decides whether that new request can join the current denoising batch. Because its token length can change the layout of every image already running, the check includes the running batch and the candidate together.

Let request `i` contain `b_i` images, each with `n_i` image tokens:

```text
chunk_size  = gcd(n_1, n_2, ..., n_k)
chunk_count = sum(b_i * n_i / chunk_size)

chunk_size  >= largest min_chunk_tokens in the batch
chunk_count <= smallest max_chunks in the batch
```

The three-sample example uses 10 chunks of length 1024, satisfying the defaults: at least 256 tokens per chunk and at most 128 chunks. Now add an image of 1328×1328 pixels. Its 83×83 token grid contains 6889 tokens. The GCD becomes 1, and the four samples would require 17129 chunks, violating both constraints.

That same image alone occupies one chunk of length 6889. It may pass individual admission while remaining incompatible with the running batch. This illustrates why checking candidates independently is insufficient.

The GCD is the largest padding-free chunk length, not a hardware-autotuned tile size. For the three-image example, choosing 256 instead of 1024 would produce 40 rows rather than 10, with the same 10,240 image tokens and the same attention scope. Smaller rows increase condition replication and layout metadata; their kernel performance still depends on the backend. Conversely, a flat implementation has no common-divisor requirement, so it could admit some combinations that this chunk policy rejects. This is a real flexibility tradeoff.

The thresholds control fragmentation and chunk-row count. Memory and full-attention cost also depend on the actual sequence lengths: one chunk can contain 1024 tokens or 6889 tokens. Capacity planning therefore needs both the chunk constraints and the workload’s token sizes.

The described scheduler also retains FIFO ordering. When the first waiting request cannot join the running batch, that scheduling pass stops scanning the waiting queue. Compatible requests behind it may wait as well. Resolution distribution therefore affects both tensor layout and queueing behavior.

The scheduler also has a conditional step-phase check: a step-0 request cannot join a running request past step 0 unless **both requests** allow mixed step phases. Later steps need not have identical step indices. Crucially, `allow_mixed_step_phases` defaults to `True`, and the Qwen-Image pipeline evaluated here does not override it. Thus this rule does not normally force new Qwen-Image requests to wait until the running batch empties. Pipelines that disable mixed phases face an additional admission constraint, which can compound FIFO blocking.

## A shared runtime with model-specific boundaries

These admission rules need to agree with the tensors the worker will actually execute. The shared framework carries that agreement from scheduling through layout construction and output restoration. A model adaptation identifies the boundaries where its positions, conditions or attention require a transformation. Qwen-Image is the first integration, using this common runtime for the batching mechanics.

### From admission to execution

The host scheduler decides which requests to run; the worker prepares and executes their model inputs. At startup, the engine collects model capabilities, including the VAE scale factor, patch size, and default dimensions. The host can then estimate token shapes before allocating the latent tensors that represent the images being denoised.

Only eligible requests that pass individual chunk checks receive a relaxed resolution key. Other compatibility settings, including guidance and LoRA, continue to participate in batching. Whether true classifier-free guidance (CFG) is enabled also distinguishes batches: true CFG combines positive- and negative/unconditional-prompt predictions to guide generation. Packed and ordinary dense requests keep separate batch identities.

The worker receives separate latent tensors and checks actual image counts, token counts, dtypes, devices, and model inputs against admission information. It then enables packed execution within the existing denoise step.

Before admission, an unsupported request can retain its ordinary dense identity. After the scheduler dispatches a packed batch, a disagreement is an execution error: silently regrouping it would separate the scheduler's decision from the actual execution. Multi-rank validation coordinates failures so that one rank does not raise while another proceeds into a collective.

### Shared runtime and model adaptation

The shared runtime owns the mechanics of packing. [`MixFusionDriver`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/driver.py) validates the scheduled batch and scopes packed execution around the existing denoise step. The framework's [`ChunkedJointAdapter`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/chunked.py) constructs or reuses the layout and restores outputs; shared hooks apply the declared boundary transformations. Qwen-Image reuses this adapter.

The model tells the shared runtime three things: how to prepare each image and its positions, where per-sample conditions must expand to chunk rows, and where to restore complete samples for attention and output. Qwen-Image declares these boundaries in `_mixfusion_plan`, passes separate request latents through step batching, and connects its joint attention to the shared path. The [declaration and its two conditioning hooks](#model-declaration) are included at the end for readers adapting another model.

Qwen-Image passes its execution plan and named text stream through attention metadata; the shared attention layer handles backend routing.

Layout metadata can be reused across steps; model computation still runs each time. Our sequential CFG runs the two branches in turn, with packing inside each forward. CFG parallelism would distribute those branches across devices.

### Two plans with different lifetimes

The two names refer to different information. **`_mixfusion_plan` describes the model:** which operations need a layout change. **`PackedExecutionPlan` describes this batch:** which chunks belong to A, B and C, where their sequences start, and how to gather and restore their tokens. It contains neither weights nor predictions.

If B finishes and leaves, the model declaration stays the same. The batch plan changes from ten rows for A/B/C to seven for A/C, with new indices. This is the distinction shown in Figure 3.

![Model adaptation declares boundaries, with Qwen-Image currently integrated; the shared MixFusion runtime handles admission, execution, layout plans and packed-attention routing.](/assets/figures/mixfusion/design.svg)

*Figure 3. Read the upper box as the model’s integration instructions and the lower flow as one packed execution. Follow scheduler → driver → adapter, then the image-compute/attention loop. The green box holds the current batch layout. The existing pipeline still owns denoising, CFG and per-request scheduler updates.*

For another model in the same layout family, adaptation means exposing the corresponding preparation and conditioning boundaries, declaring their transformations, and connecting its pipeline and attention to the shared path. It can reuse the framework packer. A custom [`MixFusionAdapter`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/adapter.py) is the extension point for layouts the declaration cannot express. Each adaptation still needs validation of positional encoding, conditioning, attention isolation and output restoration before its capability is enabled. Backend-specific attention decisions remain in the shared attention layer.

Plan reuse depends on ordered shapes and text lengths, with separate entries for the two CFG branches. The driver clears step-owned inputs on exit, including errors; retaining layout metadata must not retain completed requests’ tensors. The [turnover measurements](#plan-reuse) show when rebuilding occurs.

<a id="results"></a>

## What the experiments show

The design shares image-stream execution across resolution groups and adds layout conversion at attention boundaries. The experiments measure the balance between those savings and costs, first for a denoising step, then for complete HTTP requests and generated images. The following evaluation was run for this article on H200. [Earlier A100 results from PR #6711](#earlier-a100) use a different setup and are recorded separately.

### Execution on a single H200

We ran the single-GPU experiments on an **NVIDIA H200**, as confirmed by the host operator. The reproduction notes preserve the original runtime diagnostics.

The mixed-resolution workload made a denoising step **13.7% faster**, while the same-resolution control gained no speed. Both modes used Qwen-Image, source `f56cd71`, eager BF16, FlashAttention, one GPU and a four-image cap. Sequential true CFG runs both positive and negative branches for each step. The [exact environment and timing method](#h200-method) are recorded below.

In the mixed case, ordinary batching executes four resolution groups; MixFusion combines them. The table measures one denoising step, including both CFG forwards, across six samples per mode. Prompt encoding, VAE decoding, HTTP and queueing are outside this timing. These stages return in the service measurement that follows.

| Four-image workload | Median denoise step, dense → MixFusion | Change in elapsed time | Peak allocated GPU memory, dense → MixFusion |
| --- | --- | --- | --- |
| 512², 1024×768, 768×1024, 1024² | 793.1 → 684.4 ms | −13.7% | 52.83 → 53.38 GiB |
| Four 768² images | 543.3 → 547.3 ms | +0.7% | 53.22 → 53.22 GiB |

Peak allocated memory includes resident weights and live tensors. Each timing repeats the same inputs. These results apply to eager execution; [compilation attempts](#compiler-notes) hit recompilation limits, and the pipeline did not install a denoise CUDA Graph runner.

Homogeneous batches still use the packed route at this revision. Four 768² images become four rows of 2304 tokens and use varlen attention. They gain no consolidation of resolution groups, but still pay for layout conversion and take different attention and QK/RoPE paths. This makes a homogeneous dense fast path worth exploring, both for overhead and for numerical behavior.

![Measured denoise-step times for mixed and homogeneous requests, and raw measurements from the chunk-length ablation.](/assets/figures/mixfusion/fresh-execution.svg)

*Figure 4. Read the left panel for the mixed-resolution gain and the same-resolution overhead control. The right panel asks a different question: does chunk length alone change speed? Left: real prompts, four images and sequential CFG. Right: a separate pretrained-DiT experiment with fixed synthetic inputs and one forward, without CFG or VAE. Dots show individual measurements; both axes start at zero. The [chunk-length ablation method and table](#chunk-ablation) are in the optional notes.*

#### Where can the speedup come from?

To explain the step-time gain, we need to distinguish more efficient matrix operations from less waiting between GPU operations. Combining resolution groups could help either. The original profile counts instrumented **module calls**, rather than individual CUDA kernel launches (the supplemental attention run below was collected separately):

| Mixed-workload range | Calls, dense → MixFusion | Inclusive CPU time | Accumulated device time |
| --- | --- | --- | --- |
| Image QKV projection | 480 → 120 | 39.4 → 8.4 ms | 102.6 → 102.2 ms |
| Image MLP | 480 → 120 | 78.0 → 45.0 ms | 275.0 → 278.3 ms |

The counts follow directly from 60 blocks × two CFG branches × four dense groups or one packed group. Despite the fourfold reduction in module calls, QKV and MLP show no clear reduction in accumulated device time. Inclusive CPU ranges contain nested calls and waits, so their drop alone cannot apportion the approximately 109 ms step-time gain. The call-count change makes the submission path worth examining alongside matrix efficiency.

A separate [supplemental run](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/review-controls.json) measured the same outer `Attention.forward` boundary on both sides. Device time increased from **85.6 to 144.2 ms** for mixed grids, including packed gathering and restoration. The broader joint-attention module, including projections and QK/RoPE work, increased from **266.0 to 301.3 ms**. The homogeneous attention boundary also cost more: **73.9 → 99.3 ms**.

The profile points to a tradeoff: fewer host-side calls, more work inside packed attention. These measured ranges are nested, so their times cannot be added. The supplemental uninstrumented medians were 796.2 → 692.3 ms for mixed grids and 546.0 → 553.7 ms for homogeneous grids, matching the direction of the original runs. To separate operator efficiency from host waiting, we next measured isolated operators and full-step GPU timelines.

#### Testing the two mechanisms directly

In a December 8 follow-up, we used the actual block-0 QKV and image MLP weights, comparing four separate groups with one combined call at equal token counts and FLOPs. An **isolated-operator CUDA Graph replay** reduces Python submission gaps. At the workload's 11,264 image tokens, the combined operator interval was **3.2% shorter for QKV and 3.6% for MLP**; at 704 tokens, the reductions were **22.1% and 40.5%**. Larger matrix operations can help, especially at small sizes. These warm-operator measurements exclude the surrounding model and do not establish hardware saturation. [Methods and effective TFLOPS](#mechanism-method) follow below.

We also collected three paired full-step traces with Nsight Systems. A separate process, without Nsight, measured **790.8 → 688.0 ms** over twelve pairs, a **13.0%** elapsed-time reduction consistent with the original result. The trace itself shows:

| Nsight diagnostic, three steps per mode | Ordinary | MixFusion |
| --- | --- | --- |
| Actual CUDA kernels per step | 17,116 | 6,976–6,982 |
| CUDA activity union, median | 659.4 ms | 674.3 ms |
| Time without traced CUDA activity, median | 213.0 ms | 17.8 ms |
| Traced wall time, median | 873.2 ms | 692.1 ms |

Overlapping kernels, copies and memsets count once in the activity union. Matching GPU events to their CUDA submission APIs finds a median **155.6 → 4.5 ms** of internal gaps before the host even enters the API for the next GPU operation. This interval includes host work before submission, whose components are not separated here. The traces show fewer kernels and less waiting for submission despite slightly more GPU activity. Together with the operator tests, they support both size-dependent operator gains and reduced submission gaps.

**Tracing changes the timing**, especially for ordinary batching: its median rises from 790.8 to 873.2 ms. The first ordinary capture is slower still, at 999.9 ms; all three are retained in Figure 5. We therefore do not subtract these diagnostic columns to explain the earlier 109 ms gain. Per-column medians also need not add up. The [paired samples, activity events and analysis](https://github.com/Bounty-hunter/vllm-project.github.io/tree/41f66e4388bdf8a0adc573d08b3bdc63d88ea14a/experiments/2026-12-08-mechanism) make the distinction reproducible.

![Nsight activity and gaps for all three paired captures, plus isolated QKV and MLP timing reductions across token counts.](/assets/figures/mixfusion/mechanism.svg)

*Figure 5. Top: CUDA activity and its complement within each synchronized step; bars summarize durations, not event order. Bottom: reduction in median isolated-operator graph-replay time, with equal FLOPs in both modes. This graph diagnostic does not imply full-pipeline CUDA Graph support.*

### Serving on a single H200

A faster shared forward is one part of request latency. Requests also join at different times and may spend their remaining steps alongside larger images. We therefore replayed mixed-resolution requests through the actual HTTP service, keeping batch cap and client concurrency at **four** in both modes, with the same checkpoint and runtime. Each mode handled 32 requests per round across 512², 768², 1024² and 1536²; we ran two rounds and reversed the mode order. The [workload and timing boundaries](#http-method) are recorded below.

The [unprofiled replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-unprofiled-results.json) completed **128/128 measured requests**, each returning one image. Values are **dense → MixFusion**. E2E is the time from HTTP dispatch through response parsing; P50 is the median, and P99 describes the slow end of these 32-response samples. Percentiles use linear interpolation.

| Unprofiled HTTP replay | Throughput, requests/s | E2E P50, seconds | E2E P99, seconds |
| --- | --- | --- | --- |
| Round 1 | 0.1519 → 0.1620 | 22.90 → 21.30 | 51.78 → 49.77 |
| Round 2 | 0.1532 → 0.1622 | 22.74 → 21.26 | 51.65 → 49.73 |

Throughput increased by 5.9–6.6% in these two replays. The resolution-specific medians reveal the tradeoff: 512² requests changed from 29.9–30.3 s to 20.5–20.6 s, while 1536² requests changed from 40.5–40.7 s to 49.5–49.6 s. Figure 6 retains both rounds for every resolution. There are only three 1536² requests per leg, so neither their tails nor the aggregate P99 establish an SLO. This is a finite, closed-loop replay; its queue dispatches a new request when one of the four concurrency slots becomes available.

![Unprofiled HTTP median latency by resolution and batch-size frequencies in a separate instrumented scheduler trace.](/assets/figures/mixfusion/fresh-serving.svg)

*Figure 6. Left: unprofiled HTTP measurements, with one point per resolution and round. Right: batch sizes from the independent twelve-request trace described below. The panels use different experiments; execution counts are not time-weighted.*

#### Does the scheduler actually form mixed batches?

To see what the scheduler actually did, we ran a separate instrumented replay on the same H200 setup: **12 requests per mode**, three at each of 512², 768², 1024² and 1536². The batch cap and concurrency stayed at four. Twelve is the total workload, not the batch size. Both modes completed all twelve images and all **300 requested denoising steps**.

The observer records each scheduled step and plan-cache lookup; engine IDs are matched to HTTP responses to exclude initialization and warmups. Here **admission wait** is the time a request spends waiting to join the denoising batch. It is one part of request latency, not the full HTTP time or the orchestrator’s `queue_wait_ms`.

| Observed in the twelve-request trace | Dense | MixFusion |
| --- | --- | --- |
| Batch executions | 245 | 93 |
| Mean requests per execution, not time-weighted | 1.22 | 3.23 |
| Executions containing different resolutions | 0 | 77 |
| Scheduler admission wait, median / maximum | 14.33 / 53.08 s | 0.63 / 1.30 s |
| New requests joining older, in-flight requests | 0/12 | 11/12 |

Each batch execution advances its member requests by one step. The averages in the table are therefore `300 / 245 ≈ 1.22` and `300 / 93 ≈ 3.23`: the same total work is grouped into fewer executions. Throughput need not increase in the same proportion, because the executions have different costs.

The dense trace has waiting requests on 211 scheduling passes; the packed trace has none after admission. New requests joined work already in flight, as Qwen-Image’s default mixed-phase setting allows. Earlier admission can also mean sharing a step with a larger image; the HTTP replay above is where we measure the resulting end-to-end latency.

The packed trace hits **142 of 186 CFG plan lookups (76.3%)**, with 44 rebuilds. The [cache timing experiment](#plan-reuse) measures the cost of those layout changes. The [raw traces and summary](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-summary.json) record batch membership and per-request waits.

<a id="shared-step-time"></a>

Earlier admission also changes which requests share the remaining denoising steps. In a [separate stage-profiled HTTP replay](#stage-notes), median per-request denoise time rose from **6.16–6.18 s to 19.80–19.87 s**. Each request is credited with the full duration of every shared step it joins, so summing these times would count shared step time repeatedly. This run is separate from both the twelve-request trace and the unprofiled HTTP replay; its medians cannot be combined with theirs to decompose the latency change. It illustrates the scheduling tradeoff: a request can enter sooner and then spend longer in shared steps. The resolution-specific HTTP results show why admission wait and completion latency both matter when choosing a batching policy.

[Earlier A100 measurements](#earlier-a100) show a related tradeoff at a different scale. With batch cap eight, throughput improved by approximately **8.9% at TP=2** and **19.3–20.0% at TP=4**, with lower median latency, while **P99 increased in all four comparisons**. Hardware, parallelism, workload and the older runtime with its compatibility shim all differ from the H200 setup. These datasets support examining latency distributions alongside throughput, rather than comparing their percentages as a hardware result. The H200 per-resolution breakdown identifies the large-image regression; the aggregate A100 percentiles do not identify which resolutions caused their tail increase.

<a id="quality"></a>

### Correctness, numerical agreement and visual quality

The same layout changes also affect batch shapes, attention routes and memory strides. We first check that packing preserves sample boundaries and conditions, then follow the real model’s numerical behavior through a complete generation trajectory.

#### Layout checks

At snapshot `f56cd71`, the focused upstream CPU suite completed with **286 passed**, covering primitives, hooks, admission, scheduler integration, Qwen-Image and attention routing. The [commands and experiment scripts](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) record the environment and scope.

We also tested the production packing and admission functions against independent references. These checks use CPU float64 tensors and an SDPA reference backend, without pretrained weights:

| Question | Experiment | Observed result |
| --- | --- | --- |
| Does condition expansion preserve each sample's token-local computation? | Compare chunked conditioned LayerNorm with separate per-sample evaluation | Maximum absolute error 0 |
| Does packing preserve full sample attention? | 20 random seeds with unequal image/text lengths; compare segmented and masked routes with independent per-sample attention | Maximum absolute error 6.66×10⁻¹⁶ |
| Can another image influence sample A? | Perturb only B/C's image values and compare A's output | Maximum change 0 |
| Would naive concatenation or independent chunk attention be equivalent? | Deliberately remove sample isolation, or restrict attention to each chunk | Both negative controls disagree on all 20 seeds |
| Is GCD admission equivalent to finding a valid exact divisor? | Exhaustive divisor-search oracle over 12,288 small-domain cases | All agree |
| Does layout reuse depend on tensor values? | Replace values at fixed shapes; then change text lengths or remove a sample | Value changes reuse the plan; structural changes rebuild it |

In these reference tests, conditions stay with the intended samples and attention stays within sample boundaries. Full-model image outputs still need their own checks. The [raw layout results](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/layout-results.json) include the inputs and analytical counts. We next check how the real model behaves with BF16 kernels over a full generation trajectory.

#### What PSNR measures here

We run independent clones of the same request states for 20 denoising steps, starting from identical encoded prompts and noise. PSNR is computed on decoded float32 RGB in [0,1], before PNG quantization, to measure pixelwise agreement.

Higher PSNR means closer pixel values; it does not rank prompt adherence or image quality. For example, rendering a storefront twice may produce different lettering or texture while keeping the scene recognizable. Whether that difference is acceptable needs a task-level assessment. We retain **25 dB as the historical numerical reference** for comparison with earlier PR checks, not as a validated visual-quality threshold. The archive keeps every observation and its original `meets_prior_25db_gate` flag.

| Initial four-image layout | Final image PSNR, samples 0–3 | Samples ≥25 dB (reference) |
| --- | --- | --- |
| Mixed grids, MixFusion versus dense | 39.57, 32.01, 37.18, 29.43 dB | 4/4 |
| Four 768² images, MixFusion versus dense | 23.54, 34.13, 23.92, 30.19 dB | 2/4 |

Even when image sizes match, switching to the packed path can change the final output. The expanded checks therefore cover both mixed and homogeneous layouts.

![Dense and MixFusion outputs for examples above and below the historical numerical reference, with amplified differences.](/assets/figures/mixfusion/quality-pairs.webp)

*Figure 7. Sample 0 from each layout, with the same prompt and initial noise. Differences are amplified four times for visibility.*

#### Separating repeatability, batch sensitivity and visual quality

The [dense batch-size and repeat controls](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/review-controls.json) separate repeatability from batch sensitivity. Repeating either configuration within one loaded process produced identical predictions, latents and RGB at every step. Switching ordinary batch-4 to singletons changed the outputs, even without MixFusion. The expanded comparison below tests both batching changes on the same inputs.

We then fixed [eight prompts, two seed sets and two layouts](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/extended-protocol.md) before running **32 additional images per mode**. Each arm starts from independent state/scheduler clones of the same encoded inputs. SSIM adds a local image-similarity measurement, using float RGB and an 11×11 Gaussian window.

| Additional comparison | Samples ≥25 dB (reference) | PSNR, minimum / median | SSIM, minimum / median |
| --- | --- | --- | --- |
| Mixed grids: MixFusion versus dense | 14/16 | 22.15 / 30.11 dB | 0.820 / 0.958 |
| Four 768²: MixFusion versus dense batch-4 | 13/16 | 17.28 / 31.09 dB | 0.747 / 0.973 |
| Four 768²: dense singletons versus batch-4 | 15/16 | 16.63 / 30.50 dB | 0.684 / 0.969 |

The dense control reaches 16.63 dB on one storefront/seed case that is also below the reference in the homogeneous MixFusion comparison. Two other MixFusion cases fall below the line while their dense controls stay above it. Both batching changes deserve investigation; dense sensitivity does not explain away the extra MixFusion differences. All [paired observations](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/quality-results.json) are retained.

![Additional image PSNR distributions relative to 25 dB, and first-step block errors under natural and same-input replay.](/assets/figures/mixfusion/extended-validation.svg)

*Figure 8. Left: individual samples and the historical numerical reference. Right: first-step image-stream error against dense; median and range across four images and two CFG branches. Supplying dense inputs to every block isolates local differences from propagation.*

#### Where the numerical differences enter

Instrumentation across all 60 blocks found identical first-block inputs, modulation, normalization and image/text QKV projections; the first differences appear inside joint attention. Supplying each packed block with the corresponding dense inputs greatly reduces later errors, showing how local differences propagate through the natural trajectory.

We also found that identical attention values can produce slightly different projection outputs when their memory layouts differ. The [attention and projection replays](#numerical-notes) isolate these effects, narrowing the investigation to attention arithmetic and projection layout.

**Visual-quality evaluation remains open.** The next check is a blinded assessment of prompt adherence, artifacts and pairwise preference on representative traffic, alongside the numerical regression suite. We have not run that assessment or validated a perceptual metric against it. The forty paired images here are diagnostic evidence; [earlier snapshots and thresholds](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) remain in the archive.

<a id="trying-mixfusion"></a>

## Trying MixFusion in a service

To evaluate MixFusion for a service, hold the batch cap, concurrency and traffic mix fixed. Compare latency by resolution as well as total throughput, then assess the paired outputs against the service's quality requirements. The H200 results make that resolution breakdown worth doing: small images finished sooner, while large images became slower.

### Configuration

[vLLM-Omni v0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) includes the MixFusion merge; follow that release's installation instructions to try the command below. Our experiments use the earlier implementation snapshot `f56cd71` with a vLLM **0.33.0 dependency**. The [reproduction notes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) record the exact environment.

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --enable-mixfusion \
  --max-num-seqs 8 \
  --mixfusion-min-chunk-tokens 256 \
  --mixfusion-max-chunks 128
```

`--enable-mixfusion` also enables step execution, so `--step-execution` is unnecessary here. The minimum chunk length of 256 and maximum chunk count of 128 are the defaults. This example allows eight concurrent sequences; the chunk thresholds control layout admission, while memory capacity still needs to be checked for the target workload.

A useful first test is the 1024×1024, 1024×768 and 768×1024 combination used in the worked example, with otherwise compatible settings. The command allows eight sequences; use four to match the batch cap in our H200 comparison.

### Supported combinations

At `f56cd71`, the Qwen-Image integration and the common [request admission](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/request.py) and [runtime checks](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/setup.py) support the following configurations:

| Area | Scope |
| --- | --- |
| Current model adaptation and input | Qwen-Image text-to-image, including negative prompts and multiple images; reference-image, editing, and user-supplied-latent requests retain dense execution |
| Execution mode | Step execution; a request-level switch does not enable mixed-resolution batching in request execution mode |
| Parallelism | Sequence parallelism or CFG parallelism greater than one makes packing unavailable; sequential true CFG is distinct from CFG parallelism |
| Runtime configuration | `zero_cond_t` (the model's separate zero-timestep conditioning path), pipeline `attention_kwargs`, or incompatible hooks on the packed path make packing unavailable |
| Configuration conflicts | Service-level MixFusion conflicts with `diffusion_kv_mode=paged_scheduler` and is rejected for unsupported pipelines |
| Batch compatibility | Other compatibility fields and step-phase scheduling rules remain in force |

The next implementation work is to stabilize numerical behavior across attention and projection layouts, make compilation reliable, and add a homogeneous dense fast path. The shared runtime is in place; extending model support now means adapting and validating each model's boundaries.

## Implementation and measurement notes

The [measurement data package](/assets/figures/mixfusion/measurement-data.zip) keeps the original JSON results, the follow-up operator measurements and timeline events, experiment protocols and a SHA-256 manifest alongside this post. Detailed links below open individual files in the pinned author archive; the downloadable copy does not depend on that fork remaining available. Reproduction scripts and historical snapshots remain in the linked archive.

<a id="model-declaration"></a>

### Qwen-Image’s model declaration

This is the declaration used by the shared runtime. The root sets eligibility requirements; the remaining entries name input, position and conditioning boundaries.

```python
_mixfusion_plan = {
    "": MixFusionRoot(
        request=MixFusionImageRequest(default_true_cfg_scale=4.0),
        disabled_if=("zero_cond_t",),
        required_inputs=("img_shapes", "txt_seq_lens"),
        unsupported_inputs=("image_latents",),
    ),
    "image_rope_prepare": MixFusionChunkOutputs(
        per_request_args=("hidden_states", "img_shapes"),
        outputs=(
            ChunkedOutput(seq_dim=1),
            ChunkedOutput(seq_dim=0),
            PerRequestOutput(),
        ),
    ),
    "transformer_blocks.*.img_mod": MixFusionExpandRows(),
    "norm_out": MixFusionExpandArg(arg_name="conditioning_embedding"),
}
```

Two concrete boundaries show what this reuse means. Each Qwen-Image block's `img_mod` produces sample-conditioned modulation parameters; declaring `MixFusionExpandRows()` repeats those output rows according to chunk ownership, so the existing scale/shift broadcasts still work. At the output, `norm_out` receives a `conditioning_embedding`; `MixFusionExpandArg` expands that argument to match the chunk rows. A flat path would need the equivalent sample-to-token segment mapping at both boundaries. This declaration makes these adaptations explicit without rewriting the modules.

<a id="h200-method"></a>

### H200 environment and step timing

The experiment uses source `f56cd71`, PyTorch 2.14.0+cu130, vLLM 0.33.0, Diffusers 0.40.0, cuDNN 9.24, eager BF16, FlashAttention, TP=1 and sequential true CFG=4. Both modes use the same Qwen-Image weights; all 27 model-component files match revision `75e0b4be04f60ec59a75f475837eced720f823b6`. [Raw results and checkpoint hashes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) are available separately.

Both modes allowed four images. The dense control grouped compatible requests by their original height and width: four groups for the mixed case and one group for the homogeneous case. After two warmup forwards per mode, we collected six samples with alternating execution order. Timing includes step-batch construction, driver validation and both CFG forwards, with device synchronization around the measurement. It excludes prompt encoding, scheduler updates, VAE decoding, HTTP and queueing. This is an execution experiment, not a serving-throughput result.

<a id="http-method"></a>

### HTTP workload and timing

We extended the experiment to the actual HTTP path at `f56cd71`, using the same checkpoint and runtime, TP=1, batch cap four and client concurrency four in both modes. Each leg replays 32 requests: five at 512²/20 steps, ten at 768²/20, fourteen at 1024²/25, and three at 1536²/35. The request order is shuffled with seed 42; image seeds are 6711+i. We restart the server before every leg, exclude four two-step warmups, and reverse the mode order in the second round. E2E starts at HTTP dispatch, excluding the separately recorded client semaphore wait. Throughput divides completed requests by the whole replay window.

<a id="stage-notes"></a>

### How shared denoising time is counted

A separate [profiled replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-results.json) completed 128 requests, with throughput of 0.1533 → 0.1623 and 0.1509 → 0.1623 requests/s in the two rounds. Its profiler synchronizes around modules, so the unprofiled run above supplies the main serving comparison.

The [per-request denoising result](#shared-step-time) is discussed with the scheduler trace above. Median VAE decode stayed around 71–72 ms; peak **reserved** memory was 64.11 → 64.34 GiB, distinct from allocated memory in the execution table.

The response's `queue_wait_ms` measures orchestrator enqueue-to-handling time, below 0.4 ms at the median here. The twelve-request trace measures diffusion-scheduler admission directly.

<a id="chunk-ablation"></a>

### Is the largest exact chunk always faster?

We held pretrained DiT weights, synthetic latents, text tensors, and full sample attention fixed, then forced three exact divisors for image lengths 4096, 3072, and 3072. This is an internal adapter ablation, not a public chunk-size configuration. We excluded the first call after changing the layout and rotated the measurement order.

| Chunk length | Chunk rows | Median single forward, six samples | Maximum output difference from GCD layout |
| --- | --- | --- | --- |
| 256 | 40 | 327.46 ms | 0 |
| 512 | 20 | 326.28 ms | 0 |
| 1024, the GCD | 10 | 327.43 ms | 0 |

The outputs were identical for all three layouts. Timing ranges overlap and the medians differ by less than 0.4%, giving no clear winner. GCD minimizes the number of rows without padding; choosing the fastest kernel shape would require a separate search. We have not benchmarked an optimized flat implementation.

<a id="mechanism-method"></a>

### Operator and timeline follow-up

The independent operator test uses pretrained block-0 weights and fixed synthetic BF16 inputs. Its four groups contain `[1024, 3072, 3072, 4096]` tokens at the original scale; the sweep scales those lengths together. Contiguous input views are prepared outside timing. Each isolated graph repeats the operator four times; the table divides its CUDA-event interval by four and reports medians over twenty alternating pairs. These intervals still include device scheduling between kernels. Eager wall/event timings and output checks are in the data package.

| Operator | Total image tokens | Isolated graph interval, separate → combined | Effective GEMM TFLOPS, separate → combined |
| --- | --- | --- | --- |
| QKV | 704 | 0.089 → 0.069 ms | 449.9 → 577.7 |
| MLP | 704 | 0.269 → 0.160 ms | 394.8 → 663.1 |
| QKV | 2,816 | 0.237 → 0.209 ms | 672.9 → 762.1 |
| MLP | 2,816 | 0.730 → 0.668 ms | 582.7 → 636.9 |
| QKV | 11,264 | 0.977 → 0.946 ms | 652.9 → 674.4 |
| MLP | 11,264 | 2.758 → 2.659 ms | 616.6 → 639.6 |
| QKV | 22,528 | 1.961 → 1.895 ms | 650.4 → 673.1 |
| MLP | 22,528 | 5.547 → 5.375 ms | 613.3 → 632.8 |

The larger gains at small token counts show why equal FLOPs cannot predict equal runtime. Effective GEMM FLOPs are `2 * total_tokens * sum(matrix_weight_elements)`; the MLP interval also includes GELU and bias, whose FLOPs are excluded from this numerator. Warm block-0 replay differs from traversing all 60 layers, so these values are not a decomposition of the full-step gain. Grouped and combined outputs were identical on these test inputs.

The full-step follow-up reuses the original prompts, seeds, input hashes, BF16, eager execution, TP=1 and sequential CFG. It warms each mode three times, then reverses order across twelve unprofiled pairs. A second process collects three pairs with Nsight Systems 2026.1.3, CUDA/NVTX tracing and CPU sampling disabled. The published activity-only SQLite preserves all timestamps needed to recompute unions, gaps and kernel counts; the first capture is not discarded. Source, model and input metadata match between the two processes. No Nsight Compute counters were collected, so no Tensor Core or bandwidth-utilization claim follows from these tests.

<a id="compiler-notes"></a>

### Compilation and graph coverage

Regional compilation generated kernels but hit Dynamo’s eight-recompile limit, with a guard involving an `img_mod.forward` hook wrapper. A fresh packed-only process also recorded graph breaks and hit the limit. The [compiler records](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/compile-mixfusion-results.json) therefore do not establish fully compiled performance. Hooks are mounted even for dense admission at this revision. `diffusion_use_graph=True` also leaves this Qwen-Image pipeline in eager mode without a denoise graph runner. All reported speedups apply to eager execution.

<a id="plan-reuse"></a>

### Plan reuse under batch turnover

An apparent **92.9 ms** in `pack_inputs` included GPU waiting, with **zero plan builds**. Synchronizing before the call moved that wait outside it; cache-hit host time became **0.09–0.21 ms**. This changed attribution, not the amount of computation.

The [turnover experiment](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/turnover-results.json) confirms that replacing values at fixed shapes and text lengths reuses plans. Changing a positive prompt’s length rebuilds that CFG branch; removing or restoring a request rebuilds both. Each branch keeps only its last layout. With preceding GPU work synchronized, median host time was **0.13 ms/hit and 0.95 ms/miss**. These measurements characterize reuse; they are not additional serving speedups.

<a id="earlier-a100"></a>

### Earlier A100 results

The tensor-parallel measurements [reported in PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711) compare the MixFusion switch while retaining `--step-execution --max-num-seqs 8` in both modes. The disabled leg can still batch compatible same-resolution requests. The PR also contains an H200 comparison with different batch caps (one versus eight); it is excluded here.

These earlier runs used two or four A100-SXM4-80GB GPUs, with batch cap and concurrency eight and 64 requests per mode per round. They used an older code snapshot and a local serving compatibility shim, so they are a separate dataset from our H200 runs. The [environment, shim and workload](#a100-method) are documented below.

Values below are **MixFusion disabled → enabled**. Throughput is successful requests divided by the client measurement window. E2E latency runs from HTTP dispatch through response parsing and excludes client semaphore wait; percentiles use NumPy linear interpolation.

| Configuration | Throughput, requests/s | E2E P50, seconds | E2E P99, seconds |
| --- | --- | --- | --- |
| TP=2, round 1 | 0.1014 → 0.1104 | 76.20 → 62.86 | 123.55 → 128.79 |
| TP=2, round 2 | 0.1014 → 0.1104 | 76.12 → 62.92 | 123.60 → 129.94 |
| TP=4, round 1 | 0.1437 → 0.1724 | 53.51 → 39.96 | 81.90 → 82.45 |
| TP=4, round 2 | 0.1444 → 0.1723 | 53.13 → 40.52 | 81.95 → 83.39 |

![PR-reported A100 throughput and P99 latency for MixFusion disabled and enabled at TP=2 and TP=4, with two rounds each.](/assets/figures/mixfusion/a100-toggle.svg)

*Figure 9. Reported results from PR #6711 at test snapshot `4739d95`, with batch cap eight in both modes and the same evaluation shim. These are the table's reported measurements, not new runs for this article.*

Throughput improved by approximately 8.9% at TP=2 and 19.3–20.0% at TP=4, with lower median latency, but **P99 increased in all four comparisons**. The aggregate data cannot separate the effects of longer shared steps, long requests occupying slots, and FIFO blocking. The workload includes six 1536² requests with 35 steps, making per-resolution traces especially useful. Both rounds replayed the same workload.

<a id="a100-method"></a>

### Earlier A100 setup

**Environment and scope.** The tensor-parallel runs used Qwen-Image on NVIDIA A100-SXM4-80GB GPUs, BF16, FlashAttention, sequential true CFG 4.0, and eager execution in both modes. TP=2 used two GPUs and TP=4 used four. The tested tree was [`4739d95`](https://github.com/vllm-project/vllm-omni/tree/4739d95ed9938361e4cb4bc6081d04bbf601fe70), preceding the final PR head. The environment used vLLM 0.29.0 with a local serving shim bridging the tree's 0.33 API imports. Because container shared memory was limited to 64 MB, the same shim also configured the diffusion MessageQueue to 1 MiB × 2 chunks and bounded its shared-memory wait to 2 seconds. These are measurements of that evaluation environment, not an unmodified release configuration.

**Workload and method.** Each leg replayed 64 requests: 10 at 512²/20 steps, 20 at 768²/20 steps, 28 at 1024²/25 steps, and 6 at 1536²/35 steps. The official serving benchmark used HTTP `/v1/chat/completions`, client concurrency eight, an unlimited request rate, negative prompts, diffusion seed 1234, and workload seed 42. Eight two-step warmup requests at concurrency eight were excluded. MixFusion used a minimum chunk length of 256 and maximum chunk count of 128. The server restarted before each leg; the second round reversed the execution order. All legs completed 64/64 requests without failures.

<a id="numerical-notes"></a>

### Attention and projection diagnostics

In the [same-QKV replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/attention-results.json), matching QK/RoPE paths makes valid Q/K/V tensors identical. Fixed-length and varlen FlashAttention then agree exactly on the positive CFG branch but differ by about 0.10% relative RMSE on the negative branch. Both differ from FP32 math SDPA by roughly 0.20–0.23%; this alone does not identify a faulty BF16 kernel.

The [projection replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/projection-results.json) reveals a second contribution. Identical positive-branch attention values enter the image projection with different strides: `[7151616, 3072, 1]` for dense slices containing a text-token gap and contiguous `[7077888, 3072, 1]` for restored packed images. Projection outputs differ by 0.278–0.281% relative RMSE; making both inputs contiguous removes that local difference. It is a diagnostic, not a validated full-trajectory correction.

## Related work

[MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420), by Desen Sun, Zepeng Zhao and Yuke Wang (PPoPP 2026), studies patch-level serving with cache management, SLO-aware scheduling and online latency prediction. The vLLM-Omni implementation evaluated here covers the chunk-layout and step-batching portion, with FIFO admission and explicit chunk constraints.

The core implementation is documented in [PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711). At its final head, the main entry points are the [whole-batch chunk check](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/scheduling.py), [packed-attention routes](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/packed_attention.py), and [Qwen-Image model declaration](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py).
