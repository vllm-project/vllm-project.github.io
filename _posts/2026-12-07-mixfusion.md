---
layout: post
title: "MixFusion in vLLM-Omni: Early Results for Mixed-Resolution Batching"
author: "Yunyang Deng"
date: 2026-12-07
summary: "MixFusion separates reusable mixed-resolution batching machinery from model adaptation in vLLM-Omni. We explain the shared abstractions and evaluate the current Qwen-Image integration."
image: /assets/figures/mixfusion/overview.png
social_image: /assets/figures/mixfusion/overview.png
tags:
  - performance
  - vllm-omni
  - diffusion
---

![MixFusion shares a regular chunk layout while preserving complete per-image attention.](/assets/figures/mixfusion/overview.svg)

*Figure 1. Image tokens share a regular layout for token-wise operations. Joint attention preserves a complete sequence for each sample; this boundary repeats within transformer blocks.*

## TL;DR

MixFusion lets compatible diffusion requests of different resolutions share a denoising step. The batching machinery is shared across models; Qwen-Image is the current model integration. **MixFusion is disabled by default.** We evaluated it on a single H200:

- In a twelve-request scheduler trace, mean batch size rose from **1.22 to 3.23**, and median admission wait fell from **14.33 s to 0.63 s**.
- In a separate unprofiled HTTP replay with the same batch cap and concurrency, throughput improved by **5.9–6.6%**. The benefit was uneven: the 1536² request median increased from about **40.6 s to 49.5 s**.
- Layout checks passed, but some generated images changed with the execution layout. The numerical comparisons below help locate those differences; visual-quality acceptance remains open.

The most promising workload is mixed-resolution traffic that ordinary batching splits into small groups. Start with a replay of the service's actual resolution mix, especially if large-image latency matters. For uniform-resolution traffic, ordinary batching remains a useful baseline: our homogeneous control gained no speed.

## Overview

An image-generation service may receive a square cover, a landscape illustration, and a portrait poster at the same time. The requests share model weights, but different image grids divide them into small execution groups. MixFusion divides image-token sequences into equal-length chunks to share token-wise computation, then restores each sample's complete text-and-image sequence at attention boundaries.

Request admission, the execution driver, layout plans, boundary hooks and packed-attention routing live in shared modules. Each model supplies the integration points for its input preparation, positions, conditioning and attention. We use the Qwen-Image integration to explain those boundaries and measure the resulting execution path.

The implementation is [vLLM-Omni PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711), measured at [`f56cd71`](https://github.com/vllm-project/vllm-omni/tree/f56cd7103dfbded4c39e1ffb5404b484fed376fa) and merged as [`24e8572`](https://github.com/vllm-project/vllm-omni/commit/24e85728aa75083ad31009cf25544ea6462c0aec). The PPoPP 2026 paper [MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420) studies a broader system with SLO-aware scheduling, cache management and latency prediction. Here we focus on vLLM-Omni's chunk-based step batching and its own measurements.

## Configuration

[vLLM-Omni v0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) includes the MixFusion merge; follow that release's installation instructions to try the command below. Our experiments use the earlier implementation snapshot `f56cd71` with a vLLM **0.33.0 dependency**. The [reproduction notes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) record the exact environment.

Throughout the measurements, **dense** means ordinary, unpacked batching by compatible image grid. We use **fixed-length attention** for the non-varlen backend route.

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --enable-mixfusion \
  --max-num-seqs 8 \
  --mixfusion-min-chunk-tokens 256 \
  --mixfusion-max-chunks 128
```

`--enable-mixfusion` also enables step execution, so `--step-execution` is unnecessary here. The minimum chunk length of 256 and maximum chunk count of 128 are the defaults. This example allows eight concurrent sequences; the chunk thresholds control layout admission, while memory capacity still needs to be checked for the target workload.

A useful first test combines 1024×1024, 1024×768 and 768×1024 requests with otherwise compatible settings. Their token counts have a convenient common divisor, as the next example shows.

## How resolution fragments batching

A diffusion model repeatedly executes denoising steps. Each step contains one or more transformer forwards, so the consequences of batch composition recur throughout generation.

vLLM-Omni's step execution updates the running batch at step boundaries. Ordinary step batching uses a compatibility key that includes `height`, `width`, and `resolution`. Different sizes therefore form different compatibility groups even when the model weights are identical.

Consider three requests, each generating one image. With a VAE scale factor of 8 and a latent patch size of 2, every 16 pixels along each spatial axis correspond to one image token:

| Sample | Output H×W | Image-token grid | Image tokens |
| --- | --- | --- | --- |
| A | 1024×1024 | 64×64 | 4096 |
| B | 1024×768 | 64×48 | 3072 |
| C | 768×1024 | 48×64 | 3072 |

A and B have different sequence lengths. B and C have equal lengths, but different spatial grids and rotary position embeddings (RoPE). Sequence length alone is insufficient to describe their model inputs.

Padding is a possible approach, but it requires correct valid-token masks and spatial positions while introducing extra work. MixFusion instead uses the different layout requirements of DiT operations. Linear layers, MLPs, and token-wise normalization can operate on a regular image-stream layout. Position preparation, conditioning, and joint attention retain the information associated with each sample.

## Equal-length chunks for shared computation

For the three samples above, the greatest common divisor (GCD) of the image-token counts is 1024:

```text
chunk_size = gcd(4096, 3072, 3072) = 1024

A -> A0, A1, A2, A3
B -> B0, B1, B2
C -> C0, C1, C2
```

The image stream becomes a tensor with shape `[10, 1024, D]`, where `D` is the feature dimension at the relevant layer. Each row is a chunk. Because the lengths divide exactly, splitting the image tokens requires no padding. Among exact common divisors, the GCD gives the largest chunk length and therefore the fewest chunks for this batch.

The framework retains a mapping from chunks to samples: A owns four rows, B owns three, and C owns three. When one request generates multiple images, each image remains a separate sample, and outputs are collected back into the corresponding request.

**All chunks of an image participate in that image's full attention.** The chunk boundary determines how token-wise work is laid out; the sample boundary determines which tokens can attend to one another.

Spatial positions and conditioning remain sample-specific. RoPE is prepared from each image's original grid, so B and C retain different positions despite having the same token count. Modulation parameters computed per sample are expanded through the chunk mapping, giving every chunk its own sample's conditioning. At the end of the transformer, chunks are reassembled into each sample's output tensor.

### Why chunk before batching?

`stack([A, B, C])` cannot produce a rectangular `[batch, sequence, channels]` tensor when the sequence lengths differ. Chunking supplies equal-length rows without dropping or padding image tokens. Ten rows still represent three images.

The alternatives differ in how much of the model they need to adapt:

| Representation | What makes it correct | Main engineering tradeoff |
| --- | --- | --- |
| Separate batches by spatial grid | Keep the model's original per-image positions and conditions | Small resolution groups may underuse the device |
| Pad images to the longest sequence | Preserve each original grid, mask padding in attention, discard padded outputs | Regular batch interface, with extra token-wise work and potentially extra attention work |
| Concatenate all real tokens into a flat stream | Carry sample boundaries, positions, and sample-specific modulation through the model | Padding-free, but requires flat/segmented equivalents of the affected model operations |
| Stack equal-length image chunks | Map each row to its sample; reconstruct complete sequences for attention | Reuses row-based image operations, at the cost of layout conversion and chunk-admission constraints |

Flat packing is equally valid. Projections on `[sum(n_i), D]` and `[sum(n_i)/g, g, D]` apply the same weights to the same real tokens, so reshaping alone gives no arithmetic advantage. MixFusion itself uses a flat buffer at the variable-length (varlen) attention boundary. The reason to use chunks elsewhere is compatibility with the surrounding model operations.

The common chunked adapter targets dual-stream DiTs whose blocks are token-local apart from joint attention and use per-row modulation. Qwen-Image provides the concrete example here: its image blocks consume batched sequences and broadcast per-row modulation across the sequence dimension. If sample `i` owns chunk `c`, the adapted normalization is:

```text
y[c, t, :] = LayerNorm(x[c, t, :]) * (1 + scale[i, :]) + shift[i, :]
```

The framework computes modulation at sample granularity and expands the result to chunk rows. This preserves the model's `[B, S, D]` interface and its broadcast behavior. A flat implementation could instead use a segmented kernel or gather the condition per token; it need not materialize a full per-token condition tensor. The chunk design favors reuse of existing modules and kernels, with explicit adaptations at the boundaries that need sample information.

Two concrete boundaries show what this reuse means. Each Qwen-Image block's `img_mod` produces sample-conditioned modulation parameters; declaring `MixFusionExpandRows()` repeats those output rows according to chunk ownership, so the existing scale/shift broadcasts still work. At the output, `norm_out` receives a `conditioning_embedding`; `MixFusionExpandArg` expands that argument to match the chunk rows. A flat path would need the equivalent sample-to-token segment mapping at both boundaries. The declaration below makes these adaptations explicit without rewriting the modules.

Splitting and reassembly commute with token-local operations when positions and conditioning stay attached to each token. Attention couples tokens across the whole sample, so its complete sequence must be restored before the operation.

### How much padding would this avoid?

For `B` images with lengths `n_i`, image padding to the longest sequence processes `B * max(n_i)` token positions, while exact chunking and flat packing process `sum(n_i)`. The following are **analytical operation counts**, not latency measurements. The attention columns assume 128 valid text tokens per image and count logical query–key pairs; tiled kernels need not execute exactly this many operations.

| Images, one of each unless stated | Real image tokens | Image tokens after longest-sequence padding | Extra image-token positions | Full joint-attention pairs: unpadded → padded |
| --- | --- | --- | --- | --- |
| 1024², 1024×768, 768×1024 | 10,240 | 12,288 | 20.0% | 38,322,176 → 53,526,528 |
| 512², 768², 1024², 1536² | 16,640 | 36,864 | 121.5% | 112,394,240 → 349,241,344 |
| Four 1024² images | 16,384 | 16,384 | 0% | 71,368,704 → 71,368,704 |

The attention counts are `sum((n_i + 128)^2)` and `B * (max(n_i) + 128)^2`. These savings are relative to this particular padding baseline. Ordinary resolution-bucketed execution already avoids image padding, so MixFusion's opportunity against that baseline comes from sharing execution across groups, not from eliminating tokens that the baseline processed. A single-resolution workload is consequently an essential overhead control.

The 128-token text length is an analytical assumption. The real prompts in our model experiment have 18–24 valid positive-prompt tokens and 12 negative-prompt tokens; image tokens dominate their joint sequences even more strongly.

## Joint attention preserves complete samples

Qwen-Image joint attention operates on text and image tokens. For sample A, the logical sequence is:

```text
[A's valid text tokens | A0 | A1 | A2 | A3]
```

B and C each have their own sequence. Tokens within A retain the model's original attention relationships, while A cannot attend to B or C.

MixFusion selects an execution route based on attention-backend capabilities:

| Backend capability | Execution layout | Sample isolation |
| --- | --- | --- |
| Multi-sequence variable-length attention | Pack joint sequences into a flat buffer and issue one varlen attention call | Sequence boundaries such as `cu_seqlens` separate samples |
| Fixed-length attention with a mask | Group by image length and pad text within each group | Independent batch rows separate samples; the mask excludes padding |
| Other fixed-length routes, including the implementation's quantized-KV route | Group by exact combined text-and-image length | Independent batch rows separate samples; equal lengths avoid padding |

Attention outputs are mapped back to the image chunks and text streams. Fixed-length routes may create several groups inside attention, while the other adapted image-stream operations continue sharing the chunk layout. Each resolution does not need its own complete transformer execution.

These routes trade off grouping, text padding and gather/scatter work. They preserve the same sample boundaries, but batch shapes and kernels can change floating-point reduction order; we test the numerical effects later.

## Checking the whole batch's chunk constraints

Adding one request can reduce the GCD for every image already in a batch. Admission therefore evaluates the running packed requests together with each candidate.

Let request `i` contain `b_i` images, each with `n_i` image tokens:

```text
chunk_size  = gcd(n_1, n_2, ..., n_k)
chunk_count = sum(b_i * n_i / chunk_size)

chunk_size  >= largest min_chunk_tokens in the batch
chunk_count <= smallest max_chunks in the batch
```

The three-sample example uses 10 chunks of length 1024, satisfying thresholds of 256 and 128. Now add an image of 1328×1328 pixels. Its 83×83 token grid contains 6889 tokens. The GCD becomes 1, and the four samples would require 17129 chunks, violating both constraints.

That same image alone occupies one chunk of length 6889. It may pass individual admission while remaining incompatible with the running batch. This illustrates why checking candidates independently is insufficient.

The GCD is the largest padding-free chunk length, not a hardware-autotuned tile size. For the three-image example, choosing 256 instead of 1024 would produce 40 rows rather than 10, with the same 10,240 image tokens and the same attention scope. Smaller rows increase condition replication and layout metadata; their kernel performance still depends on the backend. Conversely, a flat implementation has no common-divisor requirement, so it could admit some combinations that this chunk policy rejects. This is a real flexibility tradeoff.

The thresholds control fragmentation and chunk-row count. They do not establish a fixed bound on total tokens, memory, or attention cost. One chunk can contain 1024 tokens or 6889 tokens, and full attention depends on each sample's combined sequence length.

The described scheduler also retains FIFO ordering. When the first waiting request cannot join the running batch, that scheduling pass stops scanning the waiting queue. Compatible requests behind it may wait as well. Resolution distribution therefore affects both tensor layout and queueing behavior.

The scheduler also has a conditional step-phase check: a step-0 request cannot join a running request past step 0 unless **both requests** allow mixed step phases. Later steps need not have identical step indices. Crucially, `allow_mixed_step_phases` defaults to `True`, and the Qwen-Image pipeline evaluated here does not override it. Thus this rule does not normally force new Qwen-Image requests to wait until the running batch empties. Pipelines that disable mixed phases face an additional admission constraint, which can compound FIFO blocking.

## Integrating layout changes with online execution

### From admission to execution

At startup, the engine collects model capabilities, including the VAE scale factor, patch size, and default dimensions. The host can then estimate image-token shapes from request parameters before allocating latents.

Only eligible requests that pass individual chunk checks receive a relaxed resolution key. Other compatibility settings, including guidance and LoRA, continue to participate in batching. Whether true classifier-free guidance (CFG) is enabled also distinguishes batches: true CFG combines positive- and negative/unconditional-prompt predictions to guide generation. Packed and ordinary dense requests keep separate batch identities.

The worker receives separate latent tensors and checks actual image counts, token counts, dtypes, devices, and model inputs against admission information. It then enables packed execution within the existing denoise step.

Before admission, an unsupported request can retain its ordinary dense identity. After the scheduler dispatches a packed batch, a disagreement is an execution error: silently regrouping it would separate the scheduler's decision from the actual execution. Multi-rank validation coordinates failures so that one rank does not raise while another proceeds into a collective.

### Shared runtime and model adaptation

The shared runtime owns the mechanics of packing. [`MixFusionDriver`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/driver.py) validates the scheduled batch and scopes packed execution around the existing denoise step. The framework's [`ChunkedJointAdapter`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/chunked.py) constructs or reuses the layout and restores outputs; shared hooks apply the declared boundary transformations. Qwen-Image reuses this adapter.

Model adaptation supplies the semantics those mechanisms need. Qwen-Image declares `supports_mixfusion=True`, carries per-request latents through step batching, and connects joint attention to the packed path. Its `_mixfusion_plan` identifies root validation, image input and RoPE preparation, image modulation, and output conditioning:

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

At the joint-attention integration point, Qwen-Image supplies the execution plan and named text stream through attention metadata; the shared attention layer performs packed routing. The declaration identifies where layout transformations belong, while the common adapter and hooks implement those transformations.

Layout metadata can be reused across steps when its cache conditions, including shapes and text lengths, remain unchanged. Model computation still runs at each denoising step. Sequential CFG executes the conditional and unconditional forwards in sequence; CFG parallelism distributes those branches across devices. Our experiments use sequential CFG, with packing applied within each forward.

### Two plans with different lifetimes

The static `_mixfusion_plan` names model boundaries. The dynamic `PackedExecutionPlan` describes the current batch: chunk-to-sample mappings, stream lengths, cumulative sequence boundaries (`cu_seqlens`), and gather/scatter indices. It contains neither model weights nor predictions. Figure 2 shows how the scheduler, driver, adapter, and backend use these two plans.

![Model adaptation declares boundaries, with Qwen-Image currently integrated; the shared MixFusion runtime handles admission, execution, layout plans and packed-attention routing.](/assets/figures/mixfusion/design.svg)

*Figure 2. The upper section is the model adaptation contract, currently supplied by Qwen-Image. The lower section is shared MixFusion machinery. Model declarations are static; execution plans describe the current layout. The existing pipeline owns denoising, CFG, and per-request scheduler updates.*

For another model in the same layout family, adaptation means exposing the corresponding preparation and conditioning boundaries, declaring their transformations, and connecting its pipeline and attention to the shared path. It can reuse the framework packer. A custom [`MixFusionAdapter`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/adapter.py) is the extension point for layouts the declaration cannot express. Each adaptation still needs validation of positional encoding, conditioning, attention isolation and output restoration before its capability is enabled. Backend-specific attention decisions remain in the shared attention layer.

Reuse is structural. The chunked adapter's key contains the ordered latent shapes, padded text shape, and real text lengths. Replacing a request with another of the same shapes and lengths may safely reuse its positional row mapping: the new tensors are supplied to the new forward. Changing text lengths or removing a sample rebuilds the plan. Conditional and unconditional CFG branches have separate cache entries because their text lengths can differ. The driver clears step-owned packed inputs on exit, including exceptional exit; retaining layout metadata must not retain completed requests' latents or embeddings.

## Execution on a single H200

We ran the single-GPU experiments on an **NVIDIA H200**, as confirmed by the host operator. The reproduction notes preserve the original runtime diagnostics.

The experiment uses source `f56cd71`, PyTorch 2.14.0+cu130, vLLM 0.33.0, Diffusers 0.40.0, cuDNN 9.24, eager BF16, FlashAttention, TP=1 and sequential true CFG=4. Both modes use the same Qwen-Image weights; all 27 model-component files match revision `75e0b4be04f60ec59a75f475837eced720f823b6`. [Raw results and checkpoint hashes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) are available separately.

Both modes allowed four images. The dense control grouped compatible requests by their original height and width: four groups for the mixed case and one group for the homogeneous case. After two warmup forwards per mode, we collected six samples with alternating execution order. Timing includes step-batch construction, driver validation and both CFG forwards, with device synchronization around the measurement. It excludes prompt encoding, scheduler updates, VAE decoding, HTTP and queueing. This is an execution experiment, not a serving-throughput result.

| Four-image workload | Median denoise step, dense → MixFusion | Change in elapsed time | Peak allocated GPU memory, dense → MixFusion |
| --- | --- | --- | --- |
| 512², 1024×768, 768×1024, 1024² | 793.1 → 684.4 ms | −13.7% | 52.83 → 53.38 GiB |
| Four 768² images | 543.3 → 547.3 ms | +0.7% | 53.22 → 53.22 GiB |

Peak allocated memory includes resident weights and live tensors. Each timing is a repeat of the same inputs; the serving experiment below uses a mixed request sequence.

Homogeneous batches still use the packed route at this revision. Four 768² images become four rows of 2304 tokens and use varlen attention. They gain no consolidation of resolution groups, but still pay for layout conversion and take different attention and QK/RoPE paths. This makes a homogeneous dense fast path worth exploring, both for overhead and for numerical behavior.

![Measured denoise-step times for mixed and homogeneous requests, and raw measurements from the chunk-length ablation.](/assets/figures/mixfusion/fresh-execution.svg)

*Figure 3. Fresh measurements at `f56cd71`. Left: real encoded prompts and four-image batches, including sequential CFG. Right: a separate pretrained-DiT experiment with fixed synthetic inputs and one forward, without CFG or VAE. Dots are individual measurements; both axes start at zero.*

### Where can the speedup come from?

Each resolution group repeats Python/module dispatch and GPU kernel launches through the transformer. Combining four groups into one reduces those calls while processing the same real image tokens. The original instrumented run shows the change (the supplemental attention run below was collected separately):

| Mixed-workload range | Calls, dense → MixFusion | Inclusive CPU time | Accumulated device time |
| --- | --- | --- | --- |
| Image QKV projection | 480 → 120 | 39.4 → 8.4 ms | 102.6 → 102.2 ms |
| Image MLP | 480 → 120 | 78.0 → 45.0 ms | 275.0 → 278.3 ms |

The counts follow directly from 60 blocks × two CFG branches × four dense groups or one packed group. CPU time falls while device work stays similar, consistent with lower dispatch and launch overhead. Inclusive CPU ranges also contain waits, so they cannot apportion the approximately 109 ms reduction in uninstrumented step time.

To measure attention on both sides, a [supplemental run](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/review-controls.json) instrumented the same outer `Attention.forward` boundary. For the mixed workload, its device time was **85.6 → 144.2 ms**, with 480 → 120 calls; CPU time was 113.4 → 130.4 ms. The packed boundary includes gathering and restoration, so this comparison exposes a real cost. At the broader joint-attention module boundary, which also includes projections and QK/RoPE work, device time was 266.0 → 301.3 ms while CPU time fell from 458.2 → 276.3 ms. The homogeneous attention boundary likewise increased from 73.9 to 99.3 ms of device time.

The profile points to a tradeoff: fewer host-side calls, more work inside packed attention. These nested ranges must not be added. The supplemental uninstrumented medians were 796.2 → 692.3 ms for mixed grids and 546.0 → 553.7 ms for homogeneous grids, matching the direction of the original runs.

### Compilation and graph coverage

We also exercised the production regional-compilation helper with Inductor, dynamic shapes, and Inductor CUDA graphs disabled. Compilation generated kernels, but the attempt reached Dynamo's default recompile limit of eight; the reported guard involved the identity of an `img_mod.forward` hook wrapper. A fresh packed-only process captured 20 graph fragments, also recorded graph breaks, and reached the same per-code-object limit. The [raw compiler counters and timings](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/compile-mixfusion-results.json) make this fallback visible. These measurements do not establish performance under complete compiled execution, so they are excluded from the speedup table. At this revision, capability-based model loading mounts the hooks even when requests retain dense admission.

With `diffusion_use_graph=True`, `QwenImagePipeline` reports no denoise-graph support and stays in eager mode; no graph runner is installed. The speedup measurements in this post therefore apply to eager execution.

### Plan reuse under batch turnover

The supplemental profile recorded 92.9 ms of inclusive CPU time across two mixed-workload `pack_inputs` calls, with **zero actual plan builds**. The source reads `mask.sum(dim=1).tolist()` before checking the key, which can wait for preceding GPU work. Moving synchronization immediately before `pack_inputs` reduced cache-hit host time to **0.09–0.21 ms** and moved **92.5–111.0 ms** of waiting before the second CFG call. It moved the wait rather than removing computation.

A separate [changing-layout experiment](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/turnover-results.json) repeated nine transitions three times, with and without preceding synchronization. Same-layout value replacement reused both CFG plans. Changing one positive prompt's real length rebuilt only its branch; removing or restoring a request rebuilt both. Ordered text lengths matter even when image lengths agree. Returning to an earlier layout also rebuilt it: each CFG branch retains its last layout, not a multi-layout cache. With preceding GPU work synchronized, median host time was **0.13 ms/hit and 0.95 ms/miss**, including 0.85 ms in the actual builder. The serving trace below measures how often turnover occurs in a finite workload.

### Is the largest exact chunk always faster?

We held pretrained DiT weights, synthetic latents, text tensors, and full sample attention fixed, then forced three exact divisors for image lengths 4096, 3072, and 3072. This is an internal adapter ablation, not a public chunk-size configuration. We excluded the first call after changing the layout and rotated the measurement order.

| Chunk length | Chunk rows | Median single forward, six samples | Maximum output difference from GCD layout |
| --- | --- | --- | --- |
| 256 | 40 | 327.46 ms | 0 |
| 512 | 20 | 326.28 ms | 0 |
| 1024, the GCD | 10 | 327.43 ms | 0 |

The outputs were identical for all three layouts. Timing ranges overlap and the medians differ by less than 0.4%, giving no clear winner. GCD minimizes the number of rows without padding; choosing the fastest kernel shape would require a separate search. We have not benchmarked an optimized flat implementation.

## Serving on a single H200

We extended the experiment to the actual HTTP path at `f56cd71`, using the same checkpoint and runtime, TP=1, batch cap four and client concurrency four in both modes. Each leg replays 32 requests: five at 512²/20 steps, ten at 768²/20, fourteen at 1024²/25, and three at 1536²/35. The request order is shuffled with seed 42; image seeds are 6711+i. We restart the server before every leg, exclude four two-step warmups, and reverse the mode order in the second round. E2E starts at HTTP dispatch, excluding the separately recorded client semaphore wait. Throughput divides completed requests by the whole replay window.

The [unprofiled replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-unprofiled-results.json) completed **128/128 measured requests**, each returning one image. Values below are **dense → MixFusion**. Percentiles use linear interpolation over each leg's 32 responses.

| Unprofiled HTTP replay | Throughput, requests/s | E2E P50, seconds | E2E P99, seconds |
| --- | --- | --- | --- |
| Round 1 | 0.1519 → 0.1620 | 22.90 → 21.30 | 51.78 → 49.77 |
| Round 2 | 0.1532 → 0.1622 | 22.74 → 21.26 | 51.65 → 49.73 |

Throughput increased by 5.9–6.6% in these two replays. The resolution-specific medians reveal the tradeoff: 512² requests changed from 29.9–30.3 s to 20.5–20.6 s, while 1536² requests changed from 40.5–40.7 s to 49.5–49.6 s. Figure 4 retains both rounds for every resolution. There are only three 1536² requests per leg, so neither their tails nor the aggregate P99 establish an SLO. This is a finite, closed-loop replay; its queue dispatches a new request when one of the four concurrency slots becomes available.

![Unprofiled HTTP median latency by resolution and batch-size frequencies in a separate instrumented scheduler trace.](/assets/figures/mixfusion/fresh-serving.svg)

*Figure 4. Left: unprofiled HTTP measurements, with one point per resolution and round. Right: batch sizes from the independent twelve-request trace described below. The panels use different experiments; execution counts are not time-weighted.*

### What the stage measurements mean

A separate [profiled replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-results.json) completed 128 requests, with throughput of 0.1533 → 0.1623 and 0.1509 → 0.1623 requests/s in the two rounds. Its profiler synchronizes around modules, so the unprofiled run above supplies the main serving comparison.

Median denoise time credited to a request increased from 6.16–6.18 s to 19.80–19.87 s. Each batch member is credited with the full shared-step duration: a small image can wait less for admission yet spend longer executing beside large images. Summing these per-request durations would count shared work repeatedly. Median VAE decode stayed around 71–72 ms; peak **reserved** memory was 64.11 → 64.34 GiB, a different measure from the earlier allocated-memory table.

The response's `queue_wait_ms` measures orchestrator enqueue-to-handling time, below 0.4 ms at the median here. The following trace measures diffusion-scheduler admission directly.

### Does the scheduler actually form mixed batches?

An independent, instrumented replay uses three requests per resolution, twelve per mode, with the same concurrency and cap. An opt-in observer records every scheduled step and plan-cache lookup. Matching engine IDs to the measured HTTP responses excludes initialization and warmups. Both modes complete all twelve images and all **300 requested denoising steps**.

| Observed in the twelve-request trace | Dense | MixFusion |
| --- | --- | --- |
| Batch executions | 245 | 93 |
| Mean requests per execution, not time-weighted | 1.22 | 3.23 |
| Executions containing different resolutions | 0 | 77 |
| Scheduler admission wait, median / maximum | 14.33 / 53.08 s | 0.63 / 1.30 s |
| New requests joining older, in-flight requests | 0/12 | 11/12 |

The dense trace has waiting requests on 211 scheduling passes; the packed trace has none after admission. New requests joined work already in flight, as Qwen-Image's default mixed-phase setting allows. The latency results above show the other side of that decision: an admitted small image may then execute alongside a larger one.

The packed trace hits **142 of 186 CFG plan lookups (76.3%)**, with 44 rebuilds. That is the cost of batch turnover compared with the fixed-layout probe's complete reuse. The [raw traces and summary](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-summary.json) record the memberships and per-request waits for this replay.

## Earlier A100 results

The tensor-parallel measurements [reported in PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711) compare the MixFusion switch while retaining `--step-execution --max-num-seqs 8` in both modes. The disabled leg can still batch compatible same-resolution requests. The PR also contains an H200 comparison with different batch caps (one versus eight); it is excluded here.

**Environment and scope.** The tensor-parallel runs used Qwen-Image on NVIDIA A100-SXM4-80GB GPUs, BF16, FlashAttention, sequential true CFG 4.0, and eager execution in both modes. TP=2 used two GPUs and TP=4 used four. The tested tree was [`4739d95`](https://github.com/vllm-project/vllm-omni/tree/4739d95ed9938361e4cb4bc6081d04bbf601fe70), preceding the final PR head. The environment used vLLM 0.29.0 with a local serving shim bridging the tree's 0.33 API imports. Because container shared memory was limited to 64 MB, the same shim also configured the diffusion MessageQueue to 1 MiB × 2 chunks and bounded its shared-memory wait to 2 seconds. These are measurements of that evaluation environment, not an unmodified release configuration.

**Workload and method.** Each leg replayed 64 requests: 10 at 512²/20 steps, 20 at 768²/20 steps, 28 at 1024²/25 steps, and 6 at 1536²/35 steps. The official serving benchmark used HTTP `/v1/chat/completions`, client concurrency eight, an unlimited request rate, negative prompts, diffusion seed 1234, and workload seed 42. Eight two-step warmup requests at concurrency eight were excluded. MixFusion used a minimum chunk length of 256 and maximum chunk count of 128. The server restarted before each leg; the second round reversed the execution order. All legs completed 64/64 requests without failures.

Values below are **MixFusion disabled → enabled**. Throughput is successful requests divided by the client measurement window. E2E latency runs from HTTP dispatch through response parsing and excludes client semaphore wait; percentiles use NumPy linear interpolation.

| Configuration | Throughput, requests/s | E2E P50, seconds | E2E P99, seconds |
| --- | --- | --- | --- |
| TP=2, round 1 | 0.1014 → 0.1104 | 76.20 → 62.86 | 123.55 → 128.79 |
| TP=2, round 2 | 0.1014 → 0.1104 | 76.12 → 62.92 | 123.60 → 129.94 |
| TP=4, round 1 | 0.1437 → 0.1724 | 53.51 → 39.96 | 81.90 → 82.45 |
| TP=4, round 2 | 0.1444 → 0.1723 | 53.13 → 40.52 | 81.95 → 83.39 |

![PR-reported A100 throughput and P99 latency for MixFusion disabled and enabled at TP=2 and TP=4, with two rounds each.](/assets/figures/mixfusion/a100-toggle.svg)

*Figure 5. Reported results from PR #6711 at test snapshot `4739d95`, with batch cap eight in both modes and the same evaluation shim. These are the table's reported measurements, not new runs for this article.*

Throughput improved by approximately 8.9% at TP=2 and 19.3–20.0% at TP=4, with lower median latency, but **P99 increased in all four comparisons**. The aggregate data cannot separate the effects of longer shared steps, long requests occupying slots, and FIFO blocking. The workload includes six 1536² requests with 35 steps, making per-resolution traces especially useful. Both rounds replayed the same workload.

## Correctness, numerical agreement and visual quality

### Layout checks

For this article, we reran the final PR snapshot `f56cd71` with Python 3.12.13, PyTorch 2.14.0+cu130, vLLM 0.33.0, and Diffusers 0.40.0. The focused upstream CPU suite completed with **286 passed**, covering MixFusion primitives, hooks, request admission, scheduler integration, Qwen-Image adaptation, and attention routing. The [commands and experiment scripts](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) document the scope.

We also tested the production packing and admission functions against independent references. These checks use CPU float64 tensors and an SDPA reference backend, without pretrained weights:

| Question | Experiment | Observed result |
| --- | --- | --- |
| Does condition expansion preserve each sample's token-local computation? | Compare chunked conditioned LayerNorm with separate per-sample evaluation | Maximum absolute error 0 |
| Does packing preserve full sample attention? | 20 random seeds with unequal image/text lengths; compare segmented and masked routes with independent per-sample attention | Maximum absolute error 6.66×10⁻¹⁶ |
| Can another image influence sample A? | Perturb only B/C's image values and compare A's output | Maximum change 0 |
| Would naive concatenation or independent chunk attention be equivalent? | Deliberately remove sample isolation, or restrict attention to each chunk | Both negative controls disagree on all 20 seeds |
| Is GCD admission equivalent to finding a valid exact divisor? | Exhaustive divisor-search oracle over 12,288 small-domain cases | All agree |
| Does layout reuse depend on tensor values? | Replace values at fixed shapes; then change text lengths or remove a sample | Value changes reuse the plan; structural changes rebuild it |

The [raw layout results](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/layout-results.json) include the inputs and analytical counts. We next check how the real model behaves with BF16 kernels over a full generation trajectory.

### What PSNR measures here

We run independent clones of the same request states for 20 denoising steps, starting from identical encoded prompts and noise. PSNR is computed on decoded float32 RGB in [0,1], before PNG quantization, to measure pixelwise agreement.

We retain **25 dB as the historical numerical reference** so these results can be compared with earlier PR checks. It has not been validated as a visual-quality threshold: PSNR alone does not tell us which image better follows the prompt or has fewer artifacts. The archive keeps every observation and its original `meets_prior_25db_gate` flag.

| Initial four-image layout | Final image PSNR, samples 0–3 | Samples ≥25 dB (reference) |
| --- | --- | --- |
| Mixed grids, MixFusion versus dense | 39.57, 32.01, 37.18, 29.43 dB | 4/4 |
| Four 768² images, MixFusion versus dense | 23.54, 34.13, 23.92, 30.19 dB | 2/4 |

![Dense and MixFusion outputs for examples above and below the historical numerical reference, with amplified differences.](/assets/figures/mixfusion/quality-pairs.webp)

*Figure 6. Sample 0 from each layout, with the same prompt and initial noise. Differences are amplified four times for visibility. The figure does not assign visual-quality labels.*

### Separating repeatability, batch sensitivity and visual quality

The [dense batch-size and repeat controls](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/review-controls.json) distinguish two effects. Repeating either configuration within one loaded process produced identical predictions, latents and RGB at every step. Changing dense batch-4 to four singletons produced PSNR values of 32.47, 36.61, 31.27 and 29.00 dB on the initial inputs. First-step prediction error was 1.10–3.05% for that batch-size change and 1.25–2.74% for MixFusion versus dense batch-4. Similar initial error magnitudes did not imply equal final image differences.

We then fixed [eight prompts, two seed sets and two layouts](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/extended-protocol.md) before running **32 additional images per mode**. Each arm starts from independent state/scheduler clones of the same encoded inputs. SSIM describes local image similarity, using float RGB and an 11×11 Gaussian window; it is not a replacement acceptance threshold.

| Additional comparison | Samples ≥25 dB (reference) | PSNR, minimum / median | SSIM, minimum / median |
| --- | --- | --- | --- |
| Mixed grids: MixFusion versus dense | 14/16 | 22.15 / 30.11 dB | 0.820 / 0.958 |
| Four 768²: MixFusion versus dense batch-4 | 13/16 | 17.28 / 31.09 dB | 0.747 / 0.973 |
| Four 768²: dense singletons versus batch-4 | 15/16 | 16.63 / 30.50 dB | 0.684 / 0.969 |

The dense control reaches 16.63 dB on one storefront/seed case that is also below the reference in the homogeneous MixFusion comparison. Two other MixFusion cases fall below the line while their dense controls stay above it. Both batching changes deserve investigation; dense sensitivity does not explain away the extra MixFusion differences. All [paired observations](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/quality-results.json) are retained.

![Additional image PSNR distributions relative to 25 dB, and first-step block errors under natural and same-input replay.](/assets/figures/mixfusion/extended-validation.svg)

*Figure 7. Left: individual samples and the historical numerical reference. Right: first-step image-stream error against dense; median and range across four images and two CFG branches. Supplying dense inputs to every block isolates local differences from propagation.*

### Where the numerical differences enter

Instrumentation across all 60 blocks found identical first-block inputs, modulation, normalization and image/text QKV projections; the first differences appear inside joint attention. Supplying each packed block with the corresponding dense inputs greatly reduces later errors, showing how local differences propagate through the natural trajectory.

In the [same-QKV replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/attention-results.json), matching QK/RoPE paths makes valid Q/K/V tensors identical. Fixed-length and varlen FlashAttention then agree exactly on the positive CFG branch but differ by about 0.10% relative RMSE on the negative branch. Both differ from FP32 math SDPA by roughly 0.20–0.23%; this alone does not identify a faulty BF16 kernel.

The [projection replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/projection-results.json) reveals a second contribution. Identical positive-branch attention values enter the image projection with different strides: `[7151616, 3072, 1]` for dense slices containing a text-token gap and contiguous `[7077888, 3072, 1]` for restored packed images. Projection outputs differ by 0.278–0.281% relative RMSE; making both inputs contiguous removes that local difference. It is a diagnostic, not a validated full-trajectory correction.

The next quality check is a blinded assessment of prompt adherence, artifacts and pairwise preference on representative traffic, alongside the numerical regression suite. We have not run that assessment or validated a perceptual metric against it. The forty paired images here are diagnostic evidence; [earlier snapshots and thresholds](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) remain in the archive.

## Scope and next steps

At `f56cd71`, the Qwen-Image integration and the common [request admission](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/request.py) and [runtime checks](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/setup.py) support the following configurations:

| Area | Scope |
| --- | --- |
| Current model adaptation and input | Qwen-Image text-to-image, including negative prompts and multiple images; reference-image, editing, and user-supplied-latent requests retain dense execution |
| Execution mode | Step execution; a request-level switch does not enable mixed-resolution batching in request execution mode |
| Parallelism | Sequence parallelism or CFG parallelism greater than one makes packing unavailable; sequential true CFG is distinct from CFG parallelism |
| Runtime configuration | `zero_cond_t` (the model's separate zero-timestep conditioning path), pipeline `attention_kwargs`, or incompatible hooks on the packed path make packing unavailable |
| Configuration conflicts | Service-level MixFusion conflicts with `diffusion_kv_mode=paged_scheduler` and is rejected for unsupported pipelines |
| Batch compatibility | Other compatibility fields and step-phase scheduling rules remain in force |

To evaluate MixFusion for a service, hold the batch cap, concurrency and traffic mix fixed. Compare latency by resolution as well as total throughput, then assess the paired outputs against the service's quality requirements. The H200 results make that resolution breakdown worth doing: small images finished sooner, while large images became slower.

The next implementation work is to stabilize numerical behavior across attention and projection layouts, make compilation reliable, and add a homogeneous dense fast path. The shared runtime is in place; extending model support now means adapting and validating each model's boundaries.

## Related work

[MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420), by Desen Sun, Zepeng Zhao and Yuke Wang (PPoPP 2026), studies patch-level serving with cache management, SLO-aware scheduling and online latency prediction. The vLLM-Omni implementation evaluated here covers the chunk-layout and step-batching portion, with FIFO admission and explicit chunk constraints.

The core implementation is documented in [PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711). At its final head, the main entry points are the [whole-batch chunk check](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/scheduling.py), [packed-attention routes](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/packed_attention.py), and [Qwen-Image model declaration](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py).
