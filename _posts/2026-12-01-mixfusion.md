---
layout: post
title: "MixFusion in vLLM-Omni: Batching Mixed-Resolution Diffusion Requests"
author: "dengyunyang"
summary: "How MixFusion organizes mixed-resolution Qwen-Image requests into a shared chunk layout while preserving per-image attention, spatial positions, and conditioning in vLLM-Omni."
image: /assets/figures/mixfusion/overview.png
tags:
  - performance
  - vllm-omni
  - diffusion
---

## Overview

An image-generation service may receive a square cover, a landscape illustration, and a portrait poster at the same time. These requests use the same model weights, but their different image grids can prevent them from sharing a batch. A busy queue can consequently produce several small batches instead of one larger execution group.

MixFusion addresses this fragmentation in vLLM-Omni's diffusion step execution. It divides image-token sequences into equal-length chunks so compatible requests can share token-wise computation. At joint-attention boundaries, it organizes each sample's complete text and image sequence, preserving that sample's spatial positions, conditioning, and attention scope.

The design combines three pieces:

- **A regular image-stream layout:** chunks from different resolutions share the same tensor shape.
- **Explicit sample boundaries:** attention includes every chunk of the same image and excludes other samples.
- **Coordinated admission and execution:** the host checks the whole batch's chunk constraints; the worker validates actual inputs before constructing the layout.

This article presents the design and an interim evaluation of Qwen-Image text-to-image support in [PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711), at head [`f56cd71`](https://github.com/vllm-project/vllm-omni/tree/f56cd7103dfbded4c39e1ffb5404b484fed376fa), merged as [`24e8572`](https://github.com/vllm-project/vllm-omni/commit/24e85728aa75083ad31009cf25544ea6462c0aec). It explains the representation choices and framework abstractions, then tests layout semantics, chunk-size sensitivity, pretrained model execution, and image quality. Fresh experiments show a mixed-workload benefit alongside unresolved quality cases; historical serving measurements provide a separate view of throughput and tails.

## Configuration

The [CLI at the evaluated source revision](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/entrypoints/cli/serve.py) exposes the following configuration for builds containing PR #6711. The [reproduction notes](/assets/figures/mixfusion/reproduce/README.md) record the source and dependency versions used for this evaluation; this is not a release installation guide.

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --enable-mixfusion \
  --max-num-seqs 8 \
  --mixfusion-min-chunk-tokens 256 \
  --mixfusion-max-chunks 128
```

`--enable-mixfusion` automatically enables step execution; no additional `--step-execution` flag is needed. The values 256 and 128 are the defaults, shown explicitly so they can be adjusted. This example permits up to eight concurrent sequences; capacity still depends on the workload and hardware. The two thresholds constrain chunk length and chunk count; they do not replace a device-memory capacity assessment.

A useful initial workload combines 1024×1024, 1024×768, and 768×1024 requests with otherwise compatible settings. These dimensions share a convenient chunk size. Enabling MixFusion does not make every request eligible: model capabilities, input types, and the remaining batch-compatibility rules still apply.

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

![Three image resolutions share a ten-chunk image layout; joint attention reconstructs an independent full text-and-image sequence for each sample.](/assets/figures/mixfusion/overview.svg)

*Figure 1. Image tokens share a regular layout for token-wise operations. Joint attention preserves a complete sequence for each sample. The attention boundary repeats within transformer blocks.*

**A chunk is an execution-layout unit, not an attention window.** Every chunk of A participates in A's full joint attention. Chunking does not turn an image into independently generated regions.

Spatial positions and conditioning remain sample-specific. RoPE is prepared from each image's original grid, so B and C retain different positions despite having the same token count. Modulation parameters computed per sample are expanded through the chunk mapping, giving every chunk its own sample's conditioning. At the end of the transformer, chunks are reassembled into each sample's output tensor.

### Why chunk before batching?

The first obstacle is a tensor contract. `stack([A, B, C])` cannot make a rectangular `[batch, sequence, channels]` tensor when the sequence lengths differ. Chunking supplies rectangular rows without discarding tokens or padding the image stream. It does **not** create additional user requests: ten chunk rows still represent three images.

There are several valid ways to handle this obstacle:

| Representation | What makes it correct | Main engineering tradeoff |
| --- | --- | --- |
| Separate batches by spatial grid | Keep the model's original per-image positions and conditions | Small resolution groups may underuse the device |
| Pad images to the longest sequence | Preserve each original grid, mask padding in attention, discard padded outputs | Regular batch interface, with extra token-wise work and potentially extra attention work |
| Concatenate all real tokens into a flat stream | Carry sample boundaries, positions, and sample-specific modulation through the model | Padding-free, but requires flat/segmented equivalents of the affected model operations |
| Stack equal-length image chunks | Map each row to its sample; reconstruct complete sequences for attention | Reuses row-based image operations, at the cost of layout conversion and chunk-admission constraints |

**Flat packing is a valid alternative.** A linear projection on `[sum(n_i), D]` and one on `[sum(n_i)/g, g, D]` apply the same weights to the same number of real tokens. Chunking alone does not reduce their arithmetic or establish a speed advantage over a well-implemented flat path. Indeed, MixFusion itself uses a flat representation at the variable-length (varlen) attention boundary, where sequence-boundary metadata allows unequal-length samples to share one call.

The reason for the chunk representation is how it fits the surrounding model. Qwen-Image's image blocks consume batched sequences and broadcast per-row modulation across the sequence dimension. If sample `i` owns chunk `c`, the adapted normalization is:

```text
y[c, t, :] = LayerNorm(x[c, t, :]) * (1 + scale[i, :]) + shift[i, :]
```

The framework computes modulation at sample granularity and expands the result to chunk rows. This preserves the model's `[B, S, D]` interface and its broadcast behavior. A flat implementation could instead use a segmented kernel or gather the condition per token; it need not materialize a full per-token condition tensor. The chunk design favors reuse of existing modules and kernels, with explicit adaptations at the boundaries that need sample information.

Two concrete boundaries show what this reuse means. Each Qwen-Image block's `img_mod` produces sample-conditioned modulation parameters; declaring `MixFusionExpandRows()` repeats those output rows according to chunk ownership, so the existing scale/shift broadcasts still work. At the output, `norm_out` receives a `conditioning_embedding`; `MixFusionExpandArg` expands that argument to match the chunk rows. A flat path would need the equivalent sample-to-token segment mapping at both boundaries. The declaration below makes these adaptations explicit without rewriting the modules.

This also explains the limit of the transformation. Token-local operations commute with splitting and reassembly when each token keeps the same position and conditioning. Attention does not: splitting an image into independent attention windows removes interactions between its chunks. A valid comparison must preserve full within-sample attention in every representation.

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
| Dense attention with a mask | Group by image length and pad text within each group | Independent batch rows separate samples; the mask excludes padding |
| Other dense routes, including the implementation's quantized-KV route | Group by exact combined text-and-image length | Independent batch rows separate samples; equal lengths avoid padding |

Attention outputs are mapped back to the image chunks and text streams. Dense routes may create several groups inside attention, while the other adapted image-stream operations continue sharing the chunk layout. Each resolution does not need its own complete transformer execution.

Backend compatibility does not imply identical performance. Grouping, text padding, and gather/scatter operations can change the cost substantially. Padding-free image chunking also does not mean that every operation in the execution path is padding-free.

Preserving sample boundaries establishes the intended computational semantics. Different batch shapes and kernels can still change floating-point reduction order. Numerical agreement must be measured rather than inferred as bitwise equality.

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

The scheduler and worker divide responsibilities at three boundaries.

### Host-side admission

At startup, the engine collects model capabilities, including the VAE scale factor, patch size, and default dimensions. The host can then estimate image-token shapes from request parameters before allocating latents.

Only eligible requests that pass individual chunk checks receive a relaxed resolution key. Other compatibility settings, including guidance and LoRA, continue to participate in batching. Whether true classifier-free guidance (CFG) is enabled also distinguishes batches: true CFG combines positive- and negative/unconditional-prompt predictions to guide generation. Packed and ordinary dense requests keep separate batch identities.

### Worker-side validation

The worker receives separate latent tensors and checks actual image counts, token counts, dtypes, devices, and model inputs against admission information. It then enables packed execution within the existing denoise step.

Before admission, an unsupported request can retain its ordinary dense identity. After the scheduler dispatches a packed batch, a disagreement is an execution error: silently regrouping it would separate the scheduler's decision from the actual execution. Multi-rank validation coordinates failures so that one rank does not raise while another proceeds into a collective.

### Declarative model boundaries

A model's `_mixfusion_plan` identifies the boundaries where the framework must prepare or transform layouts. Qwen-Image's declaration covers root validation, image input and RoPE preparation, image modulation, and output conditioning:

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

Joint attention receives the execution plan through attention metadata. This keeps model-specific boundaries separate from general packing and scheduling machinery. Another model must still validate its own positional encoding, conditioning, and attention behavior.

Layout metadata can be reused across steps when its cache conditions, including shapes and text lengths, remain unchanged. Model computation still runs at each denoising step. Sequential CFG executes the conditional and unconditional forwards in sequence; CFG parallelism distributes those branches across devices. Our experiments use sequential CFG, with packing applied within each forward.

### Two plans with different lifetimes

The static `_mixfusion_plan` names model boundaries. The dynamic `PackedExecutionPlan` describes the current batch: chunk-to-sample mappings, stream lengths, cumulative sequence boundaries (`cu_seqlens`), and gather/scatter indices. It contains neither model weights nor predictions. Figure 2 shows how the scheduler, driver, adapter, and backend use these two plans.

![Static model boundaries guide reusable adapters; the scheduler admits a batch, the driver validates it, and a dynamic plan connects chunk operations with complete per-sample attention.](/assets/figures/mixfusion/design.svg)

*Figure 2. Responsibility and lifetime boundaries. Model declarations are static; execution plans describe the current layout. The existing pipeline still owns denoising, CFG, and per-request scheduler updates.*

The framework-provided adapter means a model with the same layout family can declare its boundaries without writing a new packer. A custom `MixFusionAdapter` remains an extension point for layouts that the declaration cannot express. Backend-specific attention decisions stay below that interface.

Reuse is structural. The chunked adapter's key contains the ordered latent shapes, padded text shape, and real text lengths. Replacing a request with another of the same shapes and lengths may safely reuse its positional row mapping: the new tensors are supplied to the new forward. Changing text lengths or removing a sample rebuilds the plan. Conditional and unconditional CFG branches have separate cache entries because their text lengths can differ. The driver clears step-owned packed inputs on exit, including exceptional exit; retaining layout metadata must not retain completed requests' latents or embeddings.

## Fresh execution measurements

We ran a paired experiment at final PR head `f56cd71` on one GPU, reported by the CUDA runtime as **NVIDIA L20X**, with 139.8 GiB visible memory and compute capability 9.0. NVML reports capability 8.9, so we retain these observed identifiers without inferring a physical architecture or relabeling the device as H200. This experiment used PyTorch 2.14.0+cu130, vLLM 0.33.0, Diffusers 0.40.0, cuDNN 9.24, eager BF16, FlashAttention, TP=1, and sequential true CFG=4. The same loaded Qwen-Image weights served both modes; all 27 model-component files were checked against revision `75e0b4be04f60ec59a75f475837eced720f823b6`. The [reproduction scripts, checkpoint hashes and raw results](/assets/figures/mixfusion/reproduce/README.md) accompany this evaluation.

Both modes allowed four images. The dense control grouped compatible requests by their original height and width: four groups for the mixed case and one group for the homogeneous case. After two warmup forwards per mode, we collected six samples with alternating execution order. Timing includes step-batch construction, driver validation and both CFG forwards, with device synchronization around the measurement. It excludes prompt encoding, scheduler updates, VAE decoding, HTTP and queueing. This is an execution experiment, not a serving-throughput result.

| Four-image workload | Median denoise step, dense → MixFusion | Change in elapsed time | Peak allocated GPU memory, dense → MixFusion |
| --- | --- | --- | --- |
| 512², 1024×768, 768×1024, 1024² | 793.1 → 684.4 ms | −13.7% | 52.83 → 53.38 GiB |
| Four 768² images | 543.3 → 547.3 ms | +0.7% | 53.22 → 53.22 GiB |

Peak allocated memory includes resident model weights and live tensors; it is not total device memory. The six timings are repeated measurements of the same inputs, not a representative traffic distribution. The homogeneous control shows why enabling mixed-resolution batching is not a universal latency improvement.

At this revision, an admitted homogeneous batch still takes the packed route: four 768² images become four rows of 2304 image tokens and use varlen attention. There is no automatic homogeneous dense fast path. This preserves a common packed execution path, but provides no resolution-group consolidation in this case and still incurs layout conversion. It also changes attention and QK/RoPE execution paths, making the numerical comparison below relevant to homogeneous traffic. A dense fast path is a candidate optimization, not a behavior provided by this revision.

![Measured denoise-step times for mixed and homogeneous requests, and raw measurements from the chunk-length ablation.](/assets/figures/mixfusion/fresh-execution.svg)

*Figure 3. Fresh measurements at `f56cd71`. Left: real encoded prompts and four-image batches, including sequential CFG. Right: a separate pretrained-DiT experiment with fixed synthetic inputs and one forward, without CFG or VAE. Dots are individual measurements; both axes start at zero.*

### Where can the speedup come from?

In eager execution, each separate resolution group repeats Python/module dispatch and GPU kernel launches through the transformer. Consolidating four groups into one reduces those invocations while leaving the real image-token count unchanged. A separate instrumented forward supports this mechanism:

| Mixed-workload range | Calls, dense → MixFusion | Inclusive CPU time | Accumulated device time |
| --- | --- | --- | --- |
| Image QKV projection | 480 → 120 | 39.4 → 8.4 ms | 102.6 → 102.2 ms |
| Image MLP | 480 → 120 | 78.0 → 45.0 ms | 275.0 → 278.3 ms |

The call counts are 60 transformer blocks × two CFG branches × four dense groups or one packed group. CPU range time falls while device work stays similar. This is evidence consistent with amortized host dispatch and launch overhead; inclusive CPU ranges also contain waits and are not pure launch-cost measurements. They do not establish how much of the 108.6 ms uninstrumented step-time reduction comes from each cause.

To measure attention on both sides, a [supplemental run](/assets/figures/mixfusion/reproduce/review-controls.json) instrumented the same outer `Attention.forward` boundary. For the mixed workload, its device time was **85.6 → 144.2 ms**, with 480 → 120 calls; CPU time was 113.4 → 130.4 ms. The packed boundary includes gathering and restoration, so this comparison exposes a real cost. At the broader joint-attention module boundary, which also includes projections and QK/RoPE work, device time was 266.0 → 301.3 ms while CPU time fell from 458.2 → 276.3 ms. The homogeneous attention boundary likewise increased from 73.9 to 99.3 ms of device time.

These ranges overlap and must not be added. Together they support a narrower explanation: eager batching consolidates module/launch work, while packed attention adds device work in this setup. The net wall-time result depends on both. The supplemental uninstrumented medians were 796.2 → 692.3 ms for mixed grids and 546.0 → 553.7 ms for homogeneous grids, consistent in direction with the original measurements.

All reported performance measurements are eager. CUDA graphs or `torch.compile` could reduce dispatch costs in the dense control and change the relative benefit, but we did not measure those configurations. The eager gain should not be extrapolated to them.

### Does plan reuse still cost 93 ms?

The supplemental profile recorded 92.9 ms of inclusive CPU time across two mixed-workload `pack_inputs` calls, but **zero calls to the actual plan builder**. After warmup, the fixed-layout probe hit the cache on all 12 calls per workload; the two homogeneous MixFusion trajectories also hit on all 80 CFG forwards across 20 steps. This is steady-layout reuse, not a serving cache-hit-rate measurement.

The source still executes `mask.sum(dim=1).tolist()` before comparing the cache key. Reading those GPU-derived lengths on the CPU can wait for previously queued work, including the preceding CFG branch. We tested that explanation by synchronizing immediately before `pack_inputs` in three paired probes. Mixed-workload cache-hit calls then took **0.09–0.21 ms** each on the host; the second branch's preceding synchronization absorbed **92.5–111.0 ms** instead. Without that synchronization, the second cache-hit call took 92.4–98.7 ms. Homogeneous probes showed the same pattern: 0.10–0.18 ms after synchronization, with 74.7–79.1 ms waiting before the second call.

This diagnostic moves the wait; it does not remove GPU work or demonstrate a speedup. It explains why the inclusive range is not a plan-construction cost. Requests entering or leaving the batch can still change the cache key and trigger a rebuild. We have not measured rebuild frequency or its serving impact under such batch turnover.

### Is the largest exact chunk always faster?

We held pretrained DiT weights, synthetic latents, text tensors, and full sample attention fixed, then forced three exact divisors for image lengths 4096, 3072, and 3072. This is an internal adapter ablation, not a public chunk-size configuration. We excluded the first call after changing the layout and rotated the measurement order.

| Chunk length | Chunk rows | Median single forward, six samples | Maximum output difference from GCD layout |
| --- | --- | --- | --- |
| 256 | 40 | 327.46 ms | 0 |
| 512 | 20 | 326.28 ms | 0 |
| 1024, the GCD | 10 | 327.43 ms | 0 |

All three layouts produced identical output tensors for these fixed inputs. Their timing ranges overlap, and the medians differ by less than 0.4%. This experiment supports the semantic role of chunking and does **not** demonstrate that the largest divisor is the fastest kernel shape. GCD remains a simple way to minimize rows without padding; it is not an autotuning result. An optimized flat implementation would need its own implementation and benchmark before claiming a performance comparison.

## Reported serving measurements

Larger compatible batches may improve utilization in token-wise operations and amortize dispatch overhead. The opportunity is greatest when resolution matching would otherwise produce small batches.

The design also adds work: sample-specific preparation, condition expansion, packing, unpacking, and potentially multiple dense-attention groups. It preserves full attention rather than reducing the required attention interactions. If attention already dominates, or ordinary batches already saturate the device, layout overhead may outweigh the batching benefit.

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

*Figure 4. Reported results from PR #6711 at test snapshot `4739d95`, with batch cap eight in both modes and the same evaluation shim. These are the table's reported measurements, not new runs for this article.*

The displayed values imply throughput gains of approximately 8.9% at TP=2 and 19.3–20.0% at TP=4, alongside lower median latency. **P99 increased in all four comparisons.** Higher throughput therefore did not translate into uniformly lower request latency. Possible contributors are longer shared steps when large images join small ones, long trajectories occupying batch slots, and FIFO blocking when a candidate fails compatibility or chunk constraints. The workload includes six 1536² requests with 35 steps. These are hypotheses, not attribution established by this aggregate table: per-resolution latency and admission traces are needed to test them. The step-phase check alone is not evidence for a cause, especially with mixed phases enabled. The two rounds replay the same workload and are not independent traffic samples.

## Correctness evidence and open quality acceptance

### Fresh layout and regression checks

For this article, we reran the final PR snapshot `f56cd71` with Python 3.12.13, PyTorch 2.14.0+cu130, vLLM 0.33.0, and Diffusers 0.40.0. The focused upstream CPU suite completed with **286 passed**, covering MixFusion primitives, hooks, request admission, scheduler integration, Qwen-Image adaptation, and attention routing. The [commands and experiment scripts](/assets/figures/mixfusion/reproduce/README.md) document the scope.

We also tested the production packing and admission functions against independent references. These checks use CPU float64 tensors and an SDPA reference backend, without pretrained weights:

| Question | Experiment | Observed result |
| --- | --- | --- |
| Does condition expansion preserve each sample's token-local computation? | Compare chunked conditioned LayerNorm with separate per-sample evaluation | Maximum absolute error 0 |
| Does packing preserve full sample attention? | 20 random seeds with unequal image/text lengths; compare segmented and masked routes with independent per-sample attention | Maximum absolute error 6.67×10⁻¹⁶ |
| Can another image influence sample A? | Perturb only B/C's image values and compare A's output | Maximum change 0 |
| Would naive concatenation or independent chunk attention be equivalent? | Deliberately remove sample isolation, or restrict attention to each chunk | Both negative controls disagree on all 20 seeds |
| Is GCD admission equivalent to finding a valid exact divisor? | Exhaustive divisor-search oracle over 12,288 small-domain cases | All agree |
| Does layout reuse depend on tensor values? | Replace values at fixed shapes; then change text lengths or remove a sample | Value changes reuse the plan; structural changes rebuild it |

The [raw layout results](/assets/figures/mixfusion/reproduce/layout-results.json) include the inputs and analytical counts. These experiments validate layout invariants, not FlashAttention accuracy or end-to-end image quality.

### Fresh paired image-quality checks

For the same two workloads, we encoded prompts and generated initial noise once, cloned the complete request states, and ran 20 denoising steps in each mode. Each clone had an independent scheduler. The raw results record initial-latent hashes, first-step prediction errors, every step's latent errors, and final image metrics. The first-step comparison uses identical inputs; later errors include trajectory divergence.

PSNR below is computed on decoded float32 RGB mapped to [0,1] and clamped, before PNG quantization. We retain the PR's historical 25 dB threshold as a comparison gate, rather than inventing a new threshold after observing the results.

| Workload | Final image PSNR, samples 0–3 | At least 25 dB | First-step prediction relative RMSE | Final latent relative RMSE |
| --- | --- | --- | --- | --- |
| Four mixed grids | 39.57, 32.01, 37.18, 29.43 dB | 4/4 | 1.08–1.74% | 3.66–10.09% |
| Four 768² images | 23.54, 34.13, 23.92, 30.19 dB | 2/4 | 1.25–2.74% | 5.63–22.29% |

**The default path did not pass the image gate for all cases.** Passing layout tests does not eliminate numerical differences between batched execution paths, and passing the mixed workload does not resolve the two homogeneous failures. Eight images are also too few to establish a general quality claim.

![Dense and MixFusion images for a passing mixed-resolution example and a below-threshold homogeneous example, with amplified difference panels.](/assets/figures/mixfusion/quality-pairs.png)

*Figure 5. Sample 0 from each workload. Each row has the same prompt and initial noise in both modes. Difference panels show absolute RGB differences multiplied by four for visibility; they are not the images used to compute PSNR.*

### How much difference does dense batching itself introduce?

The [supplemental control experiment](/assets/figures/mixfusion/reproduce/review-controls.json) starts five independent state/scheduler clones from the same encoded inputs: dense batch-4, a second dense batch-4 trajectory, four dense singletons, MixFusion, and a second MixFusion trajectory. It reverses execution order on alternate steps. These are repeat trajectories within one loaded process, not independent process restarts. The comparison gate remains 25 dB.

| Homogeneous diagnostic | Final image PSNR, samples 0–3 | At least 25 dB |
| --- | --- | --- |
| Dense singletons versus dense batch-4 | 32.47, 36.61, 31.27, 29.00 dB | 4/4 |
| Same configuration repeated, for dense and for MixFusion | Identical predictions, latents and decoded RGB; infinite PSNR | 4/4 for each path |
| Default dense batch versus default MixFusion | 23.54, 34.13, 23.92, 30.19 dB | 2/4 |
| Compare default MixFusion with four individual dense forwards | 24.29, 33.93, 24.40, 32.65 dB | 2/4 |
| Earlier diagnostic: disable joint QK/RoPE fusion in both modes | 28.08, 35.75, 23.15, 33.72 dB | 3/4 |

The repeat trajectories had zero prediction and latent error at every step. Changing dense batch size did introduce differences: first-step prediction relative RMSE was 1.10–3.05%, compared with 1.25–2.74% for MixFusion versus dense batch-4. Per sample, MixFusion's first-step error was 0.90–1.22 times the dense batch-size control. This ratio is descriptive, not an acceptance threshold. Similar first-step error magnitudes do not guarantee similar final images: after 20 steps, the dense batch-size control had 4.60–9.34% final latent error, versus 5.63–22.29% for MixFusion.

**The dense batch-size baseline passes all four image gates; MixFusion still passes only two.** These results do not support dismissing the failures as unavoidable run-to-run noise or declaring the 25 dB gate incapable of distinguishing the paths on these inputs. The matched QK/RoPE diagnostic changes the pattern but leaves one failure. A broader suite and layer-level localization are still needed to identify the source and its perceptual significance. Visual resemblance in Figure 5 does not settle that diagnosis; we have not selected a replacement SSIM/LPIPS threshold after observing these images.

### Earlier image-quality evidence

The PR's earlier report of 238 passing MixFusion/scheduler tests used a different snapshot and scope from our fresh 286-test run. At the final head, the [Qwen-Image tests](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/tests/diffusion/models/qwen_image/test_mixfusion.py) cover per-sample RoPE, packed driver execution, and layout reuse; [attention tests](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/tests/diffusion/attention/test_varlen_flat_attn.py) cover flat varlen routing, dense sample isolation, and effective quantization-policy routing. These checks are distinct from end-to-end image-quality acceptance.

Earlier image comparisons reported in the PR used eager BF16, four seeded requests at 1024×768, 768×1024, 512×512, and 1024×1024, with 20 denoising steps. On test snapshot [`7595b0d`](https://github.com/vllm-project/vllm-omni/tree/7595b0db7f0b13d69b62f495ffa9feff7c4696d3), comparisons against backend-matched serial execution passed a 25 dB PSNR threshold for all four requests: minimum PSNR was 25.023 dB for both SDPA bucket routes and 35.184 dB for the FlashAttention chunk-admission case.

However, a [later review of snapshot `4739d95`](https://github.com/vllm-project/vllm-omni/pull/6711#issuecomment-6816991604) records a FlashAttention parity result of **24.4645 dB**, below the same 25 dB gate. Its homogeneous main baseline was also below that gate at **24.1403 dB**. These historical results motivate a controlled dense-versus-dense baseline at the final head; their different snapshots and comparison details prevent treating them as that baseline. Earlier passing cases do not supersede later failures.

The fresh checks above control each sample's initial noise, conditioning, and scheduler state through an internal entry point; public user-supplied latents are excluded from the packed request path. They add evidence at the final PR head but do not supersede older experiments with different inputs and snapshots. A broader prompt/seed suite, backend-matched numerical localization, and end-to-end measurements of queueing and per-resolution tails remain open, with tolerances and their rationale to be stated explicitly.

## Scope and next steps

The [request admission](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/request.py) and [runtime capability checks](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/setup.py) at the referenced PR head establish these boundaries:

| Area | Scope |
| --- | --- |
| Model and input | Qwen-Image text-to-image, including negative prompts and multiple images; reference-image, editing, and user-supplied-latent requests retain dense execution |
| Execution mode | Step execution; a request-level switch does not enable mixed-resolution batching in request execution mode |
| Parallelism | Sequence parallelism or CFG parallelism greater than one makes packing unavailable; sequential true CFG is distinct from CFG parallelism |
| Runtime configuration | `zero_cond_t` (the model's separate zero-timestep conditioning path), pipeline `attention_kwargs`, or incompatible hooks on the packed path make packing unavailable |
| Configuration conflicts | Service-level MixFusion conflicts with `diffusion_kv_mode=paged_scheduler` and is rejected for unsupported pipelines |
| Batch compatibility | Other compatibility fields and step-phase scheduling rules remain in force |

The immediate evaluation gaps are a broader prompt/seed quality suite with an acceptance policy justified in advance, layer-level numerical localization, compiled/graph execution, and per-resolution serving tails. A homogeneous dense fast path and cheaper cache validation are candidate optimizations. More models, input types, and parallelism combinations require separate validation. Admission traces should distinguish requests that remain dense, candidates delayed by chunk or step-phase constraints, and attention routes that create additional groups.

## Related work

[MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420), by Desen Sun, Zepeng Zhao, and Yuke Wang at PPoPP 2026, studies patch-level serving with cache management, SLO-aware scheduling, and online latency prediction. The vLLM-Omni implementation discussed here focuses on mixed-resolution step batching and chunk layouts. Its FIFO admission and chunk constraints do not reproduce the complete paper system, and the paper's benchmark results are not results for this implementation.

The core implementation is documented in [PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711). At its final head, the main entry points are the [whole-batch chunk check](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/scheduling.py), [packed-attention routes](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/packed_attention.py), and [Qwen-Image model declaration](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py).
