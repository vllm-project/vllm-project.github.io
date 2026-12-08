---
layout: post
title: "MixFusion in vLLM-Omni: Early Results for Mixed-Resolution Batching"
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

![Three image grids form three ordinary execution groups; MixFusion combines their chunks.](/assets/figures/mixfusion/batching-problem.svg)

*Figure 1. Follow the same three images from separate resolution groups to one shared execution group.*

## TL;DR

MixFusion lets compatible diffusion requests of different resolutions share a denoising step: one update of their images during generation. The runtime is shared across models, with Qwen-Image as the current integration. **MixFusion is disabled by default.** Our single-H200 evaluation found:

- **Mixed-resolution execution got faster.** A four-image denoising step fell from **793.1 to 684.4 ms (−13.7%)**. In the separate HTTP experiment, throughput improved by **5.9–6.6%** across two rounds of 32 requests per mode, with batch cap and concurrency four.
- **Requests joined running work sooner.** In a separate instrumented replay of 12 requests per mode, mean batch size rose from **1.22 to 3.23** and median scheduler admission wait fell from **14.33 to 0.63 s** (cap and concurrency four).
- **The benefit depended on image size.** The 1536² request median rose from about **40.6 to 49.5 s**, while smaller images finished sooner. The same-resolution execution control changed from **543.3 to 547.3 ms**.
- **Batching layout changed some final images.** Ordinary batching also showed sensitivity, with additional differences on the MixFusion path. The [quality discussion](#quality) separates numerical agreement from visual acceptability.

Mixed-resolution traffic split into small groups is the useful starting point. Evaluate the service's actual size mix and latency requirements before enabling it.

## Why different resolutions split a batch

An image-generation service may receive a square cover, a landscape illustration and a portrait poster at the same time. They use the same model weights, but their image grids differ. Ordinary step batching includes `height`, `width` and `resolution` in its compatibility key, so the transformer executes separate resolution groups.

A diffusion transformer (**DiT**) repeats this work over many denoising steps. Each step mixes two kinds of computation: projections and normalization transform tokens independently, while attention lets tokens exchange information. MixFusion combines the token-wise work across resolutions, then restores complete samples at attention boundaries.

<a id="worked-example"></a>

An **image token** is a feature vector for a patch of the latent image grid. With a VAE scale factor of 8 and latent patch size of 2, each 16 pixels along an axis correspond to one image token:

| Sample | Output H×W | Image-token grid | Image tokens |
| --- | --- | --- | --- |
| A | 1024×1024 | 64×64 | 4096 |
| B | 1024×768 | 64×48 | 3072 |
| C | 768×1024 | 48×64 | 3072 |

B and C have equal token counts but different spatial grids. Their rotary position embeddings (**RoPE**) encode those positions, which must follow the original image through batching.

The implementation evaluated here is [vLLM-Omni PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711), at [`f56cd71`](https://github.com/vllm-project/vllm-omni/tree/f56cd7103dfbded4c39e1ffb5404b484fed376fa), merged as [`24e8572`](https://github.com/vllm-project/vllm-omni/commit/24e85728aa75083ad31009cf25544ea6462c0aec). It implements the chunk-layout and step-batching portion of MixFusion. The [PPoPP 2026 paper](https://doi.org/10.1145/3774934.3786420) also studies SLO-aware scheduling, cache management and latency prediction.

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

![Chunks share token-wise computation and rejoin their own text for attention.](/assets/figures/mixfusion/overview.svg)

*Figure 2. Follow A's four blue chunks through shared computation, full-sample attention and output restoration.*

The chunk-to-sample map carries both positions and conditions. If A's condition is `sA`, all four of its rows receive it:

```text
chunks        conditions
A0 A1 A2 A3 : sA sA sA sA
B0 B1 B2    : sB sB sB
C0 C1 C2    : sC sC sC
```

**Chunks share an execution layout; attention connects the complete image.** For A, joint attention sees `[A's valid text tokens | A0 | A1 | A2 | A3]`. A0 can attend to A3 and A's text. B and C remain separate samples. A variable-length (**varlen**) attention backend uses sequence boundaries to process these complete sequences together. Fixed-length backends use compatible subgroups, as detailed in the [attention routes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#attention-routes).

Why use chunks instead of directly stacking the images? Different sequence lengths do not fit a rectangular `[batch, sequence, channels]` tensor. Padding would make them fit, but our three-image example would process **12,288 rather than 10,240 image-token positions: 20.0% extra**. This is an operation count. The measured baseline below already avoids padding by executing separate resolution groups.

A flat stream is also valid. Both `[sum(n_i), D]` and `[sum(n_i)/g, g, D]` apply the same projections to the same real tokens. Equal FLOPs can still run at different speeds because kernel choice, layout and submission overhead differ. The practical reason for chunks is **reuse of the model's row-based operations**. Qwen-Image keeps image and text streams separate until joint attention, and its image layers accept `[rows, tokens, features]` with per-row conditioning. Modulation—adjusting features using a sample's scale and shift—continues to work when those conditions are repeated over its chunk rows. A flat implementation would need equivalent segment-aware adaptations. MixFusion itself uses a flat buffer at the varlen attention boundary.

<a id="results"></a>

## Does it work?

### A faster step, then a service-level check

We measured Qwen-Image on one **H200, confirmed by the host operator**, using eager BF16, FlashAttention, TP=1 and sequential true classifier-free guidance (**CFG**). Sequential CFG runs the positive and negative prompt branches in turn. Both modes used the same weights and a four-image cap. In the tables, **dense** means ordinary, unpacked batching by compatible image grid.

The mixed workload dropped from four transformer execution groups to one, reducing denoising-step time by **13.7%**. The same-resolution control already had one group and gained no speed:

| Four-image workload | Median denoise step, dense → MixFusion | Change in elapsed time | Peak allocated GPU memory, dense → MixFusion |
| --- | --- | --- | --- |
| 512², 1024×768, 768×1024, 1024² | 793.1 → 684.4 ms | −13.7% | 52.83 → 53.38 GiB |
| Four 768² images | 543.3 → 547.3 ms | +0.7% | 53.22 → 53.22 GiB |

These are medians of six synchronized samples per mode, including both CFG forwards. Prompt encoding, scheduler updates, VAE decoding, HTTP and queueing are outside this measurement. Peak allocated memory includes weights and live tensors. The [environment and timing protocol](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#h200-method) retain the runtime's conflicting device identifiers alongside the operator's H200 confirmation.

![Mixed-resolution step improvement, homogeneous control and separate chunk-length ablation.](/assets/figures/mixfusion/fresh-execution.svg)

*Figure 3. Left: mixed-resolution gain versus the same-resolution control; right: a separate synthetic-input chunk-length experiment, with [its own timing protocol](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#chunk-ablation).*

We then used the actual HTTP service with batch cap and client concurrency **four** in both modes. Each round replayed 32 requests per mode across 512², 768², 1024² and 1536², reversing mode order in round two. The [unprofiled replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-unprofiled-results.json) completed **128/128 measured requests**. E2E runs from HTTP dispatch through response parsing. P50 is the median and P99 describes the slow end of each 32-response sample.

| Unprofiled HTTP replay | Throughput, requests/s | E2E P50, seconds | E2E P99, seconds |
| --- | --- | --- | --- |
| Round 1 | 0.1519 → 0.1620 | 22.90 → 21.30 | 51.78 → 49.77 |
| Round 2 | 0.1532 → 0.1622 | 22.74 → 21.26 | 51.65 → 49.73 |

**The throughput gain was 5.9–6.6%, with a visible latency tradeoff.** The 512² medians fell from **29.9–30.3 to 20.5–20.6 s**, while 1536² rose from **40.5–40.7 to 49.5–49.6 s**. Each leg contains only three 1536² requests. This finite, closed-loop replay is useful for comparing the two modes on this workload; production SLOs need a larger replay of the target traffic.

![HTTP latency by resolution and batch-size frequencies from a separate scheduler trace.](/assets/figures/mixfusion/fresh-serving.svg)

*Figure 4. Left: both HTTP rounds by resolution; right: grouping in a separate twelve-request scheduler trace.*

That scheduler trace explains how mixed batches formed. Both modes completed the same **300 requested denoising steps**, using **245 versus 93 batch executions**: `300 / 245 ≈ 1.22` versus `300 / 93 ≈ 3.23` requests per execution. MixFusion produced **77 mixed-resolution executions**, and **11/12** new requests joined work already in flight, versus **0/12** for ordinary batching. Median admission wait fell from **14.33 to 0.63 s**. These grouping observations explain earlier admission; the HTTP experiment above measures the resulting service performance. The [full trace table and definition of admission wait](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#scheduler-trace) are available separately.

The [earlier A100 results from PR #6711](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#earlier-a100) show a similar throughput-versus-latency tension. With batch cap eight, throughput improved by approximately **8.9% at TP=2** and **19.3–20.0% at TP=4**, and median latency fell, while **P99 rose in all four comparisons**. Those runs use different hardware, parallelism, workloads and an older runtime with a compatibility shim, so their percentages are not a hardware comparison with H200. The shared lesson is to inspect latency distribution alongside throughput. Only the H200 replay here provides the per-resolution breakdown needed to identify the large-image regression.

### Where the time goes

The faster step raises a question: are the matrix operations faster, or is the GPU waiting less between them?

The original profile offers a useful clue. Image QKV accumulated device time barely changed, **102.6 → 102.2 ms**, and MLP increased slightly, **275.0 → 278.3 ms**. Yet each instrumented module's calls fell from **480 to 120**. Bigger groups alone did not explain the gain in that profile. Inclusive CPU ranges contain nested calls and waits, so we followed up with independent operator tests and a full-step timeline.

In the December 8 operator test, fixed block-0 weights and BF16 inputs performed the same arithmetic as four separate groups or one combined group. At **11,264 image tokens**, combined QKV and MLP intervals were **3.2% and 3.6% shorter**. At **704 tokens**, the reductions were **22.1% and 40.5%**. Combining small operations can help substantially; the gain was modest at the original workload size. These warmed operator tests use isolated CUDA Graph replay to reduce host submission gaps. They omit the surrounding model and do not imply full-pipeline graph support.

The full-step Nsight Systems trace makes the submission side visible:

| Nsight diagnostic, three steps per mode | Ordinary | MixFusion |
| --- | --- | --- |
| Actual CUDA kernels per step | 17,116 | 6,976–6,982 |
| CUDA activity union, median | 659.4 ms | 674.3 ms |
| Time without traced CUDA activity, median | 213.0 ms | 17.8 ms |
| Traced wall time, median | 873.2 ms | 692.1 ms |

Matching each GPU event to its submission API finds a median **155.6 → 4.5 ms** of internal gaps before the host enters the API for the next GPU operation. **The traced MixFusion step spent much less time waiting for submission, even though its CUDA activity increased slightly.** Alongside the operator tests, this gives two concrete mechanisms: size-dependent operator gains and reduced submission gaps.

Tracing perturbs these timings: ordinary batching rises from **790.8 ms without Nsight to 873.2 ms with it**. The unprofiled follow-up used twelve alternating pairs and measured **790.8 → 688.0 ms (−13.0%)**. We use that run to confirm the speedup, and the trace to study its mechanism. The trace cannot assign a precise share of the earlier approximately **109 ms** gain to dispatch, other host work or kernel efficiency. All three captures, including the first ordinary capture at **999.9 ms**, remain in the [measurements and event analysis](https://github.com/Bounty-hunter/vllm-project.github.io/tree/41f66e4388bdf8a0adc573d08b3bdc63d88ea14a/experiments/2026-12-08-mechanism).

![All three Nsight captures and operator timing reductions across token counts.](/assets/figures/mixfusion/mechanism.svg)

*Figure 5. Top: aggregated CUDA activity and gaps for every capture; bottom: isolated-operator gains across token counts.*

<a id="runtime"></a>

## How the shared runtime is built

### Admit the whole batch

Adding one request can change the layout of every image already running. For requests with `b_i` images of `n_i` tokens each, the scheduler checks the running batch and candidate together:

```text
chunk_size  = gcd(n_1, n_2, ..., n_k)
chunk_count = sum(b_i * n_i / chunk_size)

chunk_size  >= largest min_chunk_tokens in the batch
chunk_count <= smallest max_chunks in the batch
```

The three-image example needs ten chunks of length 1024, within the defaults of **at least 256 tokens per chunk and at most 128 chunks**. A 1328×1328 image, however, has an 83×83 grid and **6889 tokens**. It fits by itself as one chunk. Add it to A/B/C and the GCD becomes **1**, requiring **17129 chunks**. Individual eligibility therefore does not guarantee compatibility with the running batch.

The GCD minimizes padding-free row count. The thresholds limit fragmentation, while memory and full-attention cost still depend on the actual sequence lengths. A flat implementation could admit combinations rejected by this common-divisor rule. Our [three-layout ablation](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#chunk-ablation) found identical outputs and overlapping timings at chunk lengths 256, 512 and 1024, so choosing GCD is a layout policy rather than measured hardware tuning.

FIFO ordering is also preserved: the first waiting request that cannot join stops that scheduling pass, potentially delaying compatible requests behind it. Qwen-Image's default `allow_mixed_step_phases=True` lets new requests join older work. For pipelines that disable it, joining step 0 to later steps imposes an additional constraint.

### Share the machinery, declare the model boundaries

The scheduler estimates token shapes from model capabilities before allocating image latents. Eligible requests receive a relaxed resolution key, while guidance, LoRA and other compatibility fields remain in force. The worker validates the actual inputs before execution. A mismatch after packed dispatch is an execution error, coordinated across ranks so they do not diverge around collectives.

The reusable pieces have distinct jobs. [`MixFusionDriver`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/driver.py) validates the batch and scopes packing around the existing step. [`ChunkedJointAdapter`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/chunked.py) builds or reuses its layout and restores outputs. Shared hooks apply the model's declared transformations, and the shared attention layer chooses a backend route.

<a id="model-declaration"></a>

Qwen-Image supplies `_mixfusion_plan`: **a declaration of model boundaries**. It says how to prepare images and positions, where per-sample conditions expand to chunk rows, and which inputs the adaptation supports:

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

For example, `MixFusionExpandRows()` repeats the output of `img_mod` according to chunk ownership. `MixFusionExpandArg` expands the output layer's conditioning input. These adaptations let the existing row-based modules keep their scale/shift behavior. The pipeline also passes separate request latents and connects joint attention to the shared path.

The other plan, **`PackedExecutionPlan`, describes the current batch**: chunk ownership, sequence boundaries and gather/restore indices. When B leaves, A/B/C's ten-row layout becomes A/C's seven-row layout, while `_mixfusion_plan` stays the same. Layout metadata can be cached across steps; model predictions are recomputed. Our trace reused **142/186 CFG plan lookups (76.3%)**, with 44 rebuilds. The [turnover tests](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#plan-reuse) explain the cache key and lifetime.

![Model declarations and the shared scheduler, driver, adapter and attention path.](/assets/figures/mixfusion/design.svg)

*Figure 6. The model declares its boundaries; scheduler → driver → adapter turns the current requests into a reusable execution layout.*

Another model in this layout family can reuse the packer by exposing its preparation, conditioning and attention boundaries. [`MixFusionAdapter`](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/adapter.py) is the extension point for layouts that need a different adapter. Each integration must validate positions, conditioning, attention isolation and output restoration. **Qwen-Image is currently the adapted model; the common runtime is already separate from it.**

<a id="costs"></a>

## Where it costs you

### Earlier admission can mean longer shared steps

An image can join the GPU sooner and still spend longer in denoising. In the separate [stage-profiled HTTP replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#stage-notes), median per-request denoising time rose from **6.16–6.18 to 19.80–19.87 s**. Each request is charged the full duration of every shared step it joins, so adding these times would count shared work repeatedly. This metric describes time experienced by a request, rather than total device work.

That tradeoff matters when small and large images share steps. The unprofiled HTTP result gives the practical decision point: 512² improved, while 1536² became slower. The stage-profiled replay and twelve-request trace are separate experiments, so their medians cannot be combined into a causal breakdown of the HTTP regression. If large-image latency is a hard requirement, check it explicitly before adopting the throughput gain.

Uniform-resolution traffic has little to gain from this path today. Four 768² images already form one ordinary group, yet MixFusion still pays for packed layout conversion and different attention paths: **543.3 → 547.3 ms** in our control. A homogeneous dense fast path is a concrete next step.

<a id="quality"></a>

### Numerical agreement and image quality need different checks

The packing semantics passed **286 upstream CPU tests**, an independent admission oracle over **12,288 cases**, and **20 attention-reference seeds**. The maximum attention error against the float64 reference was **6.66×10⁻¹⁶**. Perturbing B/C left A unchanged. These [layout checks](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#layout-checks) establish sample isolation and correct reconstruction; BF16 image generation adds sensitivity to kernel and memory layout.

Across forty paired images, some final outputs changed despite identical prompts and starting noise. Repeating the same configuration in one loaded process was exact, while switching ordinary batch-4 to singletons also changed outputs. The expanded checks used [eight prompts, two seed sets and two layouts](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/extended-protocol.md), adding 32 images per mode to the initial eight:

| Additional comparison | Samples ≥25 dB (reference) | PSNR, minimum / median | SSIM, minimum / median |
| --- | --- | --- | --- |
| Mixed grids: MixFusion versus dense | 14/16 | 22.15 / 30.11 dB | 0.820 / 0.958 |
| Four 768²: MixFusion versus dense batch-4 | 13/16 | 17.28 / 31.09 dB | 0.747 / 0.973 |
| Four 768²: dense singletons versus batch-4 | 15/16 | 16.63 / 30.50 dB | 0.684 / 0.969 |

**PSNR measures pixelwise agreement.** We retain **25 dB as a historical numerical reference**, rather than a visual-quality acceptance threshold. SSIM measures local similarity. Both are computed on decoded float RGB, with the complete protocol and original flags retained in the [paired observations](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/quality-results.json).

The ordinary-batching control reaches **16.63 dB** on one storefront case that also differs under MixFusion. Two other MixFusion cases fall below the reference while their ordinary controls remain above it. Ordinary batch sensitivity therefore explains part of the concern, while the additional MixFusion differences remain worth investigating.

![Same-prompt ordinary and MixFusion images, with amplified differences.](/assets/figures/mixfusion/quality-pairs.webp)

*Figure 7. Compare sample 0 from each layout, with the same prompt and initial noise and differences amplified four times.*

The [attention and projection diagnostics](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md#numerical-notes) locate two sources. First differences appear inside joint attention despite identical inputs. Further downstream, identical attention values can produce different projection outputs when their strides differ; making those inputs contiguous removes that local discrepancy. This narrows the next implementation work to specific boundaries, with full-generation checks still needed for any proposed fix.

> [!NOTE]
>
> **Open issues.** Blinded human evaluation of prompt adherence, artifacts and pairwise preference has not been run, and no perceptual metric has been validated against it. Numerical stability across attention/projection layouts, reliable compilation and a homogeneous dense fast path also remain open. This is an early evaluation of an opt-in feature.

<a id="trying-mixfusion"></a>

## Try it on your traffic

[vLLM-Omni v0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) includes the merge. Follow its installation instructions, then enable MixFusion explicitly:

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --enable-mixfusion \
  --max-num-seqs 8 \
  --mixfusion-min-chunk-tokens 256 \
  --mixfusion-max-chunks 128
```

`--enable-mixfusion` also enables step execution. The chunk thresholds shown are the defaults. This example permits eight sequences; use four to match our H200 comparisons. Start with the three-image worked example, then replay the service's actual traffic at equal cap and concurrency. Compare latency by resolution, throughput, memory and paired outputs.

At the measured snapshot `f56cd71`, the [request checks](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/request.py) and [runtime checks](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/setup.py) define the supported combinations:

| Area | Scope |
| --- | --- |
| Current model adaptation and input | Qwen-Image text-to-image, including negative prompts and multiple images; reference-image, editing, and user-supplied-latent requests retain dense execution |
| Execution mode | Step execution; a request-level switch does not enable mixed-resolution batching in request execution mode |
| Parallelism | Sequence parallelism or CFG parallelism greater than one makes packing unavailable; sequential true CFG is distinct from CFG parallelism |
| Runtime configuration | `zero_cond_t` (the model's separate zero-timestep conditioning path), pipeline `attention_kwargs`, or incompatible hooks on the packed path make packing unavailable |
| Configuration conflicts | Service-level MixFusion conflicts with `diffusion_kv_mode=paged_scheduler` and is rejected for unsupported pipelines |
| Batch compatibility | Other compatibility fields and step-phase scheduling rules remain in force |

Our measurements used the earlier implementation with vLLM **0.33.0 as a dependency**. Source and dependency versions are distinct; the [reproduction notes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) record that environment.

## Appendix: methods and complete evidence

The [detailed notes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/5c2d6cb6e3a6e5bac0fc8eb9b664bd678fadfca6/publication/notes/mixfusion-technical-notes.md) keep the full tables, analytical padding comparison, backend routes, A100 setup, compilation results and numerical diagnostics. A [downloadable Markdown copy](/assets/figures/mixfusion/technical-notes.md) travels with the post. The [measurement data package](/assets/figures/mixfusion/measurement-data.zip) contains raw results, timeline events, protocols and SHA-256 checksums. It is also stored with the post, while the notes retain pinned links to the reproduction scripts.

| Measurement | Setup and timing boundary | What to use it for |
| --- | --- | --- |
| H200 denoising step | Four images, eager BF16, TP=1, sequential CFG; synchronized construction and forwards, excluding encoding/VAE/HTTP | Execution cost and the same-resolution control |
| H200 HTTP replay | Two rounds × 32 requests per mode, cap/concurrency four; dispatch through response parsing | Throughput and per-resolution latency on this finite workload |
| Scheduler and stage traces | Separate twelve-request admission trace and 128-request stage-profiled replay | Batch membership, admission wait and shared-time accounting |
| Operator, Nsight and quality checks | Fixed-input operator sweep; three traced step pairs; forty paired images plus ordinary-batching controls | Performance mechanisms and numerical sensitivity, with protocols in the notes |

## Related work

[MixFusion: A Patch-Level Parallel Serving System for Mixed-Resolution Diffusion Models](https://doi.org/10.1145/3774934.3786420), by Desen Sun, Zepeng Zhao and Yuke Wang (PPoPP 2026), studies patch-level serving with cache management, SLO-aware scheduling and online latency prediction. The vLLM-Omni implementation evaluated here covers the chunk-layout and step-batching portion, with FIFO admission and explicit chunk constraints.

The core implementation is documented in [PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711). At its final head, the main entry points are the [whole-batch chunk check](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/scheduling.py), [packed-attention routes](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/mixfusion/packed_attention.py), and [Qwen-Image model declaration](https://github.com/vllm-project/vllm-omni/blob/f56cd7103dfbded4c39e1ffb5404b484fed376fa/vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py).
