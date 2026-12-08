# MixFusion: detailed implementation and measurement notes

By Yunyang Deng, Desen Sun, Yongxing Ren and Fuyin Wang.

These notes accompany [the blog post](/2026/12/07/mixfusion.html). They preserve the detailed tables and reproduction boundaries from the reviewed draft. The [data package](measurement-data.zip) contains raw measurements, protocols and SHA-256 checksums. Original experiments use `vllm-omni@f56cd7103dfbded4c39e1ffb5404b484fed376fa`; the operator confirmed H200 hardware and raw runtime identifiers remain in the archive.

<a id="attention-routes"></a>

## Restore complete samples for attention

Qwen-Image joint attention operates on text and image tokens. For sample A, the logical sequence is:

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

## Why choose chunks over padding or a flat stream?

`stack([A, B, C])` cannot produce a rectangular `[batch, sequence, channels]` tensor when the sequence lengths differ. Chunking supplies equal-length rows without dropping or padding image tokens. Ten rows still represent three images.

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

## How much padding would this avoid?

For `B` images with lengths `n_i`, image padding to the longest sequence processes `B * max(n_i)` token positions, while exact chunking and flat packing process `sum(n_i)`. The following are **analytical operation counts**, not latency measurements. The attention columns assume 128 valid text tokens per image and count logical query–key pairs; tiled kernels need not execute exactly this many operations.

| Images, one of each unless stated | Real image tokens | Image tokens after longest-sequence padding | Extra image-token positions | Full joint-attention pairs: unpadded → padded |
| --- | --- | --- | --- | --- |
| 1024², 1024×768, 768×1024 | 10,240 | 12,288 | 20.0% | 38,322,176 → 53,526,528 |
| 512², 768², 1024², 1536² | 16,640 | 36,864 | 121.5% | 112,394,240 → 349,241,344 |
| Four 1024² images | 16,384 | 16,384 | 0% | 71,368,704 → 71,368,704 |

The three-image example would process 20% more image-token positions if padded; equal-sized images have no such padding overhead. The attention counts are `sum((n_i + 128)^2)` and `B * (max(n_i) + 128)^2`. Ordinary resolution-bucketed batching already avoids image padding, so MixFusion’s opportunity against that baseline is sharing execution across groups. These counts explain the tradeoff with padding, not the measured speedup against ordinary batching.

The 128-token text length is an analytical assumption. The real prompts in our model experiment have 18–24 valid positive-prompt tokens and 12 negative-prompt tokens; image tokens dominate their joint sequences even more strongly.

<a id="original-profile"></a>

## Original instrumented profile

Combining resolution groups may make matrix operations more efficient, reduce host submission gaps, or both. The original profile counts instrumented **module calls**, not individual CUDA kernel launches. It shows fewer calls while processing the same real image tokens (the supplemental attention run below was collected separately):

| Mixed-workload range | Calls, dense → MixFusion | Inclusive CPU time | Accumulated device time |
| --- | --- | --- | --- |
| Image QKV projection | 480 → 120 | 39.4 → 8.4 ms | 102.6 → 102.2 ms |
| Image MLP | 480 → 120 | 78.0 → 45.0 ms | 275.0 → 278.3 ms |

The counts follow directly from 60 blocks × two CFG branches × four dense groups or one packed group. QKV and MLP show no clear reduction in accumulated device time here. Fewer module calls suggest less submission work, but inclusive CPU ranges contain nested calls and waits. These totals cannot determine how much of the approximately 109 ms step-time reduction comes from matrix efficiency or reduced GPU waiting.

A separate [supplemental run](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/review-controls.json) measured the same outer `Attention.forward` boundary on both sides. Device time increased from **85.6 to 144.2 ms** for mixed grids, including packed gathering and restoration. The broader joint-attention module, including projections and QK/RoPE work, increased from **266.0 to 301.3 ms**. The homogeneous attention boundary also cost more: **73.9 → 99.3 ms**.

The profile points to a tradeoff: fewer host-side calls, more work inside packed attention. These nested ranges must not be added. The supplemental uninstrumented medians were 796.2 → 692.3 ms for mixed grids and 546.0 → 553.7 ms for homogeneous grids, matching the direction of the original runs.

<a id="scheduler-trace"></a>

## Does the scheduler actually form mixed batches?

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

The dense trace has waiting requests on 211 scheduling passes; the packed trace has none after admission. New requests joined work already in flight, as Qwen-Image’s default mixed-phase setting allows. Earlier admission can also mean sharing a step with a larger image; the HTTP replay in the main article is where we measure the resulting end-to-end latency.

The packed trace hits **142 of 186 CFG plan lookups (76.3%)**, with 44 rebuilds. The [cache timing experiment](#plan-reuse) measures the cost of those layout changes. The [raw traces and summary](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-summary.json) record batch membership and per-request waits. [Separate stage profiling](#stage-notes) explains how shared denoising time is attributed to each request.

<a id="layout-checks"></a>

## Layout checks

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

## Initial image pairs

The main article defines PSNR, SSIM and the historical numerical reference. These first eight pairs use independent request-state clones, identical encoded prompts and noise, and 20 denoising steps. PSNR is computed on decoded float32 RGB in [0,1] before PNG quantization.

| Initial four-image layout | Final image PSNR, samples 0–3 | Samples ≥25 dB (reference) |
| --- | --- | --- |
| Mixed grids, MixFusion versus dense | 39.57, 32.01, 37.18, 29.43 dB | 4/4 |
| Four 768² images, MixFusion versus dense | 23.54, 34.13, 23.92, 30.19 dB | 2/4 |

<a id="numerical-propagation"></a>

![Additional image PSNR distributions relative to 25 dB, and first-step block errors under natural and same-input replay.](extended-validation.svg)

*Supplementary Figure S1. Left: individual samples and the historical numerical reference. Right: first-step image-stream error against dense; median and range across four images and two CFG branches. Supplying dense inputs to every block isolates local differences from propagation.*

## Where the numerical differences enter

Instrumentation across all 60 blocks found identical first-block inputs, modulation, normalization and image/text QKV projections; the first differences appear inside joint attention. Supplying each packed block with the corresponding dense inputs greatly reduces later errors, showing how local differences propagate through the natural trajectory.

We also found that identical attention values can produce slightly different projection outputs when their memory layouts differ. The [attention and projection replays](#numerical-notes) isolate these effects. They locate numerical differences; they do not establish a full-generation quality fix.

<a id="h200-method"></a>

## H200 environment and step timing

The experiment uses source `f56cd71`, PyTorch 2.14.0+cu130, vLLM 0.33.0, Diffusers 0.40.0, cuDNN 9.24, eager BF16, FlashAttention, TP=1 and sequential true CFG=4. Both modes use the same Qwen-Image weights; all 27 model-component files match revision `75e0b4be04f60ec59a75f475837eced720f823b6`. [Raw results and checkpoint hashes](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/README.md) are available separately.

Both modes allowed four images. The dense control grouped compatible requests by their original height and width: four groups for the mixed case and one group for the homogeneous case. After two warmup forwards per mode, we collected six samples with alternating execution order. Timing includes step-batch construction, driver validation and both CFG forwards, with device synchronization around the measurement. It excludes prompt encoding, scheduler updates, VAE decoding, HTTP and queueing. This is an execution experiment, not a serving-throughput result.

<a id="http-method"></a>

## HTTP workload and timing

We extended the experiment to the actual HTTP path at `f56cd71`, using the same checkpoint and runtime, TP=1, batch cap four and client concurrency four in both modes. Each leg replays 32 requests: five at 512²/20 steps, ten at 768²/20, fourteen at 1024²/25, and three at 1536²/35. The request order is shuffled with seed 42; image seeds are 6711+i. We restart the server before every leg, exclude four two-step warmups, and reverse the mode order in the second round. E2E starts at HTTP dispatch, excluding the separately recorded client semaphore wait. Throughput divides completed requests by the whole replay window.

<a id="stage-notes"></a>

## How shared denoising time is counted

A separate [profiled replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/serving-results.json) completed 128 requests, with throughput of 0.1533 → 0.1623 and 0.1509 → 0.1623 requests/s in the two rounds. Its profiler synchronizes around modules, so the unprofiled run above supplies the main serving comparison.

Each request is credited with the full duration of every shared denoising step it joins. Adding these per-request times would count shared work repeatedly; they are not a measure of total GPU work. Under this accounting, median denoise time rose from **6.16–6.18 s to 19.80–19.87 s**. This still matters to latency: an image can enter sooner but then spend longer executing alongside larger images. Median VAE decode stayed around 71–72 ms; peak **reserved** memory was 64.11 → 64.34 GiB, distinct from allocated memory in the execution table.

The response's `queue_wait_ms` measures orchestrator enqueue-to-handling time, below 0.4 ms at the median here. The twelve-request trace measures diffusion-scheduler admission directly.

<a id="chunk-ablation"></a>

## Is the largest exact chunk always faster?

We held pretrained DiT weights, synthetic latents, text tensors, and full sample attention fixed, then forced three exact divisors for image lengths 4096, 3072, and 3072. This is an internal adapter ablation, not a public chunk-size configuration. We excluded the first call after changing the layout and rotated the measurement order.

| Chunk length | Chunk rows | Median single forward, six samples | Maximum output difference from GCD layout |
| --- | --- | --- | --- |
| 256 | 40 | 327.46 ms | 0 |
| 512 | 20 | 326.28 ms | 0 |
| 1024, the GCD | 10 | 327.43 ms | 0 |

The outputs were identical for all three layouts. Timing ranges overlap and the medians differ by less than 0.4%, giving no clear winner. GCD minimizes the number of rows without padding; choosing the fastest kernel shape would require a separate search. We have not benchmarked an optimized flat implementation.

<a id="mechanism-method"></a>

## Operator and timeline follow-up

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

## Compilation and graph coverage

Regional compilation generated kernels but hit Dynamo’s eight-recompile limit, with a guard involving an `img_mod.forward` hook wrapper. A fresh packed-only process also recorded graph breaks and hit the limit. The [compiler records](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/compile-mixfusion-results.json) therefore do not establish fully compiled performance. Hooks are mounted even for dense admission at this revision. `diffusion_use_graph=True` also leaves this Qwen-Image pipeline in eager mode without a denoise graph runner. All reported speedups apply to eager execution.

<a id="plan-reuse"></a>

## Plan reuse under batch turnover

An apparent **92.9 ms** in `pack_inputs` included GPU waiting, with **zero plan builds**. Synchronizing before the call moved that wait outside it; cache-hit host time became **0.09–0.21 ms**. This changed attribution, not the amount of computation.

The [turnover experiment](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/turnover-results.json) confirms that replacing values at fixed shapes and text lengths reuses plans. Changing a positive prompt’s length rebuilds that CFG branch; removing or restoring a request rebuilds both. Each branch keeps only its last layout. With preceding GPU work synchronized, median host time was **0.13 ms/hit and 0.95 ms/miss**. These measurements characterize reuse; they are not additional serving speedups.

<a id="earlier-a100"></a>

## Earlier A100 results

The tensor-parallel measurements [reported in PR #6711](https://github.com/vllm-project/vllm-omni/pull/6711) compare the MixFusion switch while retaining `--step-execution --max-num-seqs 8` in both modes. The disabled leg can still batch compatible same-resolution requests. The PR also contains an H200 comparison with different batch caps (one versus eight); it is excluded here.

These earlier runs used two or four A100-SXM4-80GB GPUs, with batch cap and concurrency eight and 64 requests per mode per round. They used an older code snapshot and a local serving compatibility shim, so they are a separate dataset from our H200 runs. The [environment, shim and workload](#a100-method) are documented below.

Values below are **MixFusion disabled → enabled**. Throughput is successful requests divided by the client measurement window. E2E latency runs from HTTP dispatch through response parsing and excludes client semaphore wait; percentiles use NumPy linear interpolation.

| Configuration | Throughput, requests/s | E2E P50, seconds | E2E P99, seconds |
| --- | --- | --- | --- |
| TP=2, round 1 | 0.1014 → 0.1104 | 76.20 → 62.86 | 123.55 → 128.79 |
| TP=2, round 2 | 0.1014 → 0.1104 | 76.12 → 62.92 | 123.60 → 129.94 |
| TP=4, round 1 | 0.1437 → 0.1724 | 53.51 → 39.96 | 81.90 → 82.45 |
| TP=4, round 2 | 0.1444 → 0.1723 | 53.13 → 40.52 | 81.95 → 83.39 |

![PR-reported A100 throughput and P99 latency for MixFusion disabled and enabled at TP=2 and TP=4, with two rounds each.](a100-toggle.svg)

*Supplementary Figure S2. Reported results from PR #6711 at test snapshot `4739d95`, with batch cap eight in both modes and the same evaluation shim. These are the table's reported measurements, not new runs for this article.*

Throughput improved by approximately 8.9% at TP=2 and 19.3–20.0% at TP=4, with lower median latency, but **P99 increased in all four comparisons**. The aggregate data cannot separate the effects of longer shared steps, long requests occupying slots, and FIFO blocking. The workload includes six 1536² requests with 35 steps, making per-resolution traces especially useful. Both rounds replayed the same workload.

<a id="a100-method"></a>

## Earlier A100 setup

**Environment and scope.** The tensor-parallel runs used Qwen-Image on NVIDIA A100-SXM4-80GB GPUs, BF16, FlashAttention, sequential true CFG 4.0, and eager execution in both modes. TP=2 used two GPUs and TP=4 used four. The tested tree was [`4739d95`](https://github.com/vllm-project/vllm-omni/tree/4739d95ed9938361e4cb4bc6081d04bbf601fe70), preceding the final PR head. The environment used vLLM 0.29.0 with a local serving shim bridging the tree's 0.33 API imports. Because container shared memory was limited to 64 MB, the same shim also configured the diffusion MessageQueue to 1 MiB × 2 chunks and bounded its shared-memory wait to 2 seconds. These are measurements of that evaluation environment, not an unmodified release configuration.

**Workload and method.** Each leg replayed 64 requests: 10 at 512²/20 steps, 20 at 768²/20 steps, 28 at 1024²/25 steps, and 6 at 1536²/35 steps. The official serving benchmark used HTTP `/v1/chat/completions`, client concurrency eight, an unlimited request rate, negative prompts, diffusion seed 1234, and workload seed 42. Eight two-step warmup requests at concurrency eight were excluded. MixFusion used a minimum chunk length of 256 and maximum chunk count of 128. The server restarted before each leg; the second round reversed the execution order. All legs completed 64/64 requests without failures.

<a id="numerical-notes"></a>

## Attention and projection diagnostics

In the [same-QKV replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/attention-results.json), matching QK/RoPE paths makes valid Q/K/V tensors identical. Fixed-length and varlen FlashAttention then agree exactly on the positive CFG branch but differ by about 0.10% relative RMSE on the negative branch. Both differ from FP32 math SDPA by roughly 0.20–0.23%; this alone does not identify a faulty BF16 kernel.

The [projection replay](https://github.com/Bounty-hunter/vllm-project.github.io/blob/916e314079642816d45f9c963f2026df94149723/assets/figures/mixfusion/reproduce/projection-results.json) reveals a second contribution. Identical positive-branch attention values enter the image projection with different strides: `[7151616, 3072, 1]` for dense slices containing a text-token gap and contiguous `[7077888, 3072, 1]` for restored packed images. Projection outputs differ by 0.278–0.281% relative RMSE; making both inputs contiguous removes that local difference. It is a diagnostic, not a validated full-trajectory correction.
