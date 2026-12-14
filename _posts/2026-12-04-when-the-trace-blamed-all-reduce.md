---
layout: post
title: "When the Trace Blamed All-Reduce: Checking a Profiler Against Physical Bounds in vLLM"
date: '2026-12-04'
author: AMD Team
summary: "A trace blamed all-reduce in tensor-parallel vLLM. A transfer bound showed that the bytes could not explain the delay. The real causes were graph capture and the MoE GEMM."
description: "A trace blamed all-reduce in tensor-parallel vLLM. A transfer bound showed that the bytes could not explain the delay. The real causes were graph capture and the MoE GEMM."
image: /assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/hero.png?v=20261214-4
social_image: /assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/hero.png?v=20261214-4
math: true
tags:
  - performance
  - hardware
  - rocm
  - moe
---

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/hero.png?v=20261214-4" alt="AMD Instinct MI355X. When the Trace Blamed All-Reduce: using roofline analysis to uncover the real bottleneck in vLLM. Up to 63% higher decode-heavy throughput and up to 48% higher prefill-heavy throughput, compared with the published MI355X vLLM baseline." width="100%"></p>

## TL;DR

We nearly rewrote the all-reduce implementation in vLLM when a TP8 `rocprof` trace showed that QuickReduce cost nearly half of the prefill time, making it appear to be the main bottleneck. However, based on roofline analysis, one calculation stopped us: the data transfer should take only 0.16–0.26 ms, while the trace showed a 7.81 ms delay between ranks. This suggested that the collective was not slow, but was spending most of the time waiting. Figure 1 shows this difference at one all-reduce site.

The delay actually originated on the host side. Incomplete HIP graph capture and CPU contention caused the GPUs to remain idle for 130–160 ms at a time. After resolving this issue, a new profile revealed the actual GPU bottleneck: the W4A8 grouped MoE GEMM. Roofline analysis then helped identify the key optimization opportunities for both decode and prefill.

Software optimizations in vLLM and AMD AITER increased throughput versus the previously published AMD Instinct™ MI355X baseline by up to 63% on decode-heavy workloads and up to 48% on prefill-heavy workloads on a single 8-GPU AMD Instinct™ MI355X node.[^1] The baseline is the set of MI355X vLLM results that the InferenceX dashboard published before this work, and the comparison covers the 32 test configs for which it has a result.

The lesson extends beyond this case. A profiling trace shows where the time is spent, but it does not show why. This post demonstrates how we bridge the gap between the profiling trace and the real causes through roofline analysis.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/hero-trace-vs-bound.png" alt="Left: per-rank all-reduce kernel duration at one TP8 prefill all-reduce, showing seven ranks at about 8 ms and rank 0 at 0.17 ms. Right: the same duration compared on a log axis against bytes-on-the-wire, cross-rank wait, and the host-side stall" width="80%"></p>

*Figure 1: One measured TP8 prefill all-reduce site. Seven ranks arrive early and wait about 6–8 ms, while rank 0 arrives last and passes through in 0.17 ms. On the right, only the green band is data movement: an analytic bound for 39 MB of two-pass BF16 traffic at 150–240 GB/s. It is ~30–49x smaller than the cross-rank wait (blue) and ~500–1,000x smaller than the separately observed host stall (red).*

The input data for this figure is included with the article: [`iter8_l1p0_per_rank_ar.csv`](/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/iter8_l1p0_per_rank_ar.csv).


## Experimental settings

The model is [`gpt-oss-120b`](https://openai.com/index/introducing-gpt-oss/): 36 layers, 128 experts, and four active experts per token. The AMD checkpoint stores MoE weights in MXFP4 and uses FP8 activations, which we refer to as W4A8. We use it as the test workload because one model shows several common bottlenecks: low-intensity GEMMs in decode, high-intensity GEMMs in prefill, many small tensor-parallel collectives, shape-dependent graph capture, and a smaller K at a higher TP degree.

The profiling, kernel tuning, and serving benchmarks in this post were collected in mid-2026 on a single node with eight [AMD Instinct™ MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) GPUs; all referenced vLLM and AITER changes have since merged upstream. The benchmark covered TP1, TP2, TP4, and TP8 at concurrency levels from 4 to 256, with ISL/OSL as 1K/1K and 8K/1K. Regarding profiling, we collected full `rocprof` traces at TP4 and TP8, including per-rank GPU and host timelines.

### Roofline analysis models

We use three models to set performance bounds:

- **Kernel and HBM Roofline:** Compare a GPU kernel's arithmetic intensity with the compute and memory-bandwidth limits. For the W4A8 expert GEMM, the MI355X specification roofs are 5.0 PFLOP/s and 8 TB/s, giving a ridge point of about 625 FLOP/byte.
- **Collective latency and bandwidth:** Separate startup and synchronization latency, data-transfer time, and time spent waiting for other ranks or host progress. Bandwidth matters more for large prefill messages, while latency dominates tiny decode messages.
- **Host timeline and control experiments:** Diagnose host dispatch gaps by comparing GPU time with end-to-end time, repeated runs, captured and eager paths, CPU placement, and per-rank arrival times.

## When the profiling trace blamed all-reduce

Figure 2 shows the initial hypothesis that the later analysis disproved, in the decode view of the first trace. The mismatch was clearer in our first TP8 prefill traces. The collective ranges accounted for roughly half of the profiled step, and the slowest rank spent about twice as long there as the fastest, corresponding to approximately 61% cross-rank imbalance. Imbalance here is the difference between the slowest and the fastest rank, divided by the mean across ranks. For the baseline profiled window in Figure 3, the same definition gives 28.1%.

We nearly started rewriting the all-reduce. Before doing that, we estimated the expected transfer time from the payload size and bandwidth.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/fig_bottleneck_reframed.png" alt="Initial TP8 decode attribution: 174 us in the all-reduce range and 80 us in other GPU compute" width="80%"></p>

*Figure 2: Initial TP8 decode attribution. The all-reduce segment is the duration of the profiler range, including synchronization wait; it is not a decomposition of wire time. In a clean run, collectives accounted for about 14% of decode kernel time.*


## Bound the transfer component

For a 4096-token prefill chunk, the all-reduce payload is $4096 \times 2880 \times 2\ \text{bytes} \approx 22.5\ \text{MB}$. At TP8, a two-pass all-reduce moves approximately $2\frac{p-1}{p} = 2\frac{7}{8} = 1.75$ times the payload, or about 39 MB of estimated wire traffic. This is an upper bound: the profiled all-reduces ran on the quantized INT4 path, which moves fewer bytes than the 16-bit payload. A clean two-pass collective on this system sustained roughly 150–240 GB/s of effective bandwidth. At that rate, the byte-transfer component is approximately $\frac{39\ \text{MB}}{150\text{–}240\ \text{GB/s}} \approx 0.16\text{–}0.26\ \text{ms}$.

The profiled cross-rank stagger was 7.81 ms. Even using the conservative end of the bandwidth range, the stagger was about 30 times larger than the transfer component. Startup latency matters, but it does not turn 39 MB into 7.81 ms of link activity on a path that reaches much higher bandwidth in a clean run.

The calculation supports a specific conclusion:

> **For this payload and this execution window, bandwidth could not explain the observed rank spread. The collective was spending most of the interval waiting, not transferring.**

## Evaluate the first explanation

We then ran the same serving command twice, back-to-back, and decomposed each iteration. The results changed the diagnosis:
- Per-iteration GPU compute repeated within **0.7%**.
- End-to-end throughput changed by about **24%**, from **53.3 to 42.9 requests/s**.
- The slow run contained **130-160 ms host gaps** that affected all eight ranks at once.
- The gaps were centered near `_fused_add_rmsnorm_pad`, not inside a long-running data-transfer kernel.

On a machine without a noisy neighboring workload, the same configuration showed none of the catastrophic stalls. The worst host gap was 2.7 ms and the median was 32 us.

Performance analysis showed consistent GPU execution, with throughput variability traced to host-side system effects rather than GPU compute performance.[^6] The per-rank timeline showed how the host delay looked like a communication problem: one rank arrived late at a blocking all-reduce, while the other ranks waited inside the collective range.

## Fix: incomplete HIP graph coverage plus CPU contention

The serving path used a fixed graph-capture window. Some shapes were captured into a HIP graph, while other shapes fell back to eager, per-kernel dispatch. When a shape took the eager path, the CPU had to submit a longer launch chain. A contended host could interrupt that chain, leaving the GPUs idle.

The blocking collective exposed the arrival-time skew. The profiler attribution was correct—time elapsed inside the all-reduce range—but our first explanation of the cause was incorrect.

The fix had two parts:
1. **Use AITER kernels for the affected operations.** Switching the affected Triton paths to AITER kernels reduced execution variation and made graph capture more consistent.
2. **Widen graph capture and compile more serving shapes.** The `widegraph` configuration captured a larger region and reduced eager fallbacks.

Each change had a different effect, and each effect has its own evidence:
- **Host without a competing workload:** the 130-160 ms host gaps did not occur. The worst gap was 2.7 ms.
- **AITER kernel path:** bottleneck-rank time decreased from 6.11 s to 3.97 s, a **1.54x** improvement, and the sample iteration's cross-rank stagger decreased from 7.81 ms to 0.017 ms, about **460x**.[^6]
- **Wider graph capture:** bottleneck-rank time changed from 3.97 s to 3.94 s, and the remaining communication-imbalance band decreased from **22.5% to 6-12%**.
- **Grouped-GEMM tuning and the swizzle gate** (described in the next sections): these changes give the serving-throughput gain.

The 460x reduction in rank stagger after the kernel-path change shows that the original interval was not bandwidth-bound. No interconnect optimization can make a truly bandwidth-limited 39 MB transfer 460 times faster. The stage ladder in Figure 3 uses **cumulative bottleneck-rank time over the selected profiled window**. It does not decompose collective transfer time or represent an additive end-to-end throughput ablation.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/fig_stage_ladder_reframed.png" alt="TP8 prefill stage ladder from the baseline through the AITER kernel path and wider HIP graph capture" width="80%"></p>

*Figure 3: The AITER kernel-path change produces the large reduction in cumulative bottleneck-rank time, from 6.11 s to 3.97 s. Wider HIP graph capture changes total GPU time only slightly in this window, from 3.97 s to 3.94 s, and tightens cross-rank consistency. The 130-160 ms host stalls did not occur on a host without a competing workload. The percentages report cross-rank imbalance for each stage.*


## Re-profile: the real bottleneck was W4A8 MoE

Once the host-side noise was removed, the largest GPU block became clear: the grouped expert GEMMs in the W4A8 MoE path. We then used a conventional compute/HBM roofline model to analyze the kernel.

### One kernel, two operating regimes

Figure 4 combines **measured tuned-kernel times** with **modelled arithmetic intensity**. The y-axis comes from the best measured `best_us` value for each tuned W4A8 MoE GEMM shape. The x-axis is calculated from a byte model rather than measured from HBM counters: MXFP4 weights count as 0.5 byte per element plus one scale byte per 32 weights, FP8 activations as 1 byte per element, and BF16 outputs as 2 bytes per element.

The plot is a **specification Roofline with measured kernel points**; it does not measure HBM traffic directly. At low `M`, routing collisions could activate fewer experts than the upper-bound model assumes, shifting the point to the right. The decode conclusion still holds because the point remains far below the 625 FLOP/byte specification ridge, but the exact arithmetic-intensity value is not a hardware-counter measurement. At **M = 16**, representative of decode, arithmetic intensity was approximately **3.8 FLOP/byte**, and the kernel reached about **76% of the 8 TB/s specification memory Roofline**[^7]. Because this result is close to the bandwidth roof, faster arithmetic alone cannot create a large gain. Decode optimization should focus on reducing bytes, improving memory access, avoiding padding, and removing latency around the GEMM.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/fig_roofline.png" alt="W4A8 MoE GEMM specification Roofline with measured TP1 tuned-kernel points" width="80%"></p>

*Figure 4: W4A8 MoE GEMM Roofline for the full-model TP1 gate/up and down shapes. The sloped 8 TB/s line and horizontal 5.0 PFLOP/s line are MI355X specification roofs; the blue and orange points use measured tuned AITER kernel times. The gray FP4 and BF16 lines are context only. The x-axis follows the byte model given above.*

At high `M`, representative of prefill, the modelled arithmetic intensity rose to approximately **680 FLOP/byte**. In this model, the point sits just beyond the 625 FLOP/byte specification ridge. The measured throughput was **1.19 PFLOP/s**, about **24% of the 5.0 PFLOP/s specification compute roof**.

This does not prove that every production prefill shape is unambiguously compute-bound: routing balance, padding, metadata, and TP-specific small-K shapes can move the operating point. It does show that the large-M TP1 kernel sweep has substantially more compute headroom than the decode regime. Tile shape, pipeline stages, occupancy, scale handling, and small-K behavior are therefore worth tuning.

### Optimization 1: tune grouped GEMM by serving shape

We added per-shape configurations for the gpt-oss expert shapes on gfx950 and refined fallback selection in AITER. The AITER changes added tuned `(block_m, N, K)` entries for the relevant gfx950 shapes and made untuned shapes fall back to a configuration suited to CDNA4 scale handling.

#### Output buffer layout: size output for padded tiles

The kernel computes tiles over padded N, so the output buffer is sized to padded N while the logical output shape presented to the caller is preserved. This is a correctness/layout requirement rather than a speed optimization, and we do not count it as a performance gain.

### Optimization 2: gate MX-scale swizzling by tensor parallelism

CDNA4 can use a swizzled MX-scale layout that is efficient for some shapes. Swizzling, however, imposes block-size and padding constraints. Tensor parallelism shrinks the per-GPU contraction dimension:
- **TP4:** K = 720
- **TP8:** K = 360

At those small K values, the block-size constraints of the swizzled path can cost more than the layout saves. After retuning both paths, the plain strided layout won **23 of 28** TP4/TP8 test configs (Figure 5) and the swizzled layout was up to **19%** slower on decode-heavy 1K/1K test configs. The swizzled path remained useful for TP1/TP2 and in a small high-concurrency prefill corner.

The vLLM gate therefore selects:

- swizzle **on** for TP1 and TP2;
- strided layout for TP4 and TP8.

Both the weight-load layout and kernel argument use the same `should_use_cdna4_mx_scale_swizzle()` helper. Centralizing the decision is important because a mismatch can silently corrupt the scale tensor.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/swizzle-gate-heatmap.png" alt="Heatmap of swizzled versus strided MX-scale layout across 28 TP4 and TP8 serving test configs, with a diagram of how the BLOCK_K constraint inflates the contraction dimension" width="80%"></p>

*Figure 5: Each square is one test config, shown as a measured A/B test between the two retuned layouts. Tests used the same container image, with the vLLM torch-compile, Triton, and inductor caches purged before each test config. Treating results within 2% as ties, the strided layout wins 23 test configs, the swizzled layout wins 3, and 2 are ties. Swizzling trails in all 14 decode-heavy 1K/1K test configs, by as much as 18.9%. It retains an advantage only for prefill-heavy 8K/1K traffic at 128 and 256 concurrent requests.*

In Figure 5, the lower panel derives the `BLOCK_K` constraint from the two tuned dispatch JSONs. Both paths were retuned before the comparison, so this is a layout A/B at matched tuning quality, not a tuned-versus-untuned artefact. The swizzled MX-scale layout makes scale loads more efficient but requires `BLOCK_K` of at least 256. At TP8 (`K = 360`), the tuned swizzled entry steps a 512-element extent against the strided entry's 384, leaving 152 masked elements per pass against 24, so the discarded work outweighs the scale-load saving. At TP4 (`K = 720`), both paths pad to 768 and mask the same 48 elements; padding does not explain the TP4 regressions, where the swizzled constraint doubles the K step (`BLOCK_K = 256` vs `128`) and the strided layout still wins across decode-heavy configs. The gate follows the measurement: strided at TP4 and TP8, swizzled at TP1 and TP2.

The input data for this figure is included with the article: [`swizzle_ab_28cell.csv`](/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/swizzle_ab_28cell.csv).


## What a higher TP degree costs: smaller K and more padding

Tensor parallelism shards the contraction dimension of the MoE down-projection: `K = 2880/TP` (720 at TP4, 360 at TP8). As K shrinks, each kernel launch has less work per reduction dimension and padding takes a larger share of the tile extent:

- **Padding grows sharply at TP8.** Under the swizzled layout's `BLOCK_K >= 256` constraint, `K = 360` inflates to 512 (+42.2% masked padding) versus 384 (+6.7%) for strided. At TP4 (`K = 720`), both layouts pad identically to 768 (+6.7%).
- **A smaller K reduces matrix-unit efficiency.** From TP4 to TP8, the expert GEMMs reached only about **61% strong-scaling efficiency**[^8].

Two other costs do not shrink when GPUs are added:

- **The router GEMM is replicated, not sharded.** At TP8 it moved to a two-pass split-K path and rose from roughly **200 us to 411 us**.
- **The collective gains a stage.** TP8 uses a two-stage all-reduce. That adds a fixed cost to each of roughly 73 collectives per token step.

In the representative trace, the MoE block took **4,363 us at TP4 and 4,466 us at TP8**, about 2.4% slower[^8]. The net TP8 benefit came from attention, not from the MoE block. Figure 6 compares **single-instance total throughput** across 4 GPUs (TP4) and 8 GPUs (TP8): TP4 wins at concurrency 4, and TP8 pulls ahead in single-instance throughput at concurrency 8 and above, reaching 1.12x on 1K/1K and 1.28x on 8K/1K at concurrency 256. Because TP8 uses twice as many GPUs, those ratios correspond to roughly **0.56x and 0.64x throughput per GPU** relative to TP4; on an 8-GPU node, two TP4 replicas (DP2×TP4) would deliver higher aggregate throughput per GPU, while TP8 trades GPU efficiency for single-instance capacity or latency.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/tp4-tp8-crossover.png" alt="Single-instance total output token throughput versus concurrency for TP4 (4 GPUs) and TP8 (8 GPUs) across both request shapes, with the TP8/TP4 ratio below" width="80%"></p>

*Figure 6: Single-instance total throughput for TP4 (4 GPUs) versus TP8 (8 GPUs) across the concurrency ladder in the 56-config sweep. At concurrency 4, TP8 trails on both shapes (0.93x on 1K/1K and 0.95x on 8K/1K). It crosses over between concurrency 4 and 8, reaching 1.12x (1K/1K) and 1.28x (8K/1K) total throughput at concurrency 256, using 2x the GPUs (~0.56x and ~0.64x per GPU).*

There is no universal best tensor-parallel degree. Choose between TP8 and replicated TP4 (DP2×TP4) based on your latency target, KV-cache requirement, and throughput-per-GPU budget.

## What changed in vLLM and AITER

The gains came from multiple layers working together.

| Layer | Change | Purpose |
|---|---|---|
| vLLM runtime | Wider HIP graph capture and more compiled serving shapes | Reduce eager fallback and host launch gaps |
| vLLM dispatch | TP-aware CDNA4 MX-scale swizzle gate | Select strided layout at TP4/TP8 (avoiding TP8 padding overhead and TP4 decode regressions) and keep layout decisions consistent |
| AITER kernel path | AITER replacements for affected Triton operations | Reduce variation and improve captured execution |
| AITER grouped GEMM | Per-shape gfx950 W4A8 tuning and refined fallback | Improve hot expert GEMM shapes and select suitable configurations for untuned shapes |
| AITER output layout | Allocate W4A8 MoE output for padded N | Match buffer size to padded tail tiles |
| Benchmark operations | CPU isolation/pinning and repeated runs | Separate host noise from GPU execution |

The upstream changes include:

- [AITER PR #3428: W4A8 tuned dispatch, safe fallback, and padded-N output allocation](https://github.com/ROCm/aiter/pull/3428)
- [AITER PR #3580: additional gpt-oss shapes and fallback hardening](https://github.com/ROCm/aiter/pull/3580)
- [vLLM PR #44804: hybrid CDNA4 swizzle gate](https://github.com/vllm-project/vllm/pull/44804)

### Ablation: match each fix to its metric

The optimizations interact, so their gains should not be added. Each change is evaluated with its most relevant metric.

| Stage | Evidence | Observed effect |
|---|---|---|
| Baseline trace | TP8 prefill | 6.11 s bottleneck-rank time; 7.81 ms sample rank stagger; catastrophic host gaps in noisy runs |
| AITER kernel path | Same profiled window | 3.97 s bottleneck-rank time; 0.017 ms sample rank stagger |
| Wider graph capture | Repeated TP8 runs | 3.94 s bottleneck-rank time; residual imbalance reduced to 6-12% |
| Host without a competing workload | Same serving configuration | No 130-160 ms host gaps; worst gap 2.7 ms, median 32 us |
| Grouped-GEMM tuning | Kernel dispatch and hot shapes | Better gfx950 tile/stage choices (standalone full-sweep contribution not isolated) |
| Swizzle gate | 28 TP4/TP8 test configs | Strided layout won 23 test configs; swizzled layout up to 19% slower on 1K/1K test configs |
| Full stack | The 32 test configs that the published baseline covers | 1.63x decode-heavy geomean; 1.48x prefill-heavy geomean;[^1] up to 2.3-2.4x on individual test configs[^2] |

---

## End-to-end results

A test config is one combination of TP degree, concurrency, and request shape. We evaluated TP1, TP2, TP4, and TP8 over seven concurrency levels from 4 to 256 for two request shapes, which gives 56 test configs. Every run started from a cold cache with matched input and output lengths.

The baseline is the set of MI355X vLLM results that the InferenceX dashboard published before this work. It has results for 32 of our 56 test configs: 12 at TP1, 10 at TP4, 10 at TP8, and none at TP2. The geometric means cover these 32 test configs, 16 for each request shape. Against that baseline, the optimized stack delivered the following results (Figure 7):

- **1.63x geometric-mean throughput improvement** on decode-heavy 1K/1K traffic;[^1]
- **1.48x geometric-mean throughput improvement** on prefill-heavy 8K/1K traffic;[^1]
- **2.3-2.4x** on the best individual test configs.[^2]

These are full-stack results. They combine more complete graph capture, AITER kernel paths, grouped-GEMM tuning, and TP-aware layout selection.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/fig_boost.png" alt="Final full-stack throughput speedup over the previously published MI355X-vLLM baseline" width="80%"></p>

*Figure 7: Final full-stack speedup over the previously published MI355X-vLLM snapshot on matched test configs. Dark bars show the geometric mean across test configs; light bars show the best individual test config. This chart summarizes the outcome of the complete stack and does not attribute the gain to individual changes.*

Figures 8 and 9 show the same 32 test configs as throughput-interactivity frontiers, one figure for each request shape. Each point is one test config. The lines connect the configs on the frontier, and the labels give the TP degree of each frontier point.

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/before-after-frontier-1k1k.png" alt="MI355X total token throughput per GPU against interactivity for decode-heavy 1K/1K traffic: published baseline frontier and optimized vLLM plus AITER frontier over the 16 matched test configs" width="80%"></p>

*Figure 8: Decode-heavy 1K/1K traffic on MI355X, before and after. The gray dotted line is the frontier of the previously published MI355X-vLLM baseline. The blue line is the frontier of the optimized stack on the same 16 test configs.*

<p align="center"><img src="/assets/figures/2026-12-04-when-the-trace-blamed-all-reduce/before-after-frontier-8k1k.png" alt="MI355X total token throughput per GPU against interactivity for prefill-heavy 8K/1K traffic: published baseline frontier and optimized vLLM plus AITER frontier over the 16 matched test configs" width="80%"></p>

*Figure 9: Prefill-heavy 8K/1K traffic on MI355X, before and after, on the same 16 test configs. Interactivity is the reciprocal of the median time per output token.*


### Accuracy

AMD's optimized serving path delivered higher performance while maintaining accuracy comparable to the baseline configuration under the same evaluation conditions.[^5]

We publish the evaluation manifest instead of only a headline score. Reproducing a GSM8K result requires the evaluator, metric definition, decoding parameters, and sample count:

| Item | Value |
|---|---|
| Harness | `lm-evaluation-harness` 0.4.9.2 |
| Task | `gsm8k`, task version 3.0, 5-shot, 1319 of 1319 samples |
| Interface | `local-chat-completions` against the served OpenAI-compatible endpoint |
| Decoding | `temperature=0`, `top_p=1`, `max_tokens=1152` |
| Metrics | `exact_match` reported under both `strict-match` and `flexible-extract` |

A representative run on the optimized path scores **0.961 strict-match** and **0.961 flexible-extract**, each with a standard error of 0.005. Across repeated runs, scores range from 0.951 to 0.965. Because that spread is comparable to the standard error, we treat differences within the range as run-to-run noise.

The baseline is the previously published MI355X run on the [InferenceX dashboard](https://inferencex.semianalysis.com/evaluation), from the same sweep as the throughput baseline. It uses the same task definition and sample count. That run scores **0.954 strict-match** and **0.954 flexible-extract** at TP1, and 0.942 and 0.942 at TP8, each with a standard error of 0.006.

The two metrics agree within 0.001 here. For models that answer in prose, however, `strict-match` can fall sharply while `flexible-extract` remains high. A GSM8K score is therefore ambiguous unless its filter is specified.

We do not use this score as a headline result. It is a regression guard on the serving-path changes, not a claim about the model's reasoning quality.

---

## Serving recipe

The following command reproduces the optimized serving path used for these measurements. Because nightly images change, pin the image digest and source commit SHAs when publishing results.

```bash
# vLLM 0.23.1-dev + AITER 0.1.16 + Triton 3.6.0 used for these measurements
# The command below was verified on this current image (vLLM 0.35.0rc1)
IMAGE=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
MODEL=amd/gpt-oss-120b-w-mxfp4-a-fp8

export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_TRITON_ROPE=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
export AMDGCN_USE_BUFFER_OPS=0

vllm serve "$MODEL" \
  --tensor-parallel-size 8 \
  --attention-backend ROCM_AITER_UNIFIED_ATTN \
  --compilation-config '{"pass_config": {"fuse_rope_kvcache": true}}' \
  --block-size 64 \
  --gpu-memory-utilization 0.95 \
  --no-enable-prefix-caching \
  --reasoning-parser openai_gptoss
```

`--reasoning-parser openai_gptoss` is required for the vLLM 0.23.x configuration used here. Without the appropriate gpt-oss parser, Harmony-channel output may not appear in the expected chat-completions content field, invalidating an accuracy test.

The TP-aware CDNA4 MX-scale layout decision is internal. No user flag is required: TP1/TP2 select the swizzled path, while TP4/TP8 select the strided path.

`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4` enables the quantized collective path only when its dispatch conditions are met. In the profiled TP8 traces, every all-reduce ran on this INT4 path.

---

## Conclusion

The first trace told a convincing story: all-reduce appeared to dominate, so communication looked like the bottleneck. A simple bound showed that the bytes could not account for the observed delay. A control experiment then located the missing time on the host. Fixing HIP graph coverage and unstable execution paths removed the false bottleneck and exposed the real one: W4A8 grouped MoE GEMMs that were memory-bound in decode and below the compute roof in prefill.

The sequence matters more than any single kernel change.

- **Profiler ranges tell us where time was attributed.**
- **Performance bounds tell us whether that attribution can explain the runtime.**
- **Controlled experiments establish the cause.**
- **Re-profiling reveals the next bottleneck.**
- **One kernel can need opposite fixes.** The expert GEMM reached 76% of the memory roofline[^7] in decode and only 24% of the compute roofline in prefill. Decode needs fewer bytes. Prefill needs better tile and pipeline choices.
- **A layout that wins at one TP degree can lose at the next.** At TP8 (`K = 360`), the swizzled layout pads 152 elements per pass versus 24 for strided; at TP4 (`K = 720`), strided still outperforms swizzled across decode-heavy configs despite identical 48-element padding.

The combined vLLM and AITER changes improved the MI355X serving sweep by 1.63x geometric mean on decode-heavy traffic and 1.48x on prefill-heavy traffic,[^1] with all changes merged upstream. More importantly, the investigation left one lesson for the next model, the next kernel, and the next accelerator:

> **A trace shows the measured time. A roofline shows what the kernel should cost. The gap is where the real bottleneck hides.**

---

## Acknowledgements

We would like to thank everyone who contributed to this work, including Xiaohu Guo, Chang Liu, Chun Fang, Rohan Potdar, Lixun Zhang, Peng Sun, Andy Luo, and Hongxia Yang.

## Resources

- [vLLM](https://github.com/vllm-project/vllm)
- [AMD AITER](https://github.com/ROCm/aiter)
- [InferenceX dashboard](https://inferencex.semianalysis.com/) (source of the previously published MI355X vLLM baseline results)
- [AMD Instinct™ MI355X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)
- [AMD W4A8 gpt-oss-120b checkpoint](https://huggingface.co/amd/gpt-oss-120b-w-mxfp4-a-fp8)
- [OpenAI gpt-oss model overview](https://openai.com/index/introducing-gpt-oss/)
- [AITER PR #3428](https://github.com/ROCm/aiter/pull/3428)
- [AITER PR #3580](https://github.com/ROCm/aiter/pull/3580)
- [vLLM PR #44804](https://github.com/vllm-project/vllm/pull/44804)

## Benchmark disclaimer

Measurements were run on an AMD Instinct™ MI355X platform using the configuration below.

**Hardware configuration**

8× AMD Instinct™ MI355X GPUs (gfx950) with 2× AMD EPYC™ 9575F 64-Core processors.

**Software configuration**

Ubuntu 22.04.5 LTS, ROCm/HIP runtime 7.2.53211, vLLM 0.23.1rc1.dev1120+g0f0f28b53, PyTorch 2.11.0+gitd0c8b1f, Transformers 5.13.1, Python 3.12.13, AITER 0.1.16, Triton 3.6.0.

Results apply to the hardware, software, model, request shapes, tensor-parallel degrees, and measurement procedures described here. Differences in server configuration, firmware, framework and vLLM versions, kernel selection, clocks, drivers, optimizations, or concurrent system activity can materially change performance.

## Footnotes

[^1]: Testing conducted by AMD as of July 2026 on a single 8-GPU AMD Instinct™ MI355X system serving gpt-oss-120b (W4A8). Results compare the optimized software stack with previously published AMD Instinct™ MI355X vLLM results, for the 32 of 56 test configurations that have a previously published result. The test configurations include tensor-parallel settings, concurrency levels, and prompt/request shapes. Performance improvements reflect a combination of vLLM, AITER, kernel, tuning, and software optimizations. System manufacturers may vary configurations, yielding different results. MI350-082.

[^2]: Testing conducted by AMD as of July 2026 on the system configuration shown, comparing the optimized software stack with previously published AMD Instinct™ MI355X vLLM results using the same GPU configuration and serving harness. Results are based on the best-performing configuration from a 56-configuration serving benchmark sweep. The reported 2.3×–2.4× throughput improvement reflects the highest result observed; aggregate benchmark results are reported separately in MI350-082. System manufacturers may vary configurations, yielding different results. MI350-083.

[^5]: Testing conducted by AMD as of July 2026 using identical evaluation settings for optimized and baseline serving configurations. Accuracy results of 0.9613 strict-match and 0.9606 flexible-extract (standard error 0.0053) showed no statistically significant accuracy regression under the tested conditions. Results may vary. MI350-086.

[^6]: Based on detailed profiling and controlled validation testing conducted by AMD on the same AMD Instinct™ MI355X system. Analysis determined that the observed delay was attributable to host-side execution and synchronization effects rather than network or data-transfer bandwidth limitations. Reported cross-rank stagger reduction reflects a profiled-window synchronization metric, not an end-to-end application throughput measurement. Results may vary. MI350-087.

[^7]: Testing conducted by AMD as of May 2026 using a representative decode workload configuration (M=16). Measured kernel performance was 22.9 TFLOP/s. Arithmetic intensity was modeled at approximately 3.8 FLOP/byte for the W4A8 (MXFP4-weight/FP8-activation) path. Roofline analysis using the AMD Instinct™ MI355X peak HBM3E bandwidth specification of 8 TB/s indicated approximately 76% memory-bandwidth utilization. Results are derived from measured kernel execution times and modeled workload characteristics and are not based on direct HBM bandwidth-counter measurements. Results may vary. MI350-088.

[^8]: Testing conducted by AMD on a single 8-GPU AMD Instinct™ MI355X system using the amd/gpt-oss-120b-w-mxfp4-a-fp8 model and official vLLM serving harness. Results were measured across tensor-parallel configurations and serving workloads. Observed throughput and scaling efficiency depended on workload shape, concurrency level, and serving configuration. Results may vary. MI350-089.
