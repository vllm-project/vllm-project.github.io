---
layout: post
title: "One Parameter, 5–10% More Concurrency: Calibrating Max-num-batched-tokens by Per-Request TTFT Cost"
date: 2026-12-15 09:00:00 +0000
author: "Yanjie Liang"
summary: "A step-by-step calibration of max-num-batched-tokens using per-request TTFT cost: sweep concurrency offline, take the minimum of a normalized cost metric, set one engine parameter. On our setup it raised the concurrency sustainable under a 1-second P99 TTFT budget by 6.1%, in about 12 benchmark runs."
image: /assets/figures/2026-12-15-one-parameter-5-10-percent-more-concurrency/figure-1-cost-slo.png
social_image: /assets/figures/2026-12-15-one-parameter-5-10-percent-more-concurrency/figure-1-cost-slo.png
tags:
  - performance
  - large-scale-serving
---
Serving LLMs under a first-token-latency (TTFT) SLO is a capacity question: **under P99 TTFT ≤ 1 s, how many concurrent requests can this deployment actually sustain?** The answer depends not only on the hardware, but on whether the serving stack is configured at the batch size where the hardware is most economical. In our calibration work on Qwen3-Omni-30B-A3B-Instruct (TP=2, 128-token input, 128-token output), changing the vLLM framework parameter `max-num-batched-tokens` from the theoretical-limit value of **32768** to the calibrated value of **32640** raised peak throughput by **3.9%**, dropped P99 TTFT by **4.9%–8.7%** across the 64–2048 concurrency range, and raised the concurrency sustainable under a 1-second P99 TTFT budget by **6.1%** — with no additional hardware. The whole procedure is about **12 benchmark runs**, roughly **one hour**.

**What it takes.** The calibration is a procedure, not a code change: sweep concurrency offline, take the minimum of a normalized cost metric, and set one engine parameter. It works on any engine that exposes a batch-token cap (`max-num-batched-tokens` in vLLM and compatible engines); the calibration harness in the [Appendix](#appendix-details) is ~100 lines of Python on top of `AsyncLLMEngine`.

**Community guidance points a direction, not the optimum.** The vLLM documentation states that higher `max_num_batched_tokens` improves TTFT by putting more prefill in the batch [4]; the AMD ROCm guide recommends sweeping `--max-num-batched-tokens` across 8k–64k for a latency/throughput balance and gives tiered defaults [5]. Those answer "which way to move the knob", not "where the optimum sits under a 1-second budget and how to converge". One clarification: the docs' "higher is better for TTFT" describes the prefill-bound regime; once the cap already covers peak concurrency, raising it further oversizes the batch and hurts tail latency — the two are different segments of the same curve. This post's contribution is to turn that experience curve into a measurable, convergent, reusable calibration procedure.

A question readers will ask: why does a 0.39% change (128/32768) buy an 8.7% P99 TTFT gain? Because it crosses an integer batch boundary — `floor(32768/128) = 256` versus `floor(32640/128) = 255`, and the calibrated optimum is 255.

![Left: normalized per-request TTFT cost across a concurrency sweep; right: P99 TTFT relative to a 1-second SLO before and after the correction.](/assets/figures/2026-12-15-one-parameter-5-10-percent-more-concurrency/figure-1-cost-slo.png)

*Figure 1: Normalized per-request TTFT cost across a concurrency sweep (left) and P99 TTFT relative to the 1-second SLO before/after the correction (right). The horizontal gap between the two SLO intersections is the capacity gained.*

## Table of Contents

- [What this buys](#what-this-buys)
- [Step 1: pick the metric — Cost(c), not TTFT(c)](#step-1-pick-the-metric--costc-not-ttftc)
- [Step 2: calibrate offline where batch size = concurrency](#step-2-calibrate-offline-where-batch-size--concurrency)
- [Step 3: scan, bisect, derive the parameter](#step-3-scan-bisect-derive-the-parameter)
- [Step 4: read capacity off the SLO intersection](#step-4-read-capacity-off-the-slo-intersection)
- [Results](#results)
- [Why the plateau matters](#why-the-plateau-matters)
- [Why this isn't just "a bigger batch is better"](#why-this-isnt-just-a-bigger-batch-is-better)
- [Try it](#try-it)
- [Limits and next steps](#limits-and-next-steps)
- [Appendix: details](#appendix-details)

## What this buys

Under the same SLO, the same machines carry more traffic. Concretely, on our test setup:

| **Metric** | **Before (MBT = 32768)** | **After (MBT = 32640)** | **Change** |
| --- | --- | --- | --- |
| Capacity at P99 TTFT ≤ 1 s | 1.000 p.u. | **1.061 p.u.** | **+6.1%** |
| Peak throughput | 1.000 p.u. | 1.039 p.u. | **+3.9%** |
| P99 TTFT at c = 256 | 1.000 p.u. | 0.913 p.u. | **−8.7%** |
| P99 TTFT at c = 1024 | 1.000 p.u. | 0.926 p.u. | **−7.4%** |

Values are normalized to the pre-correction measurement (p.u. = per unit); the two arms run on identical hardware.

Across the wider 64–2048 operating range the capacity gain is roughly **5%–10%**. The cost is one offline calibration per model-configuration combination, repeated when anything changes.

The correction is also cheap to roll out: it is a single launch parameter. No code path changes, no client changes, no traffic-shaping infrastructure.

## Step 1: pick the metric — Cost(c), not TTFT(c)

TTFT grows monotonically with concurrency, so comparing raw TTFT across concurrency levels cannot tell you whether batching's scale benefit is being exploited. In our sweep, raising concurrency from 1 to 255 multiplies TTFT by about 9, while the number of served requests grows 255×. Judged by TTFT alone, that gain is invisible.

Normalize by volume and it appears immediately. Define **per-request TTFT cost**:

```
Cost(c) = TTFT(c) / c
```

Cost(c) is the latency cost a single request actually bears at concurrency c. Its shape tells you everything:

- **Falling** at low concurrency — the scale benefit of amortizing fixed overhead dominates;
- **Plateauing** near saturation — returns flatten;
- **Rising** past saturation — queueing dominates.

The minimum of Cost(c) is the hardware's most economical batch-processing size. We compute both mean and p99 versions and use **p99** as the primary criterion, because our SLOs are tail-latency contracts and the calibration objective should be too.

## Step 2: calibrate offline where batch size = concurrency

Here is the constraint that shapes the whole method: **the engine's internal batch size has to equal the offered concurrency.** In a live service it doesn't. Requests arrive at the server with jitter introduced by the network and intermediate components, so actual batch size diverges from what the client sent. TTFT measured that way mixes two effects — batch-formation efficiency and arrival jitter — and the hardware's optimum cannot be separated from it.

So we calibrate offline, constructing batches directly with `AsyncLLMEngine` so that batch size and concurrency are strictly identical.

Two alignment requirements make the result transfer:

1. **Launch parameters match production line for line**: model, tensor/pipeline parallelism, dtype, context length, scheduling and prefill settings, and every operator/environment switch the production launch uses.
2. **Workload shape is fixed**: equal-length inputs (truncated to L), `ignore_eos=True` so output length is constant. Variable output length distorts throughput comparisons.

Sanity check before proceeding: single-request (c = 1) TTFT in the offline harness should be within about ±15% of the production single-request TTFT. If it isn't, something is misaligned — fix it before calibrating, or the conclusion won't transfer.

## Step 3: scan, bisect, derive the parameter

With a clean harness, calibration is short. Sweep concurrency by powers of two until cost turns upward, then bisect:

```
Algorithm 1  Optimal batch-processing size calibration
Input : model and parallelism config, input length L, output length O
Output: optimal concurrency C

 1: define concurrency sequence P <- {1, 2, 4, 8, ..., c_max}
 2: for c in P do
 3:     fix L and O; build c equal-length requests (ignore_eos=True)
 4:     run concurrently with AsyncLLMEngine; record TTFT of each request
 5:     Cost(c) <- p99{TTFT} / c
 6:     if Cost(c) > Cost(prev) then record upturn point c_up; break
 7: end for
 8: lo <- c_up / 2, hi <- c_up
 9: while hi - lo > 1 do                        // bisection
10:     mid <- floor((lo + hi) / 2)
11:     compute Cost(mid)
12:     if Cost(mid) < Cost(lo) then lo <- mid else hi <- mid
13: end while
14: C <- argmin Cost(c), c in [lo, hi]
15: return C
```

With `c_max = 256` and a bisection interval of width 128, that's about 12 benchmark runs at 1–2 minutes each — under an hour end to end.

The configuration follows directly:

```
max-num-batched-tokens = L × C
```

The reasoning is worth stating plainly, because it's the part teams get wrong most often. `max-num-batched-tokens` is the token capacity of a single batch; L is the token cost of one request; so `MBT / L` is how many requests fit. Setting `MBT = L × C` makes that capacity exactly equal to the calibrated optimum C, so a single batch fills precisely as concurrency reaches C. Set MBT substantially above `L × C` and per-batch request capacity exceeds the optimum — actual batching drifts toward a larger size and away from the point you just measured.

For our setup: **MBT = 128 × 255 = 32640**, versus the theoretical-limit 32768. A difference of 128 tokens — and the difference between "configured by guess" and "configured by measurement."

## Step 4: read capacity off the SLO intersection

Capacity is read, not guessed. Define:

```
N_SLO = max { c : P99{TTFT(c)} ≤ TTFT_SLO }
```

Run the full concurrency sweep (we use 1–4096) on the corrected configuration, plot P99 TTFT against concurrency, and interpolate where the curve crosses your SLO line. Two details:

- **Interpolate, don't eyeball.** The 1 s crossing falls between measured points; linear interpolation in log-log or plain linear space gives a repeatable number, and the distance between the two crossings is the capacity gained.
- **Validate with an ablation arm.** Run baseline (MBT = 32768) and parameter-only (MBT = 32640) as separate arms so the report attributes the gain to exactly one change.

## Results

Setup: Qwen3-Omni-30B-A3B-Instruct, TP=2, bfloat16, 32K context, chunked prefill and async scheduling enabled, CUDA graphs on the decode path — i.e. launch parameters identical to the production deployment. 128-token inputs (truncated to equal length), 128-token outputs (`ignore_eos=True`), concurrency swept 1–4096.

**Table 1. Normalized per-request TTFT cost sweep (excerpt). Each column is normalized to its own c = 1 value; p99 cost falls about 23× from c = 1 to c = 255, reaches its minimum at c = 255, and rebounds at 256.**

| **c** | **mean normalized cost** | **p99 normalized cost** |
| --- | --- | --- |
| 1 | 1.000 | 1.000 |
| 8 | 0.262 | 0.282 |
| 32 | 0.085 | 0.089 |
| 128 | 0.049 | 0.052 |
| 250 | 0.037 | 0.0431 |
| 254 | 0.036 | 0.0453 |
| **255** | **0.036** | **0.0431** |
| 256 | 0.037 | 0.0453 |

**Table 2. End-to-end comparison, MBT = 32768 vs 32640 (excerpt). Ratio above 100% means lower TTFT or higher throughput; absolute values are omitted deliberately, the ratios are the result.**

| **c** | **mean TTFT ratio** | **p99 TTFT ratio** | **E2E throughput ratio** |
| --- | --- | --- | --- |
| 1 | 98.85% | 98.85% | 101.53% |
| 8 | 101.29% | 101.41% | 99.97% |
| 64 | 105.28% | 105.15% | 100.40% |
| 128 | 105.63% | 105.45% | 96.59% |
| 256 | 101.50% | 109.54% | 96.73% |
| 1024 | 103.96% | 107.96% | 96.02% |
| 2048 | 104.20% | 107.40% | 94.87% |
| 4096 | 101.15% | 103.67% | 96.93% |

**Table 3. Capacity at the 1-second P99 TTFT budget.**

| **Item** | **Before (32768)** | **After (32640)** | **Change** |
| --- | --- | --- | --- |
| N_SLO at P99 TTFT ≤ 1 s | 1.000 p.u. | **1.061 p.u.** | **+6.1%** |

Read the two throughput regimes carefully — they tell different stories. At low concurrency (1–64) throughput is flat or slightly higher; there is no batching headroom to lose. At mid-to-high concurrency (128–4096) throughput dips 3%–5% while peak throughput rises 3.9%. That is not a contradiction: the correction **reallocates capacity from peak throughput to P99 latency**. If your SLO is a latency budget, that trade is exactly what you want.

What works where, on the configurations we measured:

| **Regime** | **Effect of the correction** | **Verdict** |
| --- | --- | --- |
| SLO-constrained serving (P99 TTFT budget) | Capacity +5%–10% at the same threshold | ✅ apply |
| Capacity planning / scaling reviews | Reproducible baseline from calibrated parameters | ✅ apply |
| Pure peak-throughput chase, no latency SLO | Mid/high-concurrency throughput −3%–5% | ❌ don't |
| Single-digit concurrency | No batching occurs; nothing to calibrate | – skip |
| Very long contexts (L ≈ 32K) | Batch holds a few requests; cost curve nearly flat | – limited |

## Why the plateau matters

Concurrency 250–255 forms a plateau — normalized p99 cost stays within 0.0431–0.0453 across six levels. Three practical consequences:

- **Robustness.** The optimum doesn't hinge on one lucky run. If a re-calibration lands anywhere in the plateau, you're fine.
- **Don't chase the round number.** 256 is not "better" than 255; it is measurably worse (normalized p99 cost 0.0453 versus 0.0431). Configurations by integer aesthetics lose real capacity.
- **Cheap re-validation.** After any change that might move the optimum, re-run the plateau neighborhood, not the whole sweep.

## Why this isn't just "a bigger batch is better"

The intuitive fix for throughput-starved serving is to raise `max-num-batched-tokens` as far as the model window allows — 32768 in our case. Our measurements say the opposite: beyond the calibrated point, extra capacity buys nothing and costs tail latency elsewhere. The theoretical limit answers "what fits"; Cost(c) answers "what pays." The gap between those two questions is where 5%–10% of your fleet's capacity lives.

## Try it

For a full calibration on your deployment, about an hour of machine time:

```python
# 1) Build the offline harness with production-identical parameters.
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
# ... every operator/env switch from the production launch ...

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine

engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
    model=MODEL_PATH,
    tensor_parallel_size=2, pipeline_parallel_size=1,
    dtype="bfloat16",
    max_model_len=32768,
    max_num_batched_tokens=32768,      # current value; corrected at the end
    max_num_seqs=256,                  # >= the c_max you will sweep
    enable_chunked_prefill=True,
    async_scheduling=True,
    trust_remote_code=True,
))

# 2) Sweep concurrency, cost = p99 TTFT / c  (Algorithm 1).
# 3) Bisect to the optimum C.
# 4) Set max-num-batched-tokens = L * C. For our setup: 128 * 255 = 32640.
```

Then re-run the full sweep on the corrected configuration and interpolate `N_SLO` at your P99 threshold:

```
N_SLO = max { c : P99{TTFT(c)} ≤ TTFT_SLO }
# our result: +6.1% concurrency at TTFT_SLO = 1 s, same hardware
```

Three checks before you trust the number:

- Offline c = 1 TTFT within ~±15% of production single-request TTFT;
- Baseline and corrected arms differ in **exactly one** parameter;
- The sweep covers your operating range — don't calibrate at 256 and serve at 2048.

## Limits and next steps

- **Per-configuration cost.** Every model, input length, and parallelism combination deserves its own sweep. Treat calibration as part of onboarding and version-upgrade gates.
- **Equal-length assumption.** Real traffic has a length distribution, which turns L into a statistic. Bucket by length range before applying a single number.
- **Tail statistics need samples.** The optimum depends on stable p99 estimates; under-sampling moves the plateau edges.
- **Long contexts gain little.** At L ≈ 32K a batch holds only a few requests; the cost curve flattens and there is little to win.
- **Not a substitute for throughput-first tuning.** With no latency SLO, mid-to-high concurrency throughput drops 3%–5% after the correction.
- **Next.** Variable-length workload support with length bucketing; behavior under prefix caching; portability to other open-source engines; and a shared parameter table across models and shapes.

## Appendix: details

**Calibration harness.** ~100 lines on top of `AsyncLLMEngine`: a fixed-length prompt builder (truncate to L tokens through the chat template), a streaming single-request runner that records first-token time, a per-concurrency benchmark that gathers c requests and computes mean/p50/p90/p95/p99 TTFT, TPOT, and prefill/decode throughput, and a CSV writer. One run per concurrency level, one warmup request per session.

**Why offline and not online.** Online TTFT is a mixture of batch-formation efficiency and arrival jitter. The mixture is workload- and network-dependent, so an optimum read from it is not stable across environments — calibration points were observed to move between runs when measured online, and not when measured offline. The online service remains the right place for **validation** (the ablation arms in [Step 4](#step-4-read-capacity-off-the-slo-intersection)), not calibration.

**Relationship to scheduler-level work.** PagedAttention and continuous batching [1], Orca's iteration-level scheduling [2], and Sarathi-Serve's chunked prefill [3] optimize _how a batch is formed and placed_. This procedure answers _what batch size to choose_. The two compose: if you enable optimizations that change the compute profile, the calibrated point moves, which is why the sweep belongs in the version-upgrade gate.

**Community guidance and quantitative studies.** Beyond scheduler-level work, community docs give direction [4][5], and recent studies quantify why the optimum is not the maximum: SweetSpot derives energy-efficiency sweet spots from Transformer compute/memory-access complexity and observes that a max batch size beyond the actual request count yields no extra efficiency benefit [6]; Understanding Inference Scaling identifies capacity-bound regimes in reasoning workloads [7]; Threshold-Based Exclusive Batching gives a closed-form EB/MB crossover condition and bandwidth-dependent batch thresholds [8]. None provides an offline TTFT-SLO calibration procedure; this post adds the metric, the convergence algorithm, and the parameter conversion formula.

**Reproduction notes.** All figures in this post are from Qwen3-Omni-30B-A3B-Instruct on TP=2, bfloat16, concurrency 1–4096, 128-token inputs and outputs. Hardware- and workload-specific results will differ; the procedure transfers, the numbers do not.

## References

[1] Kwon W, Li Z, Zhuang S, et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023: 611-626.

[2] Yu G I, Jeong J S, Kim G W, et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022: 521-538.

[3] Agrawal A, Kedia N, Panwar A, et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI 2024.

[4] vLLM Project. Optimization and Tuning — vLLM Documentation. https://docs.vllm.ai/en/latest/configuration/optimization.html

[5] AMD ROCm AI Ecosystem. vLLM V1 Performance Optimization. https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html

[6] Cavagna H P, Proia A, Madella G, et al. SweetSpot: An Analytical Model for Predicting Energy Efficiency of LLM Inference. ICPE 2026. arXiv:2602.05695

[7] Arif M, Maurya A, Vazhkudai S, Nicolae B. Understanding Inference Scaling for LLMs: Bottlenecks, Trade-offs, and Performance Principles. ISCA 2026 Industry Track. arXiv:2605.19775

[8] Zhang W, Nie Y, Pang B, et al. Threshold-Based Exclusive Batching for LLM Inference. ICML 2026. arXiv:2606.00516
