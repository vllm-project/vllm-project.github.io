---
layout: post
title: "Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin: Up to 8× the Throughput of GB300"
author: "NVIDIA, Inferact, and the vLLM Team"
summary: "vLLM with Dynamo on NVIDIA Vera Rubin NVL72 serves Kimi K3.1 Pro at up to 8x the per-GPU throughput of GB300 NVL72, using per-phase parallelism with DWDP, data-parallel load balancing, an HBM KV pool, and Rubin-specific kernels."
image: /assets/figures/2026-12-09-kimi-k31-pro-vera-rubin/hero.png
social_image: /assets/figures/2026-12-09-kimi-k31-pro-vera-rubin/hero.png
tags:
  - hardware
  - performance
  - models
---

<p align="center">
<img src="/assets/figures/2026-12-09-kimi-k31-pro-vera-rubin/hero.png" alt="Kimi K3.1 Pro on NVIDIA Vera Rubin NVL72 with vLLM: 8× throughput per GPU against GB300 NVL72 at 103.5K tokens/s/GPU (238 tokens/s/user), SemiAnalysis InferenceX" width="100%">
</p>

## TL;DR

On [SemiAnalysis AgentX](https://inferencex.semianalysis.com/infx/inference/kimi-k31-pro?g_model=Kimi-K3.1-Pro&g_engine=vllm&i_seq=agentic-traces), vLLM with Dynamo on NVIDIA Vera Rubin NVL72 serves Kimi K3.1 Pro at up to **8.08× the throughput per GPU** of NVIDIA GB300 NVL72 at the same interactivity, 103.5K tokens/s per GPU at 238 tokens/s per user. Peak throughput reaches **175.8K tokens/s per GPU**, and a single request runs at **885 tokens/s per user**.

This post walks through the optimizations behind these results:

- **The right parallelism for each phase.** Prefill and decode each get their own layout, which changes with load. Prefill uses TP8 + DCP8 for low latency and DEP with dense Distributed Weight Data Parallelism (DWDP) for high throughput, which lets DEP fit on 8 GPUs and frees memory for KV. Decode uses TP16 + DCP16 at low concurrency and hybrid DP8 × (TP4 + DCP4) with wide EP at high concurrency.
- **Balanced ranks and more KV capacity.** A data-parallel load balancer (DPLB), with context-aware routing in the NVIDIA Dynamo router and a per-step time budget in the vLLM scheduler, keeps the lockstep DEP prefill ranks evenly loaded. DWDP and the HBM KV pool work in synergy: DWDP frees 58 GiB of HBM per prefill GPU, and the pool turns it, plus decode headroom, into a global Mooncake KV store shared with host DRAM. Together they add 2,752 GiB (+15%) and keep the prefix-cache hit rate at 95.5% at max throughput.
- **Kernels near the speed of light.** A latency-specialized decode path rebuilt for NVIDIA Rubin makes the batch-1 decode step 1.57× faster, and Rubin-local MegaMoE and a persistent KDA decode kernel make the high-batch MoE layer up to 2.8× and KDA decode 3.8× faster.

<p align="center">
  <img src="/assets/figures/2026-12-09-kimi-k31-pro-vera-rubin/figure-1.png?v=3" alt="SemiAnalysis InferenceX: Kimi K3.1 Pro throughput per GPU vs P90 interactivity, Vera Rubin NVL72 vs GB300 NVL72" width="100%">
  <br>
  <em>Figure 1. SemiAnalysis InferenceX, total tokens/s per GPU vs. P90 interactivity, NVIDIA Vera Rubin NVL72 vs. GB300 NVL72, both on Dynamo vLLM.</em>
</p>

## The right parallelism for each phase

Kimi K3.1 Pro is a 2.78T-parameter MoE with about 105B active parameters per token, and its 93 layers mix Kimi Delta Attention (linear) and sparse attention about 3:1.

At low concurrency, latency per step decides speed, so each request is spread over many GPUs. At high concurrency, expert-weight bytes per token and KV memory decide throughput. Prefill and decode differ too, so each gets its own layout.

### Prefill

We use **TP8 + DCP8 for prefill at low concurrency** and **DEP8 or DEP16 with DWDP at high throughput**.

#### High throughput: DEP + DWDP

At high load, DEP prefill is about 1.5× faster than TP8 + DCP8 for the same 8K new tokens per GPU. Data parallelism gives each GPU whole requests, so the dense layers need no collectives and every kernel gets large, independent work.

DEP has two costs. First, memory: plain DEP8 does not fit. Each GPU holds its share of the routed experts (about 180 GiB) plus a full copy of the 68 GiB of dense weights, and runs out of memory at load. Second, lockstep: DEP16 fits, but its 16 ranks synchronize at every MoE layer, so the slowest rank (one with a longer context or more expert tokens) sets the pace for the whole group.

We address the memory cost with Distributed Weight Data Parallelism (DWDP), developed in [TensorRT LLM](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.html). Each GPU keeps only a shard of the dense weights and fetches the rest from its peers over NVIDIA NVLink, two layers ahead. The routed experts stay on expert parallelism, since copying them would move too much data per layer. DWDP suits Rubin: all 72 GPUs in an NVL72 rack share one NVLink domain, and prefill chunks are long enough to hide the copies behind compute.

DWDP buys two things, shown in Figure 2:

- **DEP fits on 8 GPUs.** Without DWDP, the smallest DEP prefill group that fits is 16 GPUs. With it, DEP8 fits, so prefill capacity can be added in steps of 8 GPUs to match the decode rate in P/D disaggregation. A smaller group also means fewer ranks in lockstep, and the router gets more independent prefill queues.
- **More KV memory.** On DEP16, DWDP raises the KV cache per GPU from 71 to 129 GiB. The freed HBM also extends the global KV store beyond host DRAM (see the HBM KV pool section below).

<iframe class="vllm-embed" src="/assets/interactive_pages/k31r-figure-2.html" title="HBM per prefill GPU by layout: weights, DWDP staging buffers, activations + workspace, KV cache" style="display: block; width: 100%; height: 491px; border: 0; overflow: hidden;" loading="lazy" scrolling="no"></iframe>

*Figure 2. HBM per prefill GPU by layout: weights, DWDP staging buffers, activations + workspace, and KV cache.*

Which layout wins depends on load. At mid concurrency, two DEP8 + DWDP8 groups beat one DEP16 group, because less time goes to waiting for the slowest rank. At max throughput, many more sessions are active at once and each one's context has to stay cached between turns. KV capacity then binds, so DEP16 + DWDP16, with the most free HBM, wins.

#### Low latency: TP8 + DCP8

At low concurrency, only a few prompts arrive at a time, so prefill throughput is not the bottleneck; what matters is how fast each prompt finishes. DEP would run each prompt on a single GPU, while TP8 + DCP8 splits it across all 8, giving lower TTFT than DEP.

### Decode

The best decode layout depends on load. Figure 3 shows decode step time for each layout as requests per GPU grow: TP16 + DCP16 is fastest below about 1.5 requests per GPU, and hybrid DP × (TP4 + DCP4) with wide EP above it.

<iframe class="vllm-embed" src="/assets/interactive_pages/k31r-figure-3.html" title="Decode step time by layout and load (7 draft tokens, 78K context, VR200)" style="display: block; width: 100%; height: 557px; border: 0; overflow: hidden;" loading="lazy" scrolling="no"></iframe>

*Figure 3. Decode step time by layout and load (7 draft tokens, 78K context, VR200).*

- **Below 1.5 requests per GPU: TP16 + DCP16.** TP splits the matrix operations, and DCP splits each request's cached context by position, so each GPU reads only 1/16 of the weights and context per step. At 1/4 request per GPU or less, it is 2–3.5× faster than the DP layouts.
- **Above 1.5 requests per GPU: hybrid DP8 × (TP4 + DCP4) with EP32.** DP assigns requests to groups of four GPUs. Within a group, TP4 and DCP4 split the dense work and each request's context, and the MoE layers route tokens across the whole decode engine. The DP layouts stay flat at 13–16 ms up to 4 requests per GPU, because lockstep ranks read all their experts no matter how many rows they hold. EP32 reads half the expert bytes of EP16 (44.6 vs 89.1 GiB per GPU), so it is 2 ms faster from 2 to 16 requests per GPU and fits 36 requests per GPU instead of 26.
- **Why not pure DEP.** DEP16 and DEP32 run within 1–2 ms of the hybrids, but every GPU keeps a full copy of the 68 GiB of non-expert weights. The hybrid shares them across 4 GPUs, which leaves 51 GiB more KV per GPU, reads 4× fewer dense bytes per step, and cuts the lockstep ranks per engine from 32 to 8.

## Engine: balanced ranks and more KV capacity

### Data-parallel load balancing (DPLB)

Data-parallel prefill ranks step in lockstep, so each step lasts as long as its busiest rank. On real agentic workloads, prompts range from a few thousand new tokens to tens of thousands; token counts per rank are already nearly equal (busiest/mean within 1.10), but long-context attention work is not. DPLB balances at two levels.

**Context-aware routing in the Dynamo router.** The router picks the prefill instance and the DP rank together, sending each request where it will finish soonest, estimated from its uncached tokens, its attention cost over the cached context and the work already queued there. At C512 on matched nodes this gave +7% throughput and cut P90 TTFT by 13% and P99 TTFT by 45%.

**A time budget per step in the vLLM scheduler.** Each rank's step is capped by estimated time rather than by token count, and long prompts are scheduled last. In an in-server A/B on DEP16, this cut the share of each step spent waiting for the busiest rank from 30.0% to 24.5% and raised prefill throughput by 10–14%.

### HBM KV pool: idle HBM as extra KV capacity

At the max-throughput point, the binding limit is KV store capacity, not compute. Agentic sessions sit idle between turns, and each one's context, often over 100K tokens, has to stay cached through the gap for the next turn to hit the prefix cache. The more sessions run at once, the more context must stay cached. Once it outgrows the store, contexts are evicted before their next turn, the hit rate drops, and every miss becomes a long-context re-prefill that takes prefill time away from new work. Past that point, adding concurrency lowers throughput instead of raising it.

Cached context lives in one global Mooncake pool over the host DRAM of every tray, so any prefill rank can load any session's prefix over RDMA. Host DRAM per tray is fixed, but the GPUs leave HBM unused: DEP16 + DWDP16 leaves the most prefill HBM free (Figure 2), and decode keeps headroom beyond the KV its running requests need. We extend [the HBM KV pool for MiniMax M3.1 Flash](https://juntian777.github.io/optimize-vllm/m31f-hbm-pool/) to K3.1 Pro: each prefill and decode GPU gives the HBM it does not need for serving to Mooncake as an HBM slice, which joins the same global pool as host DRAM. At C2176 the slices add 2,752 GiB (42 GiB per prefill GPU, 44 GiB per decode GPU), 15% on top of 17,824 GiB of host DRAM, and the measured hour holds the prefix-cache hit rate at 95.5%.

## Kernels near the speed of light

At low batch, a decode step is a long chain of short kernels and cross-GPU syncs, so the low-latency work removes launches, syncs and serial dependencies. At high batch, the MoE layer and KDA decode dominate, so the work there is moving fewer bytes and keeping them on the die that reads them.

### Low latency: a specialized decode path

We start from vLLM's existing specialized decode backend, which runs each step as one CUDA graph of PDL-chained CuTe DSL kernels with cross-GPU communication inside the kernels. Our kernel changes on top of it make the decode step **1.57× faster at batch 1** and **3.2× faster at batch 10** (Figure 4).

<iframe class="vllm-embed" src="/assets/interactive_pages/k31r-figure-4.html" title="Full decode step, baseline vs optimized, TP16 + DCP16 with 7 draft tokens" style="display: block; width: 100%; height: 562px; border: 0; overflow: hidden;" loading="lazy" scrolling="no"></iframe>

*Figure 4. Full decode step, baseline vs optimized, TP16 + DCP16 with 7 draft tokens.*

<details>
<summary>What we changed to speed up the low-latency decode step</summary>

- **Retuned for Rubin, with finer-grained overlap.** Every kernel's dispatch tables are tuned for Rubin's SM count, and many hand-offs that waited for a whole kernel to finish now use fine-grained signals, so each kernel starts on data as it arrives: the KDA head streams in its weights while the previous MoE tail finishes, the o-proj starts on the head's output, and the experts start as soon as routing lands.
- **Rubin MoE expert kernel.** An expert kernel built for Rubin, with the activation fused in. The shared expert runs off the routed experts' path, so the two overlap instead of running back to back.
- **Fused KDA head.** KDA's projection and recurrence run as one kernel on a thread-block cluster, which writes the recurrent state once per step rather than once per draft token.
- **Sharded verify.** Draft tokens are verified on each GPU's slice of the vocabulary, so the full-vocabulary logits are never gathered across GPUs.
- **Sparse attention under the merge.** The cross-GPU top-k merge is a single NVLink multicast, and sparse attention starts on each GPU's local candidates while the merge is in flight.

</details>

### High throughput: Rubin-local MegaMoE and KDA decode

At high batch, the MoE layer runs 1.8× faster than the baseline at EP16 and 2.8× faster at EP32, and KDA decode runs 3.8× faster (Figure 5).

<iframe class="vllm-embed" src="/assets/interactive_pages/k31r-figure-5.html" title="Time per layer of the high-batch decode kernels, baseline vs optimized (µs, lower is better)" style="display: block; width: 100%; height: 537px; border: 0; overflow: hidden;" loading="lazy" scrolling="no"></iframe>

*Figure 5. Time per layer of the high-batch decode kernels, baseline vs optimized (µs, lower is better).*

<details>
<summary>How the MoE and KDA decode kernels got faster</summary>

**MoE (MegaMoE).** We built on top of FlashInfer's MegaMoE, which runs token dispatch, the routed experts and combine in one persistent kernel. We made its communication lighter (a symmetric-memory arena instead of NVSHMEM, and a 32× smaller per-step exchange of expert sizes), deepened the dispatch pipeline, tuned the tiles per shape, and folded the input norm into the combine; outputs stay bit-identical. The kernel is also die-aware. Each Rubin GPU has two dies, and HBM reads from the local die run at about 18 TB/s versus 13 TB/s when weights are striped across both. We place each expert's weights on one die and run its tiles only on that die's SMs, which cuts the MoE kernel time by 16–18% at EP16 decode sizes.

**KDA decode.** Instead of a Triton verify followed by a separate commit kernel, we run one persistent kernel in which each SM loops over (request, head) pairs. For each pair it reads the 64 KiB FP32 state, folds in the previous step's accepted tokens, writes the checkpoint, solves the 8×8 delta-rule system, and applies RMSNorm, the gate and MXFP8 quantization. The persistent kernel alone takes a layer from 162.3 to 42.7 µs.

</details>

## Acknowledgments

This work was led by Wei Zhao from NVIDIA and the Inferact team. We thank Moonshot AI for open-sourcing Kimi K3.1 Pro, NVIDIA for access to Vera Rubin NVL72 systems and for engineering support across Dynamo and the Rubin kernels, and SemiAnalysis for the AgentX benchmark and the InferenceX results.

<script>
// The interactive figures post their content height ("vllm-embed-resize"); size each iframe to fit.
addEventListener("message", (e) => {
  if (!e.data || e.data.type !== "vllm-embed-resize") return;
  for (const f of document.querySelectorAll("iframe.vllm-embed"))
    if (f.contentWindow === e.source) f.style.height = e.data.height + "px";
});
</script>
