---
layout: post
title: "Serving DeepSeek-V4.1-Flash on Atlas 950 SuperPoD with vLLM Ascend"
author: "The Ascend Team on vLLM"
summary: "We evaluated DeepSeek-V4.1-Flash decode with vLLM Ascend on a 64-NPU Atlas 950 SuperPoD configuration. The 128K/1K benchmark covers six batch sizes."
image: /assets/figures/atlas-950-superpod-deepseek-v41-flash/atlas-950-superpod-hardware.png
tags:
  - hardware
  - performance
  - models
---

We evaluated DeepSeek-V4.1-Flash decode with vLLM Ascend on a 64-NPU Atlas 950 SuperPoD configuration. The 128K/1K benchmark covers six batch sizes. We also measured how decode scales from DEP8 to DEP64 and examined the framework, MegaMoE, and hardware choices that shape those results.

## Decode performance on Atlas 950 SuperPoD

Figure 1 shows the measured decode operating points on Atlas 950 SuperPoD at DEP64. Each marker represents one batch size per NPU.

<iframe class="vllm-embed" src="/assets/interactive_pages/atlas-950-superpod-deepseek-v41-flash.html?figure=1" title="DeepSeek-V4.1-Flash decode on 64 NPUs" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 610px; border: 0; overflow: hidden;"></iframe>

**Figure 1.** vLLM-Ascend measurements (W4A4 path) on the 128K/1K workload, with official DeepInfer points for reference.

<style>
/* The website repeats image alt text above the numbered captions. */
img[src*="/figures/atlas-950-superpod-deepseek-v41-flash/"] + figcaption { display: none; }
#decode-table[open] .when-closed, #wide-ep-table[open] .when-closed { display: none; }
#decode-table[open] .when-open, #wide-ep-table[open] .when-open { display: inline !important; }
</style>

<details id="decode-table">
<summary><span class="when-closed">Show table</span><span class="when-open" style="display: none;">Hide table</span></summary>
<div role="region" aria-label="Decode performance data" tabindex="0" style="overflow-x: auto;">
<table>
<thead>
  <tr><th align="right">Batch per NPU</th><th align="right">vLLM-Ascend W4A4 tok/s/user</th><th align="right">vLLM-Ascend W4A4 output tok/s/NPU</th><th align="right">DeepInfer tok/s/user</th><th align="right">DeepInfer output tok/s/NPU</th></tr>
</thead>
<tbody>
  <tr><td align="right">8</td><td align="right">319.88</td><td align="right">2,559.02</td><td align="right">332</td><td align="right">2,660</td></tr>
  <tr><td align="right">16</td><td align="right">276.31</td><td align="right">4,420.92</td><td align="right">295</td><td align="right">4,730</td></tr>
  <tr><td align="right">32</td><td align="right">206.40</td><td align="right">6,604.65</td><td align="right">213</td><td align="right">6,810</td></tr>
  <tr><td align="right">64</td><td align="right">132.96</td><td align="right">8,509.57</td><td align="right">131</td><td align="right">8,390</td></tr>
  <tr><td align="right">128</td><td align="right">77.84</td><td align="right">9,964.15</td><td align="right">71.3</td><td align="right">9,130</td></tr>
  <tr><td align="right">256</td><td align="right">43.21</td><td align="right">11,062.70</td><td align="right">38.8</td><td align="right">9,940</td></tr>
</tbody>
</table>
</div>
<p>DeepInfer values are approximate coordinates read from the <a href="https://github.com/deepseek-ai/DeepInfer/blob/main/doc/images/decode_pareto_ascend.png">official decode chart</a>.</p>
</details>

### Measurement setup

We ran the DeepSeek-V4.1-Flash decode benchmark with **vLLM-Ascend**, using **DEP64** across 64 NPUs on eight nodes. Here, DEP64 denotes **DP64 with EP64 and TP1**. The target model had 384 routed experts and one replica per rank, for seven physical experts per NPU. The 128K/1K workload uses a logical input length of **131,072 tokens** with Mock KV and an output length of **1,024 tokens** per request. DSpark proposed three draft tokens per step with a synthetic acceptance length of 3.25.

All six batch sizes are evaluated in steady state, where all 64 ranks operate at the target batch size with no queued requests. We report output throughput as generated tokens per second per NPU, and derive equivalent per-user speed by dividing per-NPU throughput by the per-NPU batch size.

## Scaling decode with wider expert parallelism

In the **128K-input Wide EP benchmark** at **32 concurrent requests per NPU**, **vLLM-Ascend** reached **6,604.65 output tok/s/NPU at DEP64**, up from **3,409.63** at DEP8 (**+93.7%** across the tested configurations). Over the same range, the mean decode step fell from **30.13 ms to 15.80 ms**. All four configurations used forced balanced routing, one redundant target expert per NPU, and DSpark with three draft tokens and a synthetic acceptance length of 3.25.

<iframe class="vllm-embed" src="/assets/interactive_pages/atlas-950-superpod-deepseek-v41-flash.html?figure=2" title="Decode scaling with vLLM-Ascend" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 680px; border: 0; overflow: hidden;"></iframe>

**Figure 2.** Mean decode step time breakdown by stage across EP8 to EP64, with per-NPU output throughput shown above each bar.

<details id="wide-ep-table">
<summary><span class="when-closed">Show table</span><span class="when-open" style="display: none;">Hide table</span></summary>
<div role="region" aria-label="Wide EP scaling data" tabindex="0" style="overflow-x: auto;">
<table>
<thead>
  <tr><th>Decode configuration</th><th align="right">Concurrent requests</th><th align="right">Target experts per NPU</th><th>Engram placement</th><th align="right">Output tok/s/NPU</th><th align="right">Mean step (ms)</th><th align="right">Target MegaMoE (ms/step)</th></tr>
</thead>
<tbody>
  <tr><td>DEP8</td><td align="right">256</td><td align="right">49</td><td>CPU offload</td><td align="right">3,409.63</td><td align="right">30.13</td><td align="right">18.16</td></tr>
  <tr><td>DEP16</td><td align="right">512</td><td align="right">25</td><td>HBM</td><td align="right">4,738.41</td><td align="right">21.46</td><td align="right">10.45</td></tr>
  <tr><td>DEP32</td><td align="right">1,024</td><td align="right">13</td><td>HBM</td><td align="right">5,988.60</td><td align="right">17.32</td><td align="right">6.69</td></tr>
  <tr><td>DEP64</td><td align="right">2,048</td><td align="right">7</td><td>HBM</td><td align="right">6,604.65</td><td align="right">15.80</td><td align="right">5.06</td></tr>
</tbody>
</table>
</div>
</details>

### Where wider EP saves time

A wider EP group spreads the target model&#39;s 384 routed experts across more devices. With one redundant expert per NPU, the local expert count drops from **49 at EP8** to **25 at EP16**, **13 at EP32**, and **7 at EP64**. Target MegaMoE time falls from **18.16 ms** to **5.06 ms** per step.

EP8 used CPU offload for Engram. From EP16 through EP64, Engram stayed in HBM. Across those HBM configurations, per-NPU throughput was **39.4%** higher at EP64 and the mean step was **5.66 ms** shorter. Target MegaMoE time fell by **5.39 ms**, about **95%** of the net step-time reduction. The rest of the target model stayed near 8 ms per step (**8.17 ms at EP16** and **8.22 ms at EP64**).

### What DEP64 delivers

From DEP32 to DEP64, total concurrency doubled from **1,024 to 2,048 requests** at the same per-NPU batch size. Output throughput per NPU rose **10.29%**, and the mean step fell from **17.32 ms to 15.80 ms**. The incremental throughput increase was smaller than the **26.4%** observed from EP16 to EP32. By EP64, target MegaMoE took **5.06 ms** per step and the rest of the target model took **8.22 ms**, leaving less of the full step for further MoE improvements to shorten.

## Framework optimizations for decode

### Reducing attention metadata overhead

We compute request boundaries and logical window positions once per batch and share them across KV cache groups. For compatible cache groups, we replace a series of small launches with two batched kernels, one for slot mapping and one for sliding-window indices. We also reuse views into preallocated buffers across replays of the same graph shape.

The metadata optimizations reduce host-side stalls, cutting median decode step latency by **20% at 8 requests per DP rank** and saving **more than 400 µs per step** in high-throughput serving.

We also capture indexer metadata preparation on a separate stream inside the decode graph. It starts once the batch inputs are ready and runs alongside the earlier model layers on the main stream. The graph synchronizes the streams when the indexer needs the results later in the forward pass.

![Attention metadata sharing across KV cache groups and preparation on a separate graph stream](/assets/figures/atlas-950-superpod-deepseek-v41-flash/framework-attention-metadata.png)

**Figure 3.** Compatible KV cache groups share metadata and use two batched kernels. Indexer metadata preparation runs alongside earlier model layers, with a graph dependency before the indexer consumes the results.

### Pinning CPU threads to boost wide-EP decoding

Shorter decode steps give the host less time to prepare and submit the next batch. With wide EP, a late submission on one rank can leave the others waiting at the next expert exchange. We pin each rank&#39;s EngineCore and worker to a dedicated CPU pool on the NUMA node local to its NPU. Keeping those threads in the same pool limits CPU migration and helps reduce kernel submission jitter. Giving each rank on a server its own pool also reduces CPU contention across ranks.

Within each rank, we separate scheduling and kernel launches from runtime housekeeping. In a typical small-batch configuration, the EngineCore and worker share **five logical CPUs** for request scheduling, batch preparation, and kernel launches, while the worker&#39;s ACL, release, and runtime recycle threads each run on a dedicated logical CPU outside that pool.

![Per-rank NUMA-local CPU pools and separate logical CPUs for runtime housekeeping](/assets/figures/atlas-950-superpod-deepseek-v41-flash/framework-wide-ep-cpu-affinity.png)

**Figure 4.** Each rank has its own CPU pool. The expanded view shows the small-batch placement, with five logical CPUs shared by the EngineCore and worker and three dedicated logical CPUs for housekeeping.

### Fine-grained TP for attention output projection

Pure-DP decode replicates the attention output projection on every rank. vLLM Ascend can shard that projection across a subgroup of DP ranks while each rank keeps ownership of its requests. For the two-stage DSA projection, `wo_a` is split along attention-output groups and `wo_b` along the matching input channels. This reduces the projection weight each NPU stores and reads. [vLLM Ascend Fine-Grained TP guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/Fine_grained_TP.html#working-principle)

An **All-to-All** sends each activation group to the rank holding its weight shard. Each rank applies its local `wo_a` and `wo_b` shards to the tokens from all ranks in the subgroup. A **Reduce-Scatter** sums the partial projections and returns the full output for each token to its original rank. The DSA path uses fixed-capacity exchange buffers sized for the decode graphs.

![Fine-grained TP for DSA output projection, showing All-to-All and Reduce-Scatter across two data-parallel ranks](/assets/figures/atlas-950-superpod-deepseek-v41-flash/framework-oproj-fine-grained-tp.png)

**Figure 5.** Each rank projects its assigned attention-output groups for both batches, then receives the complete projection for its own tokens.

### Fine-grained TP for the LM head

The LM head maps final hidden states to vocabulary logits. vLLM Ascend can split the LM-head weight along the **vocabulary dimension** across a DP subgroup. Each rank stores and reads only its vocabulary shard. The runner pads the hidden-state rows to a fixed capacity and uses **All-Gather** to share them within the group. A local GEMM scores the gathered rows against one vocabulary shard. An **All-to-All** returns the logit shards to each request&#39;s owner, which reassembles the full vocabulary logits for its own rows and samples from them. [vLLM Ascend LM-head implementation](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/vocab_parallel_embedding.py)

Configure the split with `finegrained_tp_config.lmhead_tensor_parallel_size`. LM-head TP supports eager and graph execution, including standalone MoE serving and disaggregated decode. It can also compose with standard TP. In that configuration, a final TP All-Gather completes the vocabulary for each owner&#39;s rows.

![Fine-grained TP for the LM head, showing hidden-state All-Gather, vocabulary-sharded GEMM, and logits All-to-All](/assets/figures/atlas-950-superpod-deepseek-v41-flash/framework-lmhead-fine-grained-tp.png)

**Figure 6.** In this example, standard TP is 1. Each rank scores both batches against its vocabulary shard and receives full-vocabulary logits for its own requests.

## Under the hood · Optimizing MegaMoE with W4A4

The Wide EP sweep shows why MegaMoE is worth optimizing. Even at EP64, the target-model MegaMoE stage takes 5.06 ms of the 15.80 ms mean decode step at 32 requests per NPU. We optimized three parts of the routed path: the handoff from MegaMHC to dispatch, the activation processing between the two expert matrix multiplications, and the return of the expert outputs to the token owner.

### Direct handoff from MegaMHC to routed experts

MegaMHC quantizes the normalized activations into two outputs. For routed experts, it writes packed MXFP4 E2M1 activations and scales directly into the MegaMoE communication buffer. Dispatch pulls that representation from the source rank, and the gate/up grouped matrix multiplication (GMM1) runs FP4 × FP4 on the Cube cores (AIC) with packed W4 weights and their scales.

The shared expert runs locally on the source rank and uses MXFP8 activations with a separate set of scales. This preserves the A8W8 shared-expert path while letting the routed experts use W4A4.

### Fusing the work between GMM1 and GMM2

The routed epilogue on the Vector cores (AIV) applies SwiGLU, multiplies by the routing weight, and requantizes the result to MXFP4. The down projection (GMM2) consumes the packed FP4 values and E8M0 scales directly, so both routed matrix multiplications use FP4 × FP4. Combine returns the routed outputs to the token’s original rank, where they are added to the local shared-expert output.

![Fused MegaMoE routed and shared expert data paths](/assets/figures/atlas-950-superpod-deepseek-v41-flash/megamoe-a4w4-fused-kernel.png)

**Figure 7.** MegaMHC writes MXFP4 for the routed branch and MXFP8 for the local shared branch. The routed epilogue packs the input for GMM2 before Combine returns the result.

### Returning expert outputs with URMA

**URMA (Unified Remote Memory Access)** provides remote memory operations over UnifiedBus. In MegaMoE Combine, the expert rank reads each completed GMM2 output tile from global memory and writes it directly into the token owner&#39;s receive buffer, bypassing the sender&#39;s Unified Buffer staging copy. Each tile is submitted as soon as it is ready, so the write can overlap computation on subsequent tiles. The operator handles completion checks and buffer reuse. [openEuler documentation on URMA](https://docs.openeuler.org/en/docs/24.03_LTS_SP3/server/releasenotes/key_features.html)

### Data-as-Flag completion

The receiving rank initializes each receive slot with a reserved **BF16 sentinel**. An arriving URMA payload overwrites that value. The Vector core checks readiness and accumulates the ready expert outputs in the same pass over the payload. It commits a token&#39;s routed result once all its selected experts have returned, then adds the local shared-expert output. The fast path tracks up to 16 candidate tokens using double-buffered receive slots, so a token with a pending route can wait while other tokens complete.

![MegaMoE Combine flow showing direct URMA writes to the token owner, BF16 sentinel replacement, and per-token reduction](/assets/figures/atlas-950-superpod-deepseek-v41-flash/megamoe-combine-urma-data-as-flag.png)

**Figure 8.** Each completed expert tile is written directly to its destination slot. At the token owner, Data-as-Flag checks arrival and reduces the expert outputs as each token becomes ready.

### EP64 kernel measurements at equal input sizes

The EP64 kernel benchmark uses the W4A8 path as the baseline at matching per-rank batch sizes. The reported MegaMoE speedup increases from **1.065× at batch 128** to **1.276× at batch 1,024**.

<iframe class="vllm-embed" src="/assets/interactive_pages/atlas-950-superpod-deepseek-v41-flash.html?figure=9" title="MegaMoE gains increase with the per-rank batch" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 530px; border: 0; overflow: hidden;"></iframe>

**Figure 9.** Relative MegaMoE W4A4 kernel speedup over the W4A8 baseline (dashed line) at equal per-rank batch sizes.

## Inside Atlas 950 SuperPoD

Atlas 950 SuperPoD uses Ascend 950DT NPUs, Kunpeng 950 host processors, and Huawei&#39;s UnifiedBus interconnect. Huawei lists **64 Ascend 950DT NPUs and 16 host CPUs per compute cabinet**. [Huawei Atlas 950 SuperPoD announcement](https://www.huawei.com/en/news/2026/3/mwc-superpod-ai) · [Atlas 950 SuperPoD product specifications](https://www.hiascend.com/en-sg/hardware/cluster)

### Ascend 950DT compute and memory

<div role="region" aria-label="Data table" tabindex="0" style="overflow-x: auto;">
<table>
<thead>
  <tr><th>Published specification</th><th align="right">64-NPU compute cabinet</th></tr>
</thead>
<tbody>
  <tr><td>Ascend 950DT NPUs</td><td align="right">64</td></tr>
  <tr><td>HBM capacity</td><td align="right">96 GB per NPU (64 × 96 GB per cabinet)</td></tr>
  <tr><td>Peak HBM bandwidth</td><td align="right">4.0 TB/s per NPU</td></tr>
  <tr><td>Theoretical peak FP16 / BF16 compute</td><td align="right">31.1 PFLOPS per cabinet</td></tr>
  <tr><td>Theoretical peak MXFP8 / HiF8 compute</td><td align="right">58.8 PFLOPS per cabinet</td></tr>
  <tr><td>Theoretical peak MXFP4 compute</td><td align="right">114.1 PFLOPS per cabinet</td></tr>
</tbody>
</table>
</div>

Huawei publishes compute peaks at cabinet scope. The FP16/BF16 figure corresponds to approximately **486 TFLOPS per NPU** when divided across 64 NPUs. [Atlas 950 SuperPoD product specifications](https://www.hiascend.com/en-sg/hardware/cluster)

The third-generation Da Vinci AI Core pairs Cube cores for matrix multiplication with Vector cores for operations such as activation, scaling, and quantization. Direct data exchange and shared on-chip memory let the two core types pass intermediate results with less data movement. The Cube cores support MXFP8 and MXFP4 natively. In the MegaMoE path above, the Cube cores run the two expert matrix multiplications and the Vector cores apply the fused SwiGLU, routing-weight, and requantization epilogue. Packed MXFP4 feeds the second matrix multiplication directly.

### UnifiedBus inside a 64-NPU cabinet

Each Ascend 950DT NPU exposes 15 links at 112 GB/s each through its I/O die for high-speed NPU-to-NPU interconnect, delivering up to **1.68 TB/s of bidirectional UnifiedBus bandwidth per NPU**. Inside each 64-NPU compute cabinet, the eight NPUs on each blade are connected via **direct full-mesh links**, allowing any NPU to reach its seven peers directly, while the eight blades interconnect through **Clos switching** (Figure 10). [Atlas 950 SuperPoD product specifications](https://www.hiascend.com/en-sg/hardware/cluster)

![Atlas 950 SuperPoD compute cabinet and UnifiedBus topology, showing an eight-NPU full mesh and a Clos fabric across blades](/assets/figures/atlas-950-superpod-deepseek-v41-flash/atlas-950-superpod-hardware.png)

**Figure 10.** Atlas 950 SuperPoD cabinet architecture and UnifiedBus topology.

Wider EP changes both expert placement and communication. At EP64, each rank hosts **seven physical experts**, and routed activations are dispatched to the ranks that own the selected experts. After the expert matrix multiplications, Combine returns the outputs to the original rank. The in-cabinet fabric gives that traffic both direct and switched paths. The EP64 results reflect the net balance between dispatch/combine communication overhead and the compute savings from hosting fewer experts per rank.

## Outlook

We would like to thank DeepSeek for open-sourcing and sharing DeepSeek-V4.1-Flash and its optimized kernels, which provided the foundation for this work, and for publishing DeepInfer and its performance results, which gave us a strong reference to learn and compare against.

Next, we will further optimize performance across different workloads at the system level, including kernels and scheduling.

<script>
(() => {
  // Match the height of each interactive figure to its content.
  addEventListener('message', (event) => {
    const data = event.data;
    if (data?.type !== 'vllm-embed-resize' || !Number.isFinite(data.height) || data.height <= 0) return;
    for (const frame of document.querySelectorAll('iframe.vllm-embed')) {
      if (frame.contentWindow === event.source) frame.style.height = Math.ceil(data.height) + 'px';
    }
  });

  const benchmarkTables = [...document.querySelectorAll('#decode-table, #wide-ep-table')];
  let tablesWereOpen;
  addEventListener('beforeprint', () => {
    tablesWereOpen = benchmarkTables.map(table => table.open);
    benchmarkTables.forEach(table => { table.open = true; });
  });
  addEventListener('afterprint', () => {
    benchmarkTables.forEach((table, index) => { table.open = tablesWereOpen[index]; });
  });
})();
</script>
