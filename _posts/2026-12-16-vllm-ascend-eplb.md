---
layout: post
title: "Don't Let One NPU Stall Your MoE Cluster: Inside vLLM Ascend's Async EPLB"
author: "Fuwei Tian"
date: 2026-12-16
summary: "How vLLM Ascend (Model Runner V2) tackles MoE load imbalance with STAIR scheduling, HIXL one-sided native FRACTAL_NZ transfers, ACL Graph fusion, and static deployment—plus Atlas A3 and 8× A5 benchmarks."
image: /assets/figures/vllm-ascend-eplb/fig1_eplb_overview.png
social_image: /assets/figures/vllm-ascend-eplb/fig1_eplb_overview.png
tags:
  - eplb
  - moe
  - performance
  - hardware
  - vllm-ascend
---

![Comparison of MoE expert load across NPUs before and after enabling vLLM Ascend EPLB](/assets/figures/vllm-ascend-eplb/fig1_eplb_overview.png)

When serving large Mixture-of-Experts (MoE) models such as DeepSeek, Qwen3-MoE, or GLM across multiple NPUs, teams typically enable **Expert Parallelism (EP)** to shard hundreds of experts across devices.

In production traffic, however, token routing is naturally skewed: a handful of popular experts saturate their host NPUs while colder experts sit mostly idle. Because every MoE layer synchronizes across ranks, **the single slowest NPU holds back the entire cluster**, driving up both Time to First Token (TTFT) and Time Per Output Token (TPOT).

**EPLB (Expert Parallelism Load Balancer)** addresses this with a simple idea: **create extra replicas of hot experts and place them on underutilized NPUs to spread the load**.

Making that work in production without hurting latency requires solving three practical engineering problems: planning placements that do not oscillate, moving multi-megabyte expert weights without stalling active inference, and keeping routing lookups and load tracking compatible with static graph replay. This post walks through how **vLLM Ascend (Model Runner V2, compatible with vLLM v0.34.0 and `main`, supporting A2 / A3 / A5)** solves each of them—along with real benchmark results.

## 1. Pure-Async Three-Plane Architecture: Decoupling Planning, Movement, and Inference

Rather than re-implementing a parallel load balancer, vLLM Ascend builds directly on upstream vLLM's EPLB control plane (load windows and rearrangement transactions) and separates Ascend-specific execution into three planes—**Control, Movement, and Data**—running fully asynchronously with layer-by-layer commits:

![Pure-async three-plane EPLB pipeline in vLLM Ascend](/assets/figures/vllm-ascend-eplb/fig2_async_three_plane.png)

* **Layer-by-layer async commits without global stalls**: A background worker transfers expert weights one layer at a time. Only between forward steps does the main thread commit a completed layer, refresh its routing table in place, and signal the worker via a deferred event that the receive buffer can be reused. Foreground inference never pauses for transfers and never reads half-written weights.
* **Balanced from step 0**: When redundant experts are configured, vLLM Ascend distributes redundant replicas round-robin across all EP ranks at startup (instead of packing them onto the last ranks), giving the cluster a balanced initial layout before the first rearrangement runs.

## 2. Core Design Highlights

### 1. STAIR: Default Placement Policy Built for Bursty Traffic

Unlike greedy policies that look only at average token counts, vLLM Ascend's default **STAIR (Statistically and Temporally Aware Incremental Rearrangement, see [RFC #17506](https://github.com/vllm-project/vllm-ascend/issues/17506))** policy models temporal variance, co-activation, and cluster topology:

* **Covariance-aware risk modeling**: STAIR compresses the load window into chronological bins (64 by default), computes weighted mean, variance, and the **full expert-to-expert covariance matrix**, and scores each rank using a quantile risk metric (`μ + z·σ`). Two experts that tend to spike together are placed on different NPUs to avoid resonance hotspots.
* **Dual hysteresis gates & non-regression checks**: Rearrangement triggers only when balance drops below a relative threshold (default `0.95`) or absolute threshold (default `0.90`), preventing pointless thrashing. Candidate layouts are rejected if either **mean** or **P95** peak-to-average rank imbalance regresses.
* **Topology budgets & GIL-free subprocess planning**: Operators can cap per-rank and cross-node transfers (for example, `cross_node_transfer_limit=0` strictly forbids cross-node moves). Retained experts stay in their existing slots, and intra-node transfers are preferred first. MoE layers are sharded round-robin across all EP ranks and planned in **persistent isolated subprocesses**, keeping CPU planning completely off the main Python inference thread's GIL.

### 2. HIXL One-Sided Transfers + Native `FRACTAL_NZ` Without Format Casts

On Ascend NPUs, quantized MoE weights are typically converted after loading into Ascend's Cube-friendly fractal layout **`FRACTAL_NZ`** (including parameterized C0 variants such as `FRACTAL_NZ_C0_16` for low-bit quantization). Converting weights back to ND, staging them through host CPU memory, and recasting to NZ on the destination NPU adds heavy latency and PCIe/CPU contention.

![Traditional CPU staging vs vLLM Ascend HIXL one-sided native FRACTAL_NZ transfer](/assets/figures/vllm-ascend-eplb/fig3_hixl_nz_vs_trad.png)

* **HIXL one-sided `READ` into a dedicated receive buffer**: By default, the receiving NPU issues one-sided HIXL `READ` operations directly from remote NPU HBM into a local receive buffer—**zero host CPU copies, zero writes to live weights during inference, and zero interruption to the sender's foreground stream**. All participating expert weights and receive buffers are registered in 2 MiB-aligned merged regions with pinned underlying storage.
* **Native `FRACTAL_NZ` preservation & buffer-to-workspace commit**: Each quantization method exposes the exact tensors its kernel reads via `get_eplb_weight_views()`. Receive buffers are allocated with `torch_npu.empty_with_format` so they preserve the source expert's exact NZ format and stride (avoiding ACLNN's silent fallback to ND under plain `empty_like`). Once a layer finishes transferring, the main thread copies those native NZ buffers on-device into the live weight workspace between steps and refreshes the routing table—**ready for Fused MoE / MegaMoE kernels with zero format casts**.
* **Group-wide consensus & `NzCastSpec` fallback**: At startup, all EP ranks negotiate HIXL availability (supporting both the official `hixl` Python package and a built-in `ctypes` binding). If any rank lacks a matching binding, the group cleanly falls back to `torch_gloo` and clamps unset STAIR migration limits to avoid staging storms, while carrying a unified **`NzCastSpec`** recipe on weight views so parameterized NZ C0 variants (such as W4A8 MXFP4 on A5) can still be reconstructed accurately on device.

### 3. ACL Graph Safety & Gating + EPLB Operator Fusion

High-throughput serving on Ascend relies heavily on **ACL Graph (static graph capture and replay)**. To keep EPLB overhead minimal on the hot path, the data plane introduces two targeted optimizations:

* **Fixed-shape periodic routing table (no graph recapture, no `.item()`)**: Instead of random replica sampling, each layer uses a fixed-shape `[1024, E]` deterministic device table. On commit, contents are updated in place via `copy_(non_blocking=True)`, preserving tensor identity and device addresses so **ACL Graph replay stays valid with zero host syncs**.
* **Fused Gating + EPLB mapping operator**: Softmax and renormalized Sigmoid gating (both grouped and ungrouped) are fused directly with the logical-to-physical expert table lookup, eliminating a standalone mapping kernel launch. Non-fused paths use atomic-free Triton kernels pre-compiled via startup JIT warmup. On Atlas A3 (CANN 9.2.0, median of 25 NPU Graph replays across 1–8,192 rows, see [PR #22911](https://github.com/vllm-project/vllm-ascend/pull/22911)), operator fusion cuts latency by **37.0%–80.7%**:

![Atlas A3 operator latency comparison: unfused vs fused gating and EPLB mapping](/assets/figures/vllm-ascend-eplb/fig4_a3_fusion_benchmark.png)

### 4. Broad Quantization & Cross-Generation Hardware Coverage

Thanks to quantization-owned weight views and format-preserving transfers, EPLB supports mainstream weight formats across Ascend generations (unsupported formats such as block-wise FP8 and W4A16 fail fast at startup rather than silently misbehaving):

| Weight Format | Status | Storage & Transfer Behavior | Hardware |
| :--- | :---: | :--- | :--- |
| **BF16 / FP16** | Supported | Moves unquantized weights and biases directly | A2 / A3 / A5 |
| **W8A8 / W8A8 Dynamic** | Supported | Persistent per-expert weights (NZ-aware) and scales (NPU regression-tested) | A2 / A3 / A5 |
| **W4A8** | Supported | Persistent per-expert weights (NZ-aware), scales, and scale biases | A2 / A3 / A5 |
| **W4A4 / W8A8 MXFP** | Supported | Moves native ND expert tensors directly | A5 |
| **W4A8 MXFP** | Supported | Moves per-expert `FRACTAL_NZ` weight lists (with `NzCastSpec`); scales stay ND | A5 |

> [!NOTE]
> Redundant experts are not supported on A2 (`num_redundant_experts` must remain `0`); A3 and A5 support redundant experts.

### 5. From Ceiling Profiling to Zero-Overhead Static Deployment

![Three-step production workflow: measure ceiling, calibrate and export, static zero-overhead serving](/assets/figures/vllm-ascend-eplb/fig5_dynamic_to_static.png)

Two additional operational features round out production deployments:

* **Phase-filtered load collection for colocated PD (`load_collection_phase`)**: Built specifically for **colocated Prefill/Decode** deployments where prefill and decode traffic have different expert hotness patterns. Operators can collect only `prefill` (to target TTFT), `decode` (to target TPOT), or `all` batches (disaggregated PD clusters already separate roles by node and do not need this option).
* **Built-in observability (`ms_metrics`)**: When balancedness logging is enabled, `ms_metrics` reuses the already-reduced load statistics to report `avg_tokens`, `max_tokens`, and `balancedness` without extra collectives, while tracking per-layer HIXL migrated experts, transfer requests, and byte volumes.

## 3. End-to-End Benchmark Results

On a single **8× A5** node (CANN 9.3.0), we benchmarked **DeepSeek-V4.1-Flash (MXFP quantization + 5-token MTP speculative decoding)** in a **DP8 / TP1 / EP8 colocated PD** setup (`FULL_DECODE_ONLY` ACL Graph) using AISBench (16K input / 1K output, `ignore_eos`, 64 fixed concurrency, 256/256 requests succeeded). We compared the baseline (EPLB disabled) against asynchronous EPLB (`policy=stair`, `communicator=hixl`, `num_redundant_experts=8`, `window_size=300`, `step_interval=500`):

![8x A5 end-to-end benchmark results comparing baseline and EPLB-HIXL](/assets/figures/vllm-ascend-eplb/fig6_e2e_a5_benchmark.png)

* **+7.5% higher throughput**: Even on a compact single-node EP8 cluster, total throughput (`9,784.3 → 10,514.6 tok/s`) and output throughput (`562.5 → 604.5 tok/s`) both rose by **7.5%**, cutting total run time for 256 requests from `466.0 s` to `433.7 s` (**−6.9%**).
* **Lower mean and tail latency**: Mean TPOT dropped from `105.6 ms` to **`97.3 ms` (−7.9%)**, mean E2EL dropped from `113.4 s` to `104.7 s` (**−7.7%**), and TTFT P90 fell from `14.15 s` to `13.05 s` (**−7.8%**) — showing that live EPLB improved rather than penalized prefill responsiveness.
* **Zero visible stalls across 11 live migrations**: The background worker completed **11 committed rearrangement cycles** (after 5 warmup cycles prior to measurement), yet **ITL P99 fell from `726.3 ms` to `603.1 ms` (−17.0%)**, confirming that HIXL one-sided reads and async layer commits keep foreground decoding smooth.

## Summary

EPLB in vLLM Ascend brings together covariance-aware scheduling (STAIR), one-sided NPU transfers (HIXL), graph-safe fused routing kernels, format-preserving `FRACTAL_NZ` movement, and a dynamic-to-static production workflow tailored for Ascend hardware.

To try it on your own cluster or review all configuration options, check out the [vLLM Ascend EPLB User Guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html), and feel free to open issues or share feedback in the [vLLM Ascend repository](https://github.com/vllm-project/vllm-ascend).
