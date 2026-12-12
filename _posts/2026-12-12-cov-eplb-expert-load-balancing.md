---
layout: post
title: "Cov-EPLB: Covariance-Aware Expert Load Balancing for MoE Serving in vLLM"
author: "Ziqi Yin, Bowen Wang, Jiachen Shi, Bin Cui"
summary: "Cov-EPLB targets the 70–76% of MoE EP load variance from 2nd-order expert co-activation via two composable techniques: zero-data load-time dispersion (#73053) and online covariance-aware dynamic swapping (#73582)."
image: /assets/figures/2026-12-12-cov-eplb/fig6-e2e-prefill-comparison.png
social_image: /assets/figures/2026-12-12-cov-eplb/fig6-e2e-prefill-comparison.png
math: true
tags:
  - moe
  - performance
  - large-scale-serving
  - eplb
  - kernels
---

**TL;DR:** Under Expert Parallelism (EP), **70%–76%** of MoE load imbalance is **2nd-order**: co-activated experts placed on the same rank surge together, so one rank runs hot on one chunk and a different rank on the next, even when every rank's long-term average load is balanced. Standard 1st-order EPLB only balances those averages and misses this entirely. **Cov-EPLB** fills this gap at **zero extra HBM** with two composable techniques:

* **Load-time dispersion ([PR #73053](https://github.com/vllm-project/vllm/pull/73053)):** disperses co-activated experts once from checkpoint weights alone—zero warmup data, zero runtime overhead.
* **Online covariance-aware swapping ([PR #73582](https://github.com/vllm-project/vllm/pull/73582)):** adapts to live traffic shifts off with zero serving stalls.

On 8×B200, they win **12/12** prefill and pure-decode benchmarks with zero regressions, boosting prefill throughput by up to **+5.39%** on average (up to **+7.38%** on `C1`, reaching near-oracle performance) and pure-decode throughput by up to **+1.45%**, without a single extra replica slot.

## The hidden 70%: why 1st-order EP balancing stalls

By default, vLLM's `linear` EP placement assigns each rank $r$  a contiguous block of expert IDs, $[rE/R, (r+1)E/R)$. Because all EP ranks synchronize at every layer's Dispatch and Combine, forward-pass latency is determined not by the average rank load, but by the maximum. Whenever co-activated experts fall into the same ranks, their host GPU becomes the Grouped-GEMM straggler while every other GPU waits.

To quantify where that imbalance comes from, let $L_r(t)$ be rank $r$'s relative load at step $t$ (normalized so the cross-rank mean is $1.0$), and let $\bar{L}_r$ be its long-term average over steps. By the law of total variance, total cross-rank load variance decomposes into two non-overlapping terms summing to 100%:

$$
\underbrace{\mathbb{E}_t\big[\mathrm{Var}_r(L_r(t))\big]}_{\text{Total imbalance (100}\%\text{)}}
\;=\;
\underbrace{\mathrm{Var}_r(\bar{L}_r)}_{\text{Mean skew (1st-order)}}
\;+\;
\underbrace{\mathbb{E}_t\big[\mathrm{Var}_r(L_r(t) - \bar{L}_r)\big]}_{\text{Per-step fluctuation (2nd-order)}}
$$

* **1st-order mean skew** ($\mathrm{Var}_r(\bar{L}_r)$): some ranks permanently hold hotter experts than others. This is the *only* term existing 1st-order EPLB (`DefaultEplbPolicy`) optimizes.
* **2nd-order per-step fluctuation** ($\mathbb{E}_t[\mathrm{Var}_r(L_r(t) - \bar{L}_r)]$): on any single step, co-activated experts on the same rank surge together or go idle together. Even if different ranks spike on different domains so their long-term averages $\bar{L}_r$ look completely flat, every individual step still pays a straggler tax.

We measured this on real 16M-token prefill traces spanning three workloads: `C1` (PG-19 64K single-domain long context), `C2` (LongBench multi-task mix), and `C3` (ProdGateway abrupt domain shifts), across **Inkling-FP8** (`63L, TP=8, E=256`) and **DeepSeek-V4.1-Flash** (`40L, DP=8, E=384`).

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig1-variance-decomposition.svg" width="100%">
<br>
<em>Figure 1: (a) Decomposition of cross-rank load variance on real C1/C2/C3 prefill traces: over 70% is 2nd-order step-to-step fluctuation. (b) Real-trace prefill max/mean rank load (<code>avg_hm</code>, 10-seed mean): random shuffling leaves skew intact, whereas zero-data semantic dispersion reduces it by 4.6%–8.6%.</em>
</p>

Four empirical findings motivate Cov-EPLB:

1. **Severe standing straggler skew under `linear` EP.** Mean per-step max/mean rank load (`avg_hm`, `1.00×` = ideal) hits **`1.811×`** (p95 layer `2.066×`, worst `2.355×`) on Inkling-FP8 and **`1.405×–1.422×`** (worst `1.646×–1.714×`) on DeepSeek-V4.1-Flash.
2. **70%–76% of imbalance is 2nd-order fluctuation.** Variance splits as `0.2088 = 0.0506 (24.2%) + 0.1583 (75.8%)` on Inkling-FP8 and `0.0605 = 0.0181 (29.9%) + 0.0424 (70.1%)` on DeepSeek-V4.1-Flash. Even a perfect 1st-order mean balancer leaves more than **70%** of cross-rank variance untouched.
3. **Random shuffling does not fix it (`RandomPerm` ≈ 0% gain).** Over 10 seeds, random expert permutation degrades DeepSeek-V4.1-Flash (`+1.28%` on layers `0–19`, `+0.08%` on `20–39`) and saves only `-1.66%` on Inkling-FP8. Real speedup requires dispersing **semantically co-activated** experts.
4. **1st-order runtime EPLB struggles at `kK=0`.** Beyond missing 2nd-order co-activation, `DefaultEplbPolicy` counts raw tokens rather than Grouped-GEMM tile work (treating a 16-token expert as 16× heavier than a 1-token expert even though both load full FFN weights from HBM in memory-bound decode), rebuilds placements from scratch every window (moving `~261%` of weights), and triggers main-stream stalls via synchronous stats and dynamic host-memory allocations.

Cov-EPLB ([vLLM PR #71797](https://github.com/vllm-project/vllm/pull/71797)) attacks this problem at two distinct timescales, both strictly with zero extra HBM:

* **Technique 1 ([PR #73053](https://github.com/vllm-project/vllm/pull/73053))** eliminates structural co-activation baked into `gate.weight` **once at model load time**, with zero warmup data and zero serving overhead.
* **Technique 2 ([PR #73582](https://github.com/vllm-project/vllm/pull/73582))** tracks live, shifting traffic co-activation **online during serving** via off-stream CPU-Gloo tile-cost Gram matrices, warm-started 2-opt swaps, and zero-stall execution.

Each technique works independently, and they stack cleanly: Technique 1 provides an optimal dispersed cold start at step zero, and Technique 2 warm-starts directly from it to follow live domain shifts.

---

## Technique 1: Load-time EP dispersion

At model load time, we have no input tokens $x$ and no serving traces, only each MoE layer's router weight matrix $W_l \in \mathbb{R}^{E \times H}$ ($$l \in \{0, \dots, L-1\}$$). From these weights alone, we predict expert co-activation and balance load across EP ranks (~3.5–4.5 s total, including safetensors I/O).

### Step 1: Recover per-layer correlations via the shared cross-layer routing subspace

For each MoE layer $l$, we extract the $E$ routed expert rows, subtract the cross-expert mean, and normalize the resulting matrix to a common Frobenius scale:

$$
\tilde{W}_l = W_l - \frac{1}{E}\mathbf{1}\mathbf{1}^\top W_l, \qquad
U_l = \frac{\sqrt{H}}{\|\tilde{W}_l\|_F}\,\tilde{W}_l
$$

* **Why center across experts?** Because `Top-k` and `Softmax` are shift-invariant, adding any constant offset to all experts' logits leaves routing unchanged. Centering strips the shared bias direction without altering routing, and uncovers **negative correlations** between mutually exclusive experts that would otherwise hide behind a common positive offset.
* **Why normalize by $$\sqrt{H}/\|\tilde{W}_l\|_F$$?** Normalization sets $$\mathrm{tr}(U_l^\top U_l) = \|U_l\|_F^2 = H$$ (unit average eigenvalue per hidden dimension), ensuring every layer contributes equally regardless of checkpoint weight scale.

For a token hidden state $x \in \mathbb{R}^H$ with covariance $\Sigma_x = \mathrm{Cov}(x)$, experts $i$ and $j$ receive relative scores $s_i(x) = u_{l,i}^\top x$ and $s_j(x) = u_{l,j}^\top x$, whose true score covariance is:

$$
\mathrm{Cov}_x(s_i, s_j)
\;=\; u_{l,i}^\top\,\Sigma_x\,u_{l,j}
\quad\Longleftrightarrow\quad
G_l^{\text{true}} = U_l\,\Sigma_x\,U_l^\top
$$

Without input tokens, naively setting $\Sigma_x = I$ reduces $G_l^{\text{true}}$ to single-layer dot products $U_l U_l^\top$, weighting all $H$ dimensions equally. However, Transformer hidden states concentrate routing semantics into a **low-dimensional subspace** of a few dozen directions, while the remaining thousands of dimensions carry attention, positional, or other residual features unrelated to expert routing ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html); [Chi et al., NeurIPS 2022](https://arxiv.org/abs/2204.09179)). As a result, raw dot products across the full hidden space obscure true expert similarity beneath thousands of irrelevant directions.

Because every MoE layer reads from the **same residual stream**, shared semantic routing directions recur across layers $k = 0, \dots, L-1$, whereas layer-local noise directions are largely independent. Averaging $U_k^\top U_k \in \mathbb{R}^{H \times H}$ across all $L$ layers concentrates spectral energy on the shared routing subspace while spreading layer-local noise thinly across all $H$ dimensions, yielding a **data-free spectral proxy** $\Sigma_{\text{route}}$ for the routing-relevant structure of $\Sigma_x$:

$$
\Sigma_{\text{route}} = \frac{1}{L}\sum_{k=0}^{L-1} U_k^\top U_k, \qquad
G_l = U_l \, \Sigma_{\text{route}} \, U_l^\top, \qquad
\rho_{l,ij} = \frac{G_{l,ij}}{\sqrt{G_{l,ii}\, G_{l,jj}}} \in [-1, 1]
$$

Weighting pairwise inner products through $\Sigma_{\text{route}}$ emphasizes the shared routing subspace, and normalizing by the diagonal yields a scale-invariant, symmetric, positive semidefinite correlation matrix $R_l$ with entries $\rho_{l,ij} \in [-1, 1]$.

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig2-routing-spectrum.svg" width="80%">
<br>
<em>Figure 2: Top-64 eigenvalue spectrum of $\Sigma_{\text{route}}$ computed purely from checkpoint <code>gate.weight</code>. Leading directions tower 54.9× (Inkling-FP8, 64L) to 82.1× (DeepSeek-V4.1-Flash, 40L) above the bulk noise-floor median (≈ 0.50).</em>
</p>

On real production traces, replacing isotropic $U_l U_l^\top$ with $U_l \Sigma_{\text{route}} U_l^\top$ boosts Pearson correlation with empirical expert co-activation by **`+12.0%`** on Inkling-FP8 and **`+15.6%`** on DeepSeek-V4.1-Flash, with zero tokens ever run through the model.

### Step 2: Variance minimization 

Define expert $i$'s unit routing direction in the shared subspace as $$\hat{z}_{l,i} = \Sigma_{\text{route}}^{1/2} u_{l,i} / \|\Sigma_{\text{route}}^{1/2} u_{l,i}\|_2$$, so that $$\rho_{l,ij} = \hat{z}_{l,i}^\top \hat{z}_{l,j}$$. Each layer partitions its $E$ experts evenly across the $R$ EP ranks (strictly $E/R$ experts per rank, no redundant slots, `kK=0`) to minimize total intra-rank routing variance:

$$
\min_{\substack{\pi:\,\{0,\dots,E-1\}\to\{0,\dots,R-1\} \\ |\pi^{-1}(r)| = E/R}}
\sum_{r=0}^{R-1} \sum_{i,j:\,\pi(i)=\pi(j)=r} \rho_{l,ij}
\;=\;
\min_{\pi} \sum_{r=0}^{R-1} \left\| \sum_{i:\,\pi(i)=r} \hat{z}_{l,i} \right\|_2^2
$$

Geometrically, this objective pushes the sum of expert vectors on each rank toward zero. Experts that tend to fire together ($\rho_{l,ij} > 0$) add constructively and lengthen a rank's vector sum, so the solver **splits them across different ranks**. Mutually exclusive experts ($\rho_{l,ij} < 0$) cancel each other out, so the solver **pairs them on the same rank** to smooth load spikes.

At model load time, EP ranks solve these per-layer partitions in parallel via greedy assignment followed by pairwise swap refinement (`3.54–4.53 s` total, or `0.7%–1.5%` of startup), then synchronously reorder each layer's router and expert FFN weights by the same permutation matrix $P$:

$$
W_{\text{gate}} \leftarrow P W_{\text{gate}}, \qquad
b_{\text{gate}} \leftarrow P b_{\text{gate}}, \qquad
\text{FFN}_{\text{experts}} \leftarrow P\,\text{FFN}_{\text{experts}}
$$

Because this purely relabels internal expert IDs $0 \dots E-1$, MoE outputs are **mathematically equivalent** to the unpermuted model, with **0 extra HBM**, **0 runtime remapping**, and **0 serving overhead** (see [PR #73053](https://github.com/vllm-project/vllm/pull/73053) for loader integration details).

---

## Technique 2: Online Covariance-aware Dynamic Expert Swapping

Even with Technique 1's load-time placement, live serving traffic shifts across domains and creates new groups of co-activated experts. Technique 2 addresses this online without GPU stalls.

### Step 1: Tile-cost co-activation Gram matrix on CPU

Rather than counting raw tokens, we map each active expert's token count $c_{t,l,e}$ to its Grouped-GEMM tile cost using the kernel's automatically inferred M-tile size $B_M$ (`16` for MegaMoE, `128` for FP8 block-quantized DeepGEMM, fallback `32`):

$$
\phi(c) =
\begin{cases}
1 + \lceil c / B_M \rceil, & c > 0 \\
0, & c = 0
\end{cases}
$$

Here, `1` captures the fixed HBM weight read paid by every active expert, and $\lceil c / B_M \rceil$ counts the executed M-tiles. At each active step $t$ with total layer work $T_t = \sum_e \phi(c_{t,l,e}) > 0$, normalizing by the ideal per-rank average $T_t / R$ gives the relative load vector $R\,\phi(c_{t,l}) / T_t$. Weighting each step's outer product by its share of total work $w_t = T_t / \sum_{t'} T_{t'}$ prioritizes busy steps and down-weights tiny tail steps, yielding the second-moment co-activation Gram matrix:

$$
G_l
\;=\; \sum_{t:\, T_t > 0} \frac{T_t}{\sum_{t'} T_{t'}} \left(R\frac{\phi(c_{t,l})}{T_t}\right)\left(R\frac{\phi(c_{t,l})}{T_t}\right)^\top
\;=\; \frac{R^2}{\sum_{t'} T_{t'}} \sum_{t:\, T_t > 0} \frac{\phi(c_{t,l})\,\phi(c_{t,l})^\top}{T_t}
$$

For any balanced assignment $\pi : \{0, \dots, E-1\} \to \{0, \dots, R-1\}$, this directly gives the exact work-weighted cross-rank load variance:

$$
V_l(\pi) \;=\; \frac{1}{R} \sum_{r=0}^{R-1} \sum_{i,j:\,\pi(i)=\pi(j)=r} G_{l,ij} \;-\; 1
$$

To keep serving completely unblocked, the main GPU stream only snapshots the lightweight load window (~10 µs) at each rebalance boundary and immediately resumes inference. A background worker copies the snapshot to pinned host memory, aggregates the logical load window across ranks on CPU over Gloo, and computes $G_l$ locally on CPU—keeping both GPU compute contention and NCCL deadlock risk at **zero**.

### Step 2: Warm-started pairwise swaps with parameter-free stop gates

Starting from the current expert layout (including Technique 1's load-time layout when enabled), each layer greedily applies the steepest variance-reducing pairwise expert swap across ranks. To avoid chasing noise or churning weights for negligible gains, stopping is governed purely by the number of active window steps $N$, with **zero tuning hyperparameters**:

$$
\Delta V_{\text{swap}} \;\ge\; \frac{2}{E\sqrt{N}},
\qquad
\frac{V_{\text{old}} - V_{\text{new}}}{V_{\text{old}}} \;\ge\; \frac{1}{\sqrt{N}}
$$

* **Per-swap noise threshold ($2 / (E\sqrt{N})$):** Stops pairwise swaps once further gains fall within window sampling noise.
* **Per-layer skip gate ($1 / \sqrt{N}$):** Skips migrating a layer entirely if its total relative variance reduction is below $1 / \sqrt{N}$, preserving the existing layout with zero weight transfers.

## Evaluation

### 1. Datasets

All benchmarks run on dedicated 8×B200 GPUs in PD-disaggregated mode with `num_redundant_experts=0` (zero extra HBM) on **Inkling-FP8** (63 MoE layers, `E=256`, `TP=8` Prefill / `DEP=8` Decode) and **DeepSeek-V4.1-Flash** (40 MoE layers, `E=384`, `DP=8`).

| Mode | Suite | Construction | Prompt Length | Output |
| :--- | :---: | :--- | :---: | :---: |
| **Prefill** | **`C1`** | Single-domain books (`256` reqs / `16M` tok on DSv4.1; `32` reqs / `2M` tok on Inkling) | `64K` | `1` tok |
| **Prefill** | **`C2`** | 7-domain mix (`book`, `code`, `dialogue`, `icl`, `multi_qa`, `single_qa`, `struct`) | `32K–128K` | `1` tok |
| **Prefill** | **`C3`** | 8-domain traffic with live domain shifts (adding `chat`, `math`) | `2K–128K` | `1` tok |
| **Decode** | **`D1`** | `144` reqs (`3 waves × B=48`), single-domain books, Native MTP `K=3` | `16K` | `1024` tok |
| **Decode** | **`D2`** | `192` reqs (`3 waves × B=64`), 7-domain natural mix, Native MTP `K=3` | `8K–16K` | `1024` tok |
| **Decode** | **`D3`** | `256` reqs (`4 waves × B=64`), 8-domain wave-to-wave shifts, Native MTP `K=3` | `2K–24.5K` | `1024` tok |

---

### 2. Disaggregated Prefill (`num_redundant_experts=0`)

**Inkling-FP8 (`TP=8`, `W=256, S=256`, 4 reps):**

| Configuration (`kK=0`) | C1 | C2 | C3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP | 41.003 s | 42.399 s | 41.613 s | 41.672 s | `1.000×` (`0.00%`) |
| **PR #1 (`#73053`)** | 39.896 s | 41.460 s | 40.959 s | 40.772 s | **`1.022×` (`+2.21%`)** |
| PR #1 + `DefaultEPLB` | 38.904 s | 41.380 s | 41.140 s | 40.474 s | `1.030×` (`+2.96%`) |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **38.185 s** | **40.210 s** | **40.225 s** | **39.540 s** | **`1.054×` (`+5.39%`)** |
| *0-Imbalance Oracle* | *38.180 s* | *39.130 s* | *39.782 s* | *39.031 s* | *`1.068×` (`+6.77%`)* |

**DeepSeek-V4.1-Flash (`DP=8`, 3 reps):**

| Configuration (`kK=0`) | C1 | C2 | C3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP | 29.375 s | 30.376 s | 32.199 s | 30.650 s | `1.000×` (`0.00%`) |
| **PR #1 (`#73053`)** | 28.696 s | 29.878 s | 31.916 s | 30.163 s | **`1.016×` (`+1.61%`)** |
| PR #1 + `DefaultEPLB` (`W=256, S=256`) | 27.655 s | 30.603 s | 32.384 s | 30.214 s | `1.014×` (`+1.44%`) |
| **PR #1 + PR #2 (`#73053 + #73582`, `W=256, S=128`)** | **27.549 s** | **29.808 s** | **31.565 s** | **29.641 s** | **`1.034×` (`+3.40%`)** |
| *0-Imbalance Oracle* | *26.882 s* | *29.339 s* | *30.756 s* | *28.992 s* | *`1.057×` (`+5.72%`)* |

---

### 3. Pure Decode with Native MTP `K=3` (`num_redundant_experts=0`)

**DeepSeek-V4.1-Flash (`DP=8`, `W=512, S=2048`, warm decode step):**

| Configuration (`kK=0`) | D1 | D2 | D3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP + MTP `K=3` | 10.176 ms | 11.199 ms | 11.239 ms | 10.871 ms | `1.000×` (`0.00%`) |
| **PR #1 (`#73053`)** | 10.070 ms | 11.170 ms | 11.227 ms | 10.822 ms | **`1.005×` (`+0.45%`)** |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **10.022 ms** | **11.182 ms** | **11.204 ms** | **10.802 ms** | **`1.006×` (`+0.64%`)** |

**Inkling-FP8 (`DEP=8`, `W=512, S=2048`, warm decode step):**

| Configuration (`kK=0`) | D1 | D2 | D3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP + MTP `K=3` | 33.326 ms | 37.408 ms | 38.170 ms | 36.301 ms | `1.000×` (`0.00%`) |
| **PR #1 (`#73053`)** | 32.817 ms | 37.203 ms | 37.847 ms | 35.956 ms | **`1.010×` (`+0.96%`)** |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **32.471 ms** | **37.076 ms** | **37.802 ms** | **35.783 ms** | **`1.014×` (`+1.45%`)** |