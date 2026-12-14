---
layout: post
title: "Cov-EPLB: Covariance-Aware Expert Load Balancing for MoE Serving in vLLM"
author: "Ziqi Yin, Bowen Wang, Jiachen Shi, Bin Cui"
summary: "On our prefill traces, step-to-step fluctuations account for 70%–76% of cross-rank load variance. Cov-EPLB addresses this with zero-data load-time dispersion (#73053) and online covariance-aware swapping (#73582)."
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

**TL;DR:** Under Expert Parallelism (EP), the majority of cross-rank MoE load variance stems from **second-order** step-to-step fluctuations rather than first-order mean skew. For example, co-activated experts placed on the same rank surge together, so one rank runs hot on one chunk and another on the next, even when every rank's long-term average load is balanced. Cov-EPLB directly targets these **second-order** fluctuations through two complementary techniques that require no extra expert replicas.

- **Load-time dispersion** ([PR #73053](https://github.com/vllm-project/vllm/pull/73053)): spreads co-activated experts across ranks based on checkpoint weights alone, with no warmup data and zero serving overhead.
- **Online covariance-aware swapping** ([PR #73582](https://github.com/vllm-project/vllm/pull/73582)): dynamically rebalances co-activated experts as incoming traffic shifts, using asynchronous migration with no extra HBM.

On 8×B200, combining the two techniques reduced prefill time relative to Static EP in **6/6 prefill benchmarks** (two models × three workloads). Across the three workloads, prefill throughput increased by **5.39%** on Inkling-FP8 and **3.40%** on DeepSeek-V4.1-Flash. On `C1` dataset with Inkling-FP8, the gain reached **7.38%**, achieving near oracle performance.

## Motivation

In vLLM's default `linear` placement, each expert parallel (EP) rank owns a contiguous block of experts. When a prefill chunk activates several experts on the same rank, that rank can take much longer to finish its work. The other ranks then wait for it at the MoE combine step.

To mitigate this skew, [vLLM](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb) and [SGLang](https://docs.sglang.io/docs/advanced_features/expert_parallelism#workload-balancer) support [expert parallel load balancing (EPLB)](https://github.com/deepseek-ai/EPLB). A conventional EPLB policy tracks token counts per expert over a window of steps and periodically moves experts between ranks. If spare slots are available, it can also replicate hot experts. But two experts can have identical totals whether they peak together or take turns. A policy that sees only those totals cannot tell the difference.

[Figure 1 (PDF)](https://github.com/Heisenberg-Yin/vllm-project.github.io/blob/12a9c35effe44372d701deebde47243a6c9d115d/assets/figures/2026-12-12-cov-eplb/fig_motivation.pdf) shows what this means for **Layer 22 of Inkling-2**. Across 64 prefill chunks, the eight ranks' mean loads range from **0.89× to 1.06×** the ideal load. Rank 7 is busy early in the window while rank 0 is lightly loaded. Later, their roles reverse. Their averages look almost identical at 1.06× and 1.02×, respectively.

For each chunk, we divide the busiest rank's load by the mean load across all eight ranks. This ratio averages **1.79×** and peaks at **2.21×**. Averaging over the window hides the straggler because a different rank can be busiest on each chunk.

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig_motivation.png" alt="Rank 7 carries a heavy load early in the window and rank 0 carries a heavy load near the end, even though both average close to 1×." width="100%">
<br>
<em>Figure 1. Relative load across eight EP ranks in Layer 22 of Inkling-2. Each column shows one prefill chunk, with darker red indicating heavier load. The bars on the right show each rank's mean over all 64 chunks. The dashed line marks ideal balance (1×).</em>
</p>

### How much imbalance do window averages hide?

Let $L_r(t)$ be the load on rank $r$ at step $t$, normalized by the mean across ranks at that step. Let $\bar{L}_r$ be the average of $L_r(t)$ over the window. We can split the average cross-rank variance into two terms.

$$
\underbrace{\mathbb{E}_t\big[\mathrm{Var}_r(L_r(t))\big]}_{\text{Total imbalance (100}\%\text{)}}
\;=\;
\underbrace{\mathrm{Var}_r(\bar{L}_r)}_{\text{Mean skew (1st-order)}}
\;+\;
\underbrace{\mathbb{E}_t\big[\mathrm{Var}_r(L_r(t) - \bar{L}_r)\big]}_{\text{Per-step fluctuation (2nd-order)}}
$$

* **Mean skew** measures how much the ranks differ in their average loads, as shown by the bars on the right of Figure 1.
* **Step-to-step fluctuation** measures how far each rank moves away from its own average. When experts on a rank tend to activate together, their loads rise and fall together, increasing this second term.

We measured both terms on 16M-token prefill traces from `C1` (PG-19 64K single-domain long context), `C2` (LongBench multi-task mix), and `C3` (ProdGateway abrupt domain shifts). We evaluated **Inkling-FP8** (`63L, TP=8, E=256`) and **DeepSeek-V4.1-Flash** (`40L, DP=8, E=384`).

Under `linear` placement, **step-to-step fluctuations accounted for 70%–76% of the variance** across the two models.

| Model | Total variance | Mean skew | Step-to-step fluctuation |
| --- | ---: | ---: | ---: |
| Inkling-FP8 | 0.2088 | 0.0506 (24.2%) | 0.1583 (75.8%) |
| DeepSeek-V4.1-Flash | 0.0605 | 0.0181 (29.9%) | 0.0424 (70.1%) |

Values are rounded independently. Moving experts can change both terms, so these percentages describe the measured placement.

The average per-step max/mean load ratio (`avg_hm`, where `1.00×` is ideal) reached **`1.811×`** (p95 layer `2.066×`, worst `2.355×`) on Inkling-FP8 and **`1.405×–1.422×`** (worst `1.646×–1.714×`) on DeepSeek-V4.1-Flash.

Would shuffling the experts help? Averaged over 10 seeds, `RandomPerm` reduced `avg_hm` by just **1.66%** on Inkling-FP8 and increased it by **1.28%** on DeepSeek-V4.1-Flash layers `0–19` and **0.08%** on layers `20–39`. Random placement can still put experts that peak together on the same rank.

There is a second challenge. `DefaultEplbPolicy` counts tokens per expert, while Grouped-GEMM processes tokens in tiles. Two experts with different token counts can require the same number of M-tiles.

[Cov-EPLB](https://github.com/vllm-project/vllm/pull/71797) uses co-activation to decide which experts to place apart. [Technique 1](https://github.com/vllm-project/vllm/pull/73053) estimates co-activation from router weights at load time. [Technique 2](https://github.com/vllm-project/vllm/pull/73582) tracks how experts' tile costs vary together during serving and swaps experts as the workload changes. The two techniques can run independently or together without extra expert replicas.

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

## Prefill evaluation

### 1. Datasets

We benchmarked disaggregated prefill on eight dedicated B200 GPUs with `num_redundant_experts=0`. We ran each workload on **Inkling-FP8** (63 MoE layers, `E=256`, `TP=8`) and **DeepSeek-V4.1-Flash** (40 MoE layers, `E=384`, `DP=8`), requesting one output token per prompt.

| Suite | Construction | Prompt Length |
| :---: | :--- | :---: |
| **`C1`** | Single-domain books (`256` reqs / `16M` tok on DSv4.1, `32` reqs / `2M` tok on Inkling) | `64K` |
| **`C2`** | 7-domain mix (`book`, `code`, `dialogue`, `icl`, `multi_qa`, `single_qa`, `struct`) | `32K–128K` |
| **`C3`** | Shifting traffic mix that adds `chat` and `math` to the long-context workloads | `2K–128K` |

---

### 2. Disaggregated prefill results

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
