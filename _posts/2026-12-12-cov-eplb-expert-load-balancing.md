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

On 8 NVIDIA B200 GPUs, combining both techniques improves disaggregated prefill throughput over Static EP by **5.04%** on Inkling-FP8 and **3.29%** on DeepSeek-V4.1-Flash across the three workloads, and improves high-concurrency pure-decode throughput (`B=512`/`768`, Native MTP `K=3`) by **1.07%** on Inkling-FP8 and **2.29%** on DeepSeek-V4.1-Flash.

## Motivation

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig_motivation.png" alt="Rank 7 carries a heavy load early in the window and rank 0 carries a heavy load near the end, even though both average close to 1×." width="100%">
<br>
<em>Figure 1. Relative load across eight EP ranks in Layer 22 of Inkling-2. Each column shows one prefill chunk, with darker red indicating heavier load. The bars on the right show each rank's mean load over all 64 chunks, and the dashed line marks ideal balance (1x).</em>
</p>

In vLLM's default `linear` placement, each expert-parallel (EP) rank owns a contiguous block of experts. When a prefill chunk activates several experts on the same rank, that rank takes much longer to finish, forcing all other ranks to wait at the MoE combine step.

To mitigate this skew, [vLLM](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb) and [SGLang](https://docs.sglang.io/docs/advanced_features/expert_parallelism#workload-balancer) support [expert-parallel load balancing (EPLB)](https://github.com/deepseek-ai/EPLB). A conventional EPLB policy tracks each expert's mean token count over a window of steps, periodically migrating experts across ranks and replicating hot ones when spare slots are available. However, balancing mean loads does not eliminate per-step spikes. Experts with similar window means may still spike on different steps, letting ranks take turns running hot while appearing balanced over the window.

Figure 1 illustrates this effect on **Layer 22 of Inkling-2**. Across 64 prefill chunks, the mean loads of the eight ranks range from **0.89x to 1.06x** of the ideal load. However, early in the window, rank 7 runs hot while rank 0 stays lightly loaded; later, their roles reverse, leaving them with nearly balanced averages of 1.06x and 1.02x, respectively. Yet for each chunk, dividing the busiest rank's load by the eight-rank mean yields a straggler ratio averaging **1.79x** and peaking at **2.21x**. Windowed averages hide these stragglers because the busiest rank shifts from chunk to chunk.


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

We measured both terms on 16M-token prefill traces from `C1` (PG-19 64K single-domain long context), `C2` (LongBench multi-task mix), and `C3` (ProdGateway mixed gateway traffic). We evaluated **Inkling-FP8** (`63L, TP=8, E=256`) and **DeepSeek-V4.1-Flash** (`40L, DP=8, E=384`).

Under `linear` placement, **step-to-step fluctuations accounted for 70%–76% of the variance** across the two models.

| Model | Total variance | Mean skew | Step-to-step fluctuation |
| --- | ---: | ---: | ---: |
| Inkling-FP8 | 0.2088 | 0.0506 (24.2%) | 0.1583 (75.8%) |
| DeepSeek-V4.1-Flash | 0.0605 | 0.0181 (29.9%) | 0.0424 (70.1%) |

The average per-step max/mean load ratio (`avg_hm`, where `1.00×` is ideal) reached **`1.811×`** (p95 layer `2.066×`, worst `2.355×`) on Inkling-FP8 and **`1.405×–1.422×`** (worst `1.646×–1.714×`) on DeepSeek-V4.1-Flash.

**Would randomly shuffling the experts help?** Averaged over 10 seeds, `RandomPerm` reduced `avg_hm` by just **1.66%** on Inkling-FP8 and increased it by **1.28%** on DeepSeek-V4.1-Flash layers `0–19` and **0.08%** on layers `20–39`. Random placement can still put experts that peak together on the same rank.

[Cov-EPLB](https://github.com/vllm-project/vllm/pull/71797) uses co-activation to decide which experts to place apart. [Technique 1](https://github.com/vllm-project/vllm/pull/73053) estimates co-activation from router weights at load time. [Technique 2](https://github.com/vllm-project/vllm/pull/73582) tracks how experts' tile costs vary together during serving and swaps experts as the workload changes. The two techniques can run independently or together without extra expert replicas.

---

## Technique 1: Load-time EP dispersion

At model load time, we have no input tokens $x$ and no serving traces, only each MoE layer's router weight matrix $W_l \in \mathbb{R}^{E \times H}$ ($l \in \{0, \dots, L-1\}$). From these weights alone, we predict expert co-activation and balance load across EP ranks (~3.5–4.5 s total, including safetensors I/O).

### Step 1: Estimate expert co-activation using cross-layer router probes

If we had real token hidden states $X \in \mathbb{R}^{M \times H}$, estimating which experts fire together in layer $l$ would be straightforward: project $X$ through layer $l$'s router, keep positive activations, and measure pairwise correlations between experts. At load time, however, we have **no input tokens**, only the checkpoint's router weights $W_0, \dots, W_{L-1} \in \mathbb{R}^{E \times H}$.

We first center each layer's router weights across experts and normalize each row to unit $\ell_2$ norm, forming $V_l \in \mathbb{R}^{E \times H}$ with rows $v_{l,i}$:

$$
\tilde{W}_l = W_l - \frac{1}{E}\mathbf{1}\mathbf{1}^\top W_l, \qquad
v_{l,i} = \frac{\tilde{w}_{l,i}}{\|\tilde{w}_{l,i}\|_2}
$$

Centering removes any shared logit offset (which leaves `Top-k` unchanged) so that mutually exclusive experts point in opposite directions rather than clustering around a common mean.

**How do we replace missing input tokens $X$?** Comparing experts with raw single-layer dot products $V_l V_l^\top = V_l I_H V_l^\top$ weights all $H$ hidden dimensions equally. This is noisy because Transformer hidden states spend most of their $H$ dimensions on non-routing features ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html); [Chi et al., NeurIPS 2022](https://arxiv.org/abs/2204.09179)). Yet every MoE layer reads from the **same residual stream**, so the semantic directions that drive routing recur across layers, while layer-local noise averages out when pooled across layers. Computing the layer-averaged router covariance from the checkpoint's `gate.weight` tensors alone,

$$
\Sigma_{\text{route}} = \frac{1}{L}\sum_{k=0}^{L-1} U_k^\top U_k,
\qquad
U_k = \frac{\sqrt{H}}{\|\tilde{W}_k\|_F}\tilde{W}_k,
$$

confirms this directly (Figure 2): $\Sigma_{\text{route}}$ is sharply low-rank, with its largest eigenvalue reaching **54.9x** (Inkling-FP8) and **82.1x** (DeepSeek-V4.1-Flash) the noise-floor median (≈ 0.50).

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig2-routing-spectrum.svg" alt="Top-64 eigenvalue spectrum of the layer-averaged router Gram matrix" width="80%">
<br>
<em>Figure 2. Top-64 eigenvalues of the layer-averaged router covariance. The largest eigenvalue reaches 54.9x the noise-floor median (≈ 0.50) for Inkling-FP8 (64 layers) and 82.1x for DeepSeek-V4.1-Flash (40 layers).</em>
</p>

This cross-layer sum gives us a direct substitute for missing tokens $X$. We stack all $L \times E$ unit-norm router rows across layers into a matrix of **synthetic probes**, $V = [V_0^\top, \dots, V_{L-1}^\top]^\top \in \mathbb{R}^{(LE) \times H}$, and feed $V$ into layer $l$'s router via $V_l V^\top$. Even without nonlinearity, taking inner products of these probe scores gives $(V_l V^\top)(V_l V^\top)^\top = V_l (V^\top V) V_l^\top$. Because $V^\top V = \sum_{k=0}^{L-1} V_k^\top V_k$ is the row-normalized counterpart of $\Sigma_{\text{route}}$, this replaces the noisy uniform metric $I_H$ in $V_l V_l^\top$ with the shared routing subspace.

Keeping $V$ in explicit probe form ($V_l V^\top$) also lets us model routing nonlinearity before taking inner products. Under `Top-k` routing, negative scores leave an expert inactive. If we correlate raw scores directly, two experts that both score negative on the same probes look positively correlated even though neither is activated. We therefore apply $\mathrm{ReLU}$ to keep only positive responses, center each expert's profile across probes, and compute the pairwise correlation $\rho_{l,ij}$:

$$
A_l = \max\!\left(0,\, V_l V^\top\right), \qquad
\tilde{A}_l = A_l - \frac{1}{LE} A_l \mathbf{1}\mathbf{1}^\top, \qquad
\rho_{l,ij} = \frac{\tilde{a}_{l,i}^\top \tilde{a}_{l,j}}{\|\tilde{a}_{l,i}\|_2\,\|\tilde{a}_{l,j}\|_2} \in [-1, 1]
$$

Against empirical co-activation matrices from real serving traces, these rectified cross-layer probes improve Pearson correlation over raw single-layer dot products ($V_l V_l^\top$) by **`+22.4%`** on Inkling-FP8 and **`+18.9%`** on DeepSeek-V4.1-Flash, with zero tokens ever run through the model.


### Step 2: Variance minimization

Define expert $i$'s unit response vector as $\hat{z}_{l,i} = \tilde{a}_{l,i} / \|\tilde{a}_{l,i}\|_2$ (the normalized $i$-th row of $\tilde{A}_l$), so that $\rho_{l,ij} = \hat{z}_{l,i}^\top \hat{z}_{l,j}$. Each layer partitions its $E$ experts evenly across the $R$ EP ranks (strictly $E/R$ experts per rank, no redundant slots) to minimize total intra-rank routing variance:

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

## Technique 2: Online covariance-aware dynamic expert swapping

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

### Step 2: Warm-started pairwise swaps with statistical and payback gates

Starting from the current expert layout (including Technique 1's load-time layout when enabled), each layer greedily applies the steepest variance-reducing pairwise expert swap across ranks. Stopping and layer admission are governed by two stateless criteria—a statistical noise floor (per-swap and per-layer) and a physical payback gate—with no history buffer or mode flags:

$$
\Delta V_{\text{swap}} \;\ge\; \frac{2}{E\sqrt{N}},
\qquad
\frac{V_{\text{old}} - V_{\text{new}}}{V_{\text{old}}} \;\ge\; \frac{1}{2\sqrt{N}},
\qquad
\hat{N}_{\text{rank}} \cdot \big(\sqrt{V_{\text{old}}} - \sqrt{V_{\text{new}}}\big) \;>\; K \cdot m_l
$$

* **Statistical noise floor ($\frac{2}{E\sqrt{N}}$ and $\frac{1}{2\sqrt{N}}$):** Stops pairwise swaps once marginal variance reduction falls within finite-window sampling noise over $N$ active steps, and rejects layers whose total relative variance drop is statistically insignificant.
* **Physical token-payback gate ($\hat{N}_{\text{rank}}\,\Delta\sigma_l > K\,m_l$):** Because $G_l$ is normalized, purely statistical gates treat compute-heavy prefill and memory-bound decode identically and ignore how many experts move. Here $\hat{N}_{\text{rank}}$ is the expected per-layer routed expert-token assignments per EP rank over the next rebalance interval $S$, $\Delta\sigma_l = \sqrt{V_{\text{old}}} - \sqrt{V_{\text{new}}}$ is the absolute reduction in cross-rank load standard deviation, $m_l$ is the number of migrated experts in layer $l$, and $K = 1500$ is the minimum straggler routed-token savings required per migrated expert to amortize its cross-rank weight transfer. In prefill, $\hat{N}_{\text{rank}}$ is large so beneficial layers pass naturally; in decode, where per-step compute is much smaller, the gate automatically skips low-gain or high-churn layers whose savings cannot amortize weight migration over the next $S$ steps.

---

## Evaluation

### 1. Datasets

We benchmarked disaggregated prefill and pure decode on eight dedicated NVIDIA B200 GPUs (`num_redundant_experts=0`, `CompilationMode.NONE`). We evaluate **Inkling-FP8** (63 MoE layers, `E=256`, `TP=8`) and **DeepSeek-V4.1-Flash** (40 MoE layers, `E=384`, `DP=8`).

| Suite | Phase | Workload | Prompt tokens | Output tokens |
| :--- | :--- | :--- | ---: | ---: |
| **C1** | Prefill | Single-domain books | 64K | 1 |
| **C2** | Prefill | Seven-domain mix | 32K–128K | 1 |
| **C3** | Prefill | Mixed production gateway (short `math`/`chat` + long contexts) | 2K–128K | 1 |
| **D1** | Decode | Six waves at high concurrency with domain shift | 4K–8K | 1,024 |

- **C1** uses 256 requests (16.8M tokens) on DeepSeek and 32 (2.1M tokens) on Inkling.
- **C2** mixes seven long-context domains (`book`, `code`, `dialogue`, `icl`, `multi_qa`, `single_qa`, and `struct`; 161 requests / 16.8M tokens on DeepSeek, 18 requests / 2.1M tokens on Inkling).
- **C3** simulates a mixed production gateway (`794` requests / `16.8M` tokens on DeepSeek, `89` requests / `2.05M` tokens on Inkling), interleaving high-frequency `math` and `chat` traffic (~85% of requests) with long-context requests from all seven `C2` domains across `2K–128K` prompt lengths, creating continuous length and domain shifts.
- **D1** switches from `math` in waves 0–2 to an eight-domain mix in waves 3–5. Each wave runs 768 concurrent requests on DeepSeek (4,608 total) and 512 on Inkling (3,072 total). To isolate true D-node behavior, each wave prefills all prompts into GPU KV cache and parks them after token 1, then releases all $B$ requests simultaneously into a 100% `FULL_DECODE_ONLY` decode phase (`0` mixed prefill steps, `0` preemptions).

---

### 2. Disaggregated prefill results

**Inkling-FP8 (`TP=8`, `W=256, S=256`):**

| Configuration | C1 | C2 | C3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP | 41.003 s | 42.399 s | 41.613 s | 41.672 s | `0.00%` |
| **PR #1 (`#73053`)** | 39.746 s | 41.371 s | 41.028 s | 40.715 s | **`+2.35%`** |
| PR #1 + `DefaultEPLB` | 38.904 s | 41.380 s | 41.140 s | 40.474 s | `+2.96%` |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **38.480 s** | **40.095 s** | **40.444 s** | **39.673 s** | **`+5.04%`** |
| *0-Imbalance Oracle* | *38.180 s* | *39.130 s* | *39.782 s* | *39.031 s* | *`+6.77%`* |

**DeepSeek-V4.1-Flash (`DP=8`):**

| Configuration | C1 | C2 | C3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP | 29.375 s | 30.376 s | 32.199 s | 30.650 s | `0.00%` |
| **ReLU PR #1 (`#73053`)** | 28.624 s | 30.150 s | 31.941 s | 30.238 s | **`+1.36%`** |
| `DefaultEPLB` | 27.655 s | 30.603 s | 32.384 s | 30.214 s | `+1.44%` |
| **ReLU PR #1 + PR #2 (`#73053 + #73582`, `c2`)** | **27.486 s** | **29.928 s** | **31.611 s** | **29.675 s** | **`+3.29%`** |
| *0-Imbalance Oracle* | *26.882 s* | *29.339 s* | *30.756 s* | *28.992 s* | *`+5.72%`* |

---

### 3. Disaggregated pure-decode results

Throughput is measured strictly over the synchronized pure-decode phase (excluding prefill warm-in and token 1), with Native MTP (`K=3`), `FULL_DECODE_ONLY`, `W=512, S=768`, and `0` preemptions.

**DeepSeek-V4.1-Flash (`DP=8`, `B=768`, Native MTP `K=3`):**

| Configuration | Throughput vs Static |
| :--- | ---: |
| Static EP | `0.00%` |
| **PR #1 (`#73053`)** | **`+1.11%`** |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **`+2.29%`** |

**Inkling-FP8 (`TP=8`, `B=512`, Native MTP `K=3`):**

| Configuration | Throughput vs Static |
| :--- | ---: |
| Static EP | `0.00%` |
| **PR #1 (`#73053`)** | **`+0.93%`** |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **`+1.07%`** |

## Conclusion

Balancing mean expert loads alone leaves substantial step-to-step imbalance in MoE serving. Cov-EPLB addresses this through load-time expert dispersion and online covariance-aware swapping, improving prefill throughput by up to **5.04%** and decode throughput by up to **2.29%** across the evaluated models, without additional expert replicas.

## Credits

We thank the vLLM community for their feedback and support.
