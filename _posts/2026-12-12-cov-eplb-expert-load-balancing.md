---
layout: post
title: "Cov-EPLB: Covariance-Aware Expert Load Balancing for MoE Serving in vLLM"
author: "Ziqi Yin, Bowen Wang, Jiachen Shi, Bin Cui"
summary: "Cov-EPLB uses expert co-activation to balance MoE workloads, improving prefill throughput by up to 5.04% and decode throughput by up to 2.29%."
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

**TL;DR:** Under Expert Parallelism (EP), the majority of cross-rank MoE load variance stems from **second-order** step-to-step fluctuations rather than first-order mean skew. For example, co-activated experts placed on the same rank surge together, so one rank runs hot on one chunk and another on the next, even when every rank's long-term average load is balanced. We propose **Cov-EPLB** to address these **second-order** fluctuations with two complementary techniques that require no extra expert replicas. Both are under review in vLLM.

- **Load-time dispersion** ([PR #73053](https://github.com/vllm-project/vllm/pull/73053)): spreads co-activated experts across ranks based on checkpoint weights alone, with no warmup data and zero serving overhead.
- **Online covariance-aware swapping** ([PR #73582](https://github.com/vllm-project/vllm/pull/73582)): dynamically rebalances co-activated experts as incoming traffic shifts, using asynchronous migration with no extra HBM.

In our benchmarks on 8 NVIDIA B200 GPUs, combining both techniques improves disaggregated prefill throughput over Static EP by **5.04%** on Inkling-FP8 and **3.29%** on DeepSeek-V4.1-Flash across the three workloads, and improves high-concurrency pure-decode throughput (batch sizes 512 and 768, respectively, with Native MTP `K=3`) by **1.07%** on Inkling-FP8 and **2.29%** on DeepSeek-V4.1-Flash.

## Motivation

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig_motivation.svg" alt="Across 64 prefill chunks, rank 7 is busiest early and rank 0 is busiest later. The eight ranks average 0.89 to 1.06 times the ideal load." width="100%">
<br>
<em>Figure 1. Inkling-FP8, layer 22. Each row is an EP rank and each column is a prefill chunk. Darker red indicates higher load, up to 2× the ideal share or more. The bars on the right show the 64-chunk means, with a dashed line at 1×.</em>
</p>

In vLLM's default `linear` placement, each expert-parallel (EP) rank owns a contiguous block of experts. When a prefill chunk activates several experts on the same rank, that rank takes much longer to finish, forcing all other ranks to wait at the MoE combine step.

To mitigate this skew, [vLLM](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb) and [SGLang](https://docs.sglang.io/docs/advanced_features/expert_parallelism#workload-balancer) support [expert-parallel load balancing (EPLB)](https://github.com/deepseek-ai/EPLB). A conventional EPLB policy tracks each expert's mean token count over a window of steps, periodically migrating experts across ranks and replicating hot ones when spare slots are available. However, balancing mean loads does not eliminate per-step spikes. Experts with similar window means may still spike on different steps, letting ranks take turns running hot while appearing balanced over the window.

Figure 1 shows how the bottleneck moves. Rank 7 runs hot early in the window and rank 0 runs hot later. Their average loads are close to ideal (1.06× and 1.02×, respectively). Across all eight ranks the means range from **0.89× to 1.06×**. But the ratio of the busiest rank’s load to the mean rank load in each chunk averages **1.79×** and peaks at **2.21×**. A windowed average hides these spikes.

### How much imbalance do window averages hide?

Let $L_r(t)$ be the load on rank $r$ at step $t$, normalized by the mean across ranks at that step. Let $\bar{L}_r$ be the average of $L_r(t)$ over the window. We can split the average cross-rank variance into two terms.

<div align="center">

$\displaystyle \underbrace{\mathbb{E}_t[\mathrm{Var}_r(L_r(t))]}_{\text{Total imbalance (100\%)}}$
$\displaystyle \rule{0pt}{1.4em}=\underbrace{\mathrm{Var}_r(\bar{L}_r)}_{\text{Mean skew (1st order)}}$
$\displaystyle \rule{0pt}{1.4em}+\underbrace{\mathbb{E}_t[\mathrm{Var}_r(L_r(t)-\bar{L}_r)]}_{\text{Per-step fluctuation (2nd order)}}.$

</div>

* **Mean skew** measures how much the ranks differ in their average loads, as shown by the bars on the right of Figure 1.
* **Step-to-step fluctuation** measures how far each rank moves away from its own average. When experts on a rank tend to activate together, their loads rise and fall together, increasing this second term.

We measured both terms on the same prefill traces used for the end-to-end evaluation across `C1` (PG-19 books), `C2` (LongBench) and `C3` (mixed gateway traffic). Both models averaged **about 2.1M prompt tokens per data-parallel (DP) rank per suite**.

- **Inkling-FP8** (`TP=8`, `DP=1`, `E=256`) has 64 MoE layers. We recorded **768 steps**.
- **DeepSeek-V4.1-Flash** (`DP=8`, `E=384`) has 40 MoE layers. We recorded **830 steps**.

Under `linear` placement, **step-to-step fluctuations accounted for 70%–76% of the variance** across the two models.

| Model | Total variance | Mean skew | Step-to-step fluctuation |
| --- | ---: | ---: | ---: |
| Inkling-FP8 | 0.2088 | 0.0506 (24.2%) | 0.1583 (75.8%) |
| DeepSeek-V4.1-Flash | 0.0605 | 0.0181 (29.9%) | 0.0424 (70.1%) |

The average per-step max/mean load ratio (`avg_hm`, where `1.00×` is ideal) reached **`1.811×`** (p95 layer `2.066×`, worst `2.355×`) on Inkling-FP8 and **`1.405×–1.422×`** (worst `1.646×–1.714×`) on DeepSeek-V4.1-Flash.

**Would randomly shuffling the experts help?** Averaged over 10 seeds, `RandomPerm` reduced `avg_hm` by just **1.66%** on Inkling-FP8 and increased it by **1.28%** on DeepSeek-V4.1-Flash layers `0–19` and **0.08%** on layers `20–39`. Random placement can still put experts that peak together on the same rank.

Cov-EPLB uses co-activation to decide which experts to place apart. [Technique 1](https://github.com/vllm-project/vllm/pull/73053) estimates co-activation from router weights at load time. [Technique 2](https://github.com/vllm-project/vllm/pull/73582) tracks how experts' tile costs vary together during serving and swaps experts as the workload changes. The two techniques can run independently or together without extra expert replicas.

---

## Technique 1: Load-time EP dispersion

At model load time, we have no input tokens $x$ and no serving traces, only each MoE layer's router weight matrix $W_l \in \mathbb{R}^{E \times H}$ ($l \in \{0, \dots, L-1\}$). From these weights alone, we predict expert co-activation and balance load across EP ranks (~3.5–4.5 s total, including safetensors I/O).

### Step 1: Estimate expert co-activation using cross-layer router probes

With real token hidden states $X \in \mathbb{R}^{M \times H}$, we could run the router on each token and measure how often pairs of experts are selected together. At load time, we have **no input tokens**, only the checkpoint's router weights $W_0, \dots, W_{L-1} \in \mathbb{R}^{E \times H}$.

We first center each layer's router weights across experts. We then rescale each centered row $\tilde{w}_{l,i}$ to unit $\ell_2$ norm to obtain row $v_{l,i}$ of $V_l \in \mathbb{R}^{E \times H}$. Here $\mathbf{1}$ is the all-ones vector of length $E$.

<div align="center">

$\displaystyle \tilde{W}_l = W_l - \frac{1}{E}\mathbf{1}\,\mathbf{1}^\top W_l,\quad$
$\displaystyle \rule{0pt}{1.7em}\quad v_{l,i} = \frac{\tilde{w}_{l,i}}{\lVert\tilde{w}_{l,i}\rVert_2}.$

</div>

For a given input, centering subtracts the mean logit from every expert's logit, leaving `Top-k` unchanged. Row-wise rescaling preserves the sign of each centered score but can change the ranking. We use these rescaled weights only to estimate co-activation.

**How do we replace missing input tokens $X$?** Comparing experts with raw single-layer dot products $V_l V_l^\top = V_l I_H V_l^\top$ weights all $H$ hidden dimensions equally. This is noisy because Transformer hidden states spend most of their $H$ dimensions on non-routing features ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html); [Chi et al., NeurIPS 2022](https://arxiv.org/abs/2204.09179)). Yet every MoE layer reads from the **same residual stream**, so the semantic directions that drive routing recur across layers, while layer-local noise averages out when pooled across layers. We compute the layer-averaged router covariance using only the checkpoint’s `gate.weight` tensors.

<div align="center">

$\displaystyle \Sigma_{\text{route}} = \frac{1}{L}\sum_{k=0}^{L-1} U_k^\top U_k,\quad$
$\displaystyle \rule{0pt}{2.1em}\quad U_k = \frac{\sqrt{H}}{\|\tilde{W}_k\|_F}\tilde{W}_k.$

</div>

We find that a few directions dominate the spectrum (Figure 2). The leading eigenvalue is **54.9×** the median on Inkling-FP8 (30.71 vs. 0.559) and **82.1×** the median on DeepSeek-V4.1-Flash.

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig2-routing-spectrum.svg?v=2" alt="The largest router covariance eigenvalue is 54.9 times the median on Inkling-FP8 and 82.1 times the median on DeepSeek-V4.1-Flash." width="100%">
<br>
<em>Figure 2. Top 64 eigenvalues of the layer-averaged router covariance. Inkling-FP8 has 64 MoE layers and DeepSeek-V4.1-Flash has 40.</em>
</p>

This cross-layer sum gives us a direct substitute for missing tokens $X$. We stack all $L \times E$ unit-norm router rows across layers into a matrix of **synthetic probes**, $V = [V_0^\top, \dots, V_{L-1}^\top]^\top \in \mathbb{R}^{(LE) \times H}$, and feed $V$ into layer $l$'s router via $V_l V^\top$. Taking inner products of these probe scores gives $(V_l V^\top)(V_l V^\top)^\top = V_l (V^\top V) V_l^\top$. Because $V^\top V = \sum_{k=0}^{L-1} V_k^\top V_k$ is the row-normalized counterpart of $\Sigma_{\text{route}}$, this replaces the noisy uniform metric $I_H$ in $V_l V_l^\top$ with the shared routing subspace.

A negative score in $V_l V^\top$ means that the expert's original logit for that probe was below the mean across experts. With $k \ll E$, we assume that experts with negative scores after centering and rescaling fall outside the `Top-k`. We therefore apply $\mathrm{ReLU}$ to the probe responses so that two negative scores cannot produce a positive product. We then center each expert's response profile across probes and compute the pairwise correlation $\rho_{l,ij}$.

<div align="center">

$\displaystyle A_l = \max(0,V_l V^\top),\quad$
$\displaystyle \rule{0pt}{1.9em}\tilde{A}_l = A_l-\frac{1}{LE} A_l \mathbf{1}\,\mathbf{1}^\top,\;\;$
$\displaystyle \rule{0pt}{1.9em}\rho_{l,ij} = \frac{\tilde{a}_{l,i}^\top\tilde{a}_{l,j}}{\|\tilde{a}_{l,i}\|_2\,\|\tilde{a}_{l,j}\|_2} \in [-1,1].$

</div>

**How well do the probes predict co-activation?** We used the same `C1`–`C3` prefill traces to evaluate the predictions. For each layer and step, we divided each expert's token count by the total count across experts. We then correlated these load shares across steps to obtain an empirical expert correlation matrix for each layer.

For each layer, we computed Pearson's $r$ between the strict upper triangles of the predicted and empirical matrices, counting each expert pair once and excluding the diagonal. We averaged $r$ over the recorded layers. Compared with the single-layer baseline $V_l V_l^\top$, the ReLU probes raised mean $r$ from **0.2220 to 0.2717 (+22.4%)** on Inkling-FP8 and from **0.2555 to 0.3039 (+18.9%)** on DeepSeek-V4.1-Flash. The traces serve as ground truth for this comparison. The initial placement uses checkpoint weights alone.

### Step 2: Variance minimization

Define expert $i$'s unit response vector as $\hat{z}_{l,i}=\tilde{a}_{l,i}/\|\tilde{a}_{l,i}\|_2$, so $\rho_{l,ij}=\hat{z}_{l,i}^\top\hat{z}_{l,j}$. Let $\pi(i)$ denote the rank assigned to expert $i$ and $\pi^{-1}(r)$ the set of experts on rank $r$. We minimize total intra-rank variance over balanced assignments with exactly $E/R$ experts per rank and no redundant slots.

<div align="center">

$\displaystyle \min_{\pi}\sum_{r=0}^{R-1}\sum_{i,j\in\pi^{-1}(r)}\rho_{l,ij}$
$\displaystyle \rule{0pt}{2.4em}=\min_{\pi}\sum_{r=0}^{R-1}\left\|\sum_{i\in\pi^{-1}(r)}\hat{z}_{l,i}\right\|_2^2.$

</div>

Geometrically, this objective pushes the sum of expert vectors on each rank toward zero. Experts that tend to fire together ($\rho_{l,ij} > 0$) add constructively and lengthen a rank's vector sum, so the solver **splits them across different ranks**. Mutually exclusive experts ($\rho_{l,ij} < 0$) cancel each other out, so the solver **pairs them on the same rank** to smooth load spikes.

At model load time, EP ranks solve these per-layer partitions in parallel via greedy assignment followed by pairwise swap refinement (`3.54–4.53 s` total, or `0.7%–1.5%` of startup), then synchronously reorder each layer's router and expert FFN weights by the same permutation matrix $P$:

<div align="center">

$\displaystyle W_{\text{gate}} \leftarrow P W_{\text{gate}},\quad$
$\displaystyle \rule{0pt}{1.3em}b_{\text{gate}} \leftarrow P b_{\text{gate}},\quad$
$\displaystyle \rule{0pt}{1.3em}\text{FFN}_{\text{experts}} \leftarrow P\,\text{FFN}_{\text{experts}}.$

</div>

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

Here, `1` captures the fixed HBM weight read paid by every active expert, and $\lceil c / B_M \rceil$ counts the executed M-tiles. At each active step $t$ with total layer work $T_t = \sum_e \phi(c_{t,l,e}) > 0$, normalizing by the ideal per-rank average $T_t / R$ gives the relative load vector $q_{t,l}$. Weighting each step's outer product by its share of total work $w_t = T_t / \sum_{t'} T_{t'}$ prioritizes busy steps and down-weights small tail steps. This gives the following second-moment matrix.

<div align="center">

$\displaystyle q_{t,l}=\frac{R\,\phi(c_{t,l})}{T_t},\quad$
$\displaystyle \rule{0pt}{2.35em}G_l=\sum_{t:\,T_t>0} w_t q_{t,l}q_{t,l}^\top$
$\displaystyle \rule{0pt}{2.35em}=\frac{R^2}{\sum_s T_s}\sum_{t:\,T_t>0}\frac{\phi(c_{t,l})\phi(c_{t,l})^\top}{T_t}.$

</div>

For any balanced assignment $\pi : \{0, \dots, E-1\} \to \{0, \dots, R-1\}$, this directly gives the exact work-weighted cross-rank load variance:

$$
V_l(\pi)=\frac{1}{R}\sum_{r=0}^{R-1}\sum_{i,j\in\pi^{-1}(r)}G_{l,ij}-1.
$$

At each rebalance boundary, the main GPU stream takes a snapshot of the load window (about 10 µs) and resumes inference. A background worker copies the snapshot to pinned host memory, aggregates it across ranks on the CPU using Gloo, and computes $G_l$ locally. This keeps the Gram computation off the GPU and avoids NCCL on the critical path for load aggregation.

### Step 2: Warm-started pairwise swaps with statistical and payback gates

Starting from the current expert layout (including Technique 1's load-time layout when enabled), each layer greedily applies the steepest variance-reducing pairwise expert swap across ranks. Stopping and layer admission are governed by two stateless criteria—a statistical noise floor (per-swap and per-layer) and a physical payback gate—with no history buffer or mode flags:

<div align="center">

$\displaystyle \Delta V_{\text{swap}} \ge \frac{2}{E\sqrt{N}},\quad$
$\displaystyle \rule{0pt}{1.9em}\frac{V_{\text{old}}-V_{\text{new}}}{V_{\text{old}}}\ge\frac{1}{2\sqrt{N}},\quad$
$\displaystyle \rule{0pt}{1.9em}\hat{N}_{\text{rank}}(\sqrt{V_{\text{old}}}-\sqrt{V_{\text{new}}}) > K\,m_l.$

</div>

* **Statistical noise floor ($\frac{2}{E\sqrt{N}}$ and $\frac{1}{2\sqrt{N}}$):** Stops pairwise swaps once marginal variance reduction falls within finite-window sampling noise over $N$ active steps, and rejects layers whose total relative variance drop is statistically insignificant.
* **Physical token-payback gate ($\hat{N}_{\text{rank}}\,\Delta\sigma_l > K\,m_l$):** Because $G_l$ is normalized, purely statistical gates treat compute-heavy prefill and memory-bound decode identically and ignore how many experts move. Here $\hat{N}_{\text{rank}}$ is the expected per-layer routed expert-token assignments per EP rank over the next rebalance interval $S$, $\Delta\sigma_l = \sqrt{V_{\text{old}}} - \sqrt{V_{\text{new}}}$ is the absolute reduction in cross-rank load standard deviation, $m_l$ is the number of migrated experts in layer $l$, and $K = 1500$ is the minimum straggler routed-token savings required per migrated expert to amortize its cross-rank weight transfer. In prefill, $\hat{N}_{\text{rank}}$ is large so beneficial layers pass naturally; in decode, where per-step compute is much smaller, the gate automatically skips low-gain or high-churn layers whose savings cannot amortize weight migration over the next $S$ steps.

---

## Evaluation

### 1. Datasets

We benchmarked disaggregated prefill and pure decode on eight dedicated NVIDIA B200 GPUs with `num_redundant_experts=0` and `CompilationMode.NONE`. These runs do not establish whether the gains hold with compilation enabled. Inkling-FP8 uses `TP=8` and 256 experts in each of its 64 MoE layers. DeepSeek-V4.1-Flash uses `DP=8` and 384 experts in each of its 40 MoE layers.

The end-to-end results below come from the [benchmark runs reported in PR #73582](https://github.com/vllm-project/vllm/pull/73582). **PR #1** uses the [ReLU probes from #73053](https://github.com/vllm-project/vllm/commit/59ec63a9d46c282d7b5a73b24e035cbc8b2e8c9f). **PR #2** adds online covariance-aware swapping. Earlier results for the linear probe used a different estimator and are excluded here.

| Suite | Phase | Workload | Prompt tokens | Output tokens |
| :--- | :--- | :--- | ---: | ---: |
| **C1** | Prefill | Single-domain books | 64K | 1 |
| **C2** | Prefill | Seven-domain mix | 32K–128K | 1 |
| **C3** | Prefill | Mixed production gateway (short `math`/`chat` + long contexts) | 2K–128K | 1 |
| **D1** | Decode | Six waves at high concurrency with domain shift | 4K–8K | 1,024 |

We split each prefill suite into eight queues balanced by prompt token count. Inkling-FP8 (`DP=1`, `TP=8`) replays one queue. DeepSeek-V4.1-Flash (`DP=8`) replays all eight, one per DP rank. For `C1`–`C3`, we report total requests per deployment and average prompt tokens per DP rank.

- **C1** uses 32 requests on Inkling and 256 on DeepSeek. At 65,536 tokens per request, both average **2.10M prompt tokens per DP rank**.
- **C2** mixes seven long-context domains (`book`, `code`, `dialogue`, `icl`, `multi_qa`, `single_qa`, and `struct`). Inkling runs 18 requests (2.08M tokens per DP rank) and DeepSeek runs 161 (2.10M per DP rank).
- **C3** simulates a production gateway that interleaves short `math` and `chat` prompts (~85% of requests) with long prompts from all seven `C2` domains. Inkling runs 89 requests (2.05M tokens per DP rank) and DeepSeek runs 794 (2.11M per DP rank).
- **D1** switches from `math` in waves 0–2 to an eight-domain mix in waves 3–5. Each wave runs 768 concurrent requests on DeepSeek (4,608 total) and 512 on Inkling (3,072 total). To isolate true D-node behavior, each wave prefills all prompts into GPU KV cache and parks them after token 1, then releases all $B$ requests simultaneously into a 100% `FULL_DECODE_ONLY` decode phase (`0` mixed prefill steps, `0` preemptions).

---

### 2. Disaggregated prefill results

For online policies, `W` is the number of steps in the load window and `S` is the number of steps between rebalances.

**Inkling-FP8 (`TP=8`, `W=256, S=256`)**

| Configuration | C1 | C2 | C3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP | 41.003 s | 42.399 s | 41.613 s | 41.672 s | `0.00%` |
| **PR #1 (`#73053`)** | 39.746 s | 41.371 s | 41.028 s | 40.715 s | **`+2.35%`** |
| PR #1 + `DefaultEPLB` | 38.904 s | 41.380 s | 41.140 s | 40.474 s | `+2.96%` |
| **PR #1 + PR #2 (`#73053 + #73582`)** | **38.480 s** | **40.095 s** | **40.444 s** | **39.673 s** | **`+5.04%`** |
| *0-Imbalance Oracle* | *38.180 s* | *39.130 s* | *39.782 s* | *39.031 s* | *`+6.77%`* |

**DeepSeek-V4.1-Flash (`DP=8`, 8 API servers, `W=256`, `S=256` for DefaultEPLB and `S=128` for PR #2)**

| Configuration | C1 | C2 | C3 | 3-Suite Mean | Throughput vs Static |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Static EP | 29.375 s | 30.376 s | 32.199 s | 30.650 s | `0.00%` |
| **PR #1 (`#73053`)** | 28.624 s | 30.150 s | 31.941 s | 30.238 s | **`+1.36%`** |
| PR #1 + `DefaultEPLB` (`W=256, S=256`) | 27.655 s | 30.603 s | 32.384 s | 30.214 s | `+1.44%` |
| **PR #1 + PR #2 (`#73053 + #73582`, `W=256, S=128`)** | **27.486 s** | **29.928 s** | **31.611 s** | **29.675 s** | **`+3.29%`** |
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
