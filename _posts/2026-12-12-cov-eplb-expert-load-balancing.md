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

In our benchmarks on 8 NVIDIA B200 GPUs, combining both techniques improves disaggregated prefill throughput over Static EP by **5.04%** on Inkling-FP8 and **3.29%** on DeepSeek-V4.1-Flash across the three workloads, and improves high-concurrency batch-decode throughput (batch sizes 512 and 768, respectively, with Native MTP `K=3`) by **1.07%** on Inkling-FP8 and **2.29%** on DeepSeek-V4.1-Flash.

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

Fix any placement $\pi$ of $E$ experts across $R$ ranks, with expert set $\mathcal{E}_r$ on rank $r$. At step $t$, let $\ell_i(t)$ be expert $i$'s load divided by the mean per-rank load, so rank $r$'s relative load $L_r(t) = \sum_{i \in \mathcal{E}_r} \ell_i(t)$ has cross-rank mean $1$. Letting $\bar{L}_r = \mathbb{E}_t[L_r(t)]$ denote its average over the window, the expected cross-rank load variance decomposes as:

  <div align="center">

$\displaystyle \underbrace{\mathbb{E}_t[\mathrm{Var}_r(L_r(t))]}_{\text{Total imbalance}}$
$\displaystyle \rule{0pt}{1.6em}=\underbrace{\mathrm{Var}_r(\bar{L}_r)}_{\text{Mean skew}}$
$\displaystyle \rule{0pt}{2.2em}+\underbrace{\frac{1}{R}\sum_{r=0}^{R-1}\,\sum_{i,j\in\mathcal{E}_r}\mathrm{Cov}_t(\ell_i,\ell_j)}_{\text{Step fluctuation}}.$

</div>

In Figure 1, the bars show **first-order mean skew**, while the moving hotspots reveal **second-order step-to-step fluctuations**. Separating experts that spike together removes their positive covariance from the sum.

We measured both terms on the same prefill traces used for the end-to-end evaluation across `C1` (PG-19 books), `C2` (LongBench) and `C3` (mixed gateway traffic). Both models averaged about 2.1M prompt tokens per data-parallel (DP) rank per suite.

- **Inkling-FP8** (`TP=8`, `DP=1`, `E=256`) has 64 MoE layers. We recorded **768 steps**.
- **DeepSeek-V4.1-Flash** (`DP=8`, `E=384`) has 40 MoE layers. We recorded **830 steps**.

Under `linear` placement, **step-to-step fluctuations accounted for 70%–76% of the variance** across the two models.

| Model | Total variance | Mean skew | Step-to-step fluctuation |
| --- | ---: | ---: | ---: |
| Inkling-FP8 | 0.2088 | 0.0506 (24.2%) | 0.1583 (75.8%) |
| DeepSeek-V4.1-Flash | 0.0605 | 0.0181 (29.9%) | 0.0424 (70.1%) |

The average per-step max/mean load ratio (`avg_hm`, where `1.00×` is ideal) reached **`1.811×`** (p95 layer `2.066×`, worst `2.355×`) on Inkling-FP8 and **`1.405×–1.422×`** (worst `1.646×–1.714×`) on DeepSeek-V4.1-Flash.

**Would randomly shuffling the experts help?** Averaged over 10 seeds, `RandomPerm` reduced `avg_hm` by just **1.66%** on Inkling-FP8 and increased it by **1.28%** on DeepSeek-V4.1-Flash layers `0–19` and **0.08%** on layers `20–39`. Random placement can still put experts that peak together on the same rank.

Cov-EPLB uses co-activation to decide which experts to place apart. [Technique 1](https://github.com/vllm-project/vllm/pull/73053) estimates co-activation from router weights at load time. [Technique 2](https://github.com/vllm-project/vllm/pull/73582) swaps experts as the workload changes. The two techniques can run independently or together without extra expert replicas.

---

## Technique 1: Load-time EP dispersion

Which experts should we separate before the first request arrives? Because first-order mean skew is largely dictated by the unseen serving workload, where specific input domains consistently activate particular experts, it cannot be known before traffic arrives. At load time, we therefore focus on reducing second-order step-to-step fluctuations by minimizing the within-rank covariance sum in each MoE layer $l$. For each expert pair,

<div align="center">

$\displaystyle \mathrm{Cov}_t(\ell_i,\ell_j) = \sigma_i \sigma_j\,\mathrm{corr}_t(\ell_i,\ell_j).$

</div>

The load standard deviations $\sigma_i$ depend on traffic we haven't seen yet. At load time, we assume **equal load variance across experts**, so every pair has the same scale factor. This reduces the objective to minimizing within-rank correlations with $E/R$ experts per rank.

<div align="center">

$\displaystyle \min_{\pi:\,|\mathcal{E}_r|=E/R} \sum_{r=0}^{R-1}\sum_{i,j\in\mathcal{E}_r} \mathrm{corr}_t(\ell_i,\ell_j).$

</div>

### Step 1: Estimate expert co-activation using cross-layer router probes

With token hidden states $X \in \mathbb{R}^{M \times H}$, we could apply `Top-k` to each column of $W_l X^\top$ and observe which experts fire together. We first center the router weights $W_l \in \mathbb{R}^{E \times H}$ across experts. Here $\mathbf{1}_n$ denotes the vector of $n$ ones.

<div align="center">

$\displaystyle \tilde{W}_l = W_l - \frac{1}{E}\mathbf{1}_E\,\mathbf{1}_E^\top W_l.$

</div>

Centering subtracts the same offset from every logit for a given token, leaving `Top-k` unchanged. Taking inner products of the centered scores across tokens gives

<div align="center">

$\displaystyle (\tilde{W}_l X^\top)(\tilde{W}_l X^\top)^\top$
$\displaystyle = \tilde{W}_l (X^\top X)\tilde{W}_l^\top.$

</div>

The missing piece at load time is $X^\top X$. We have only the checkpoint's router weights. A single-layer baseline uses $\tilde{W}_l\tilde{W}_l^\top$, implicitly replacing $X^\top X$ with $I_H$. This weights all $H$ dimensions equally, even though non-routing features occupy most of the hidden space and can dilute the routing signal ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html); [Chi et al., NeurIPS 2022](https://arxiv.org/abs/2204.09179)).

**Why use all layers?** Every MoE layer reads from the same residual stream. We expect routing directions to recur across layers while layer-specific noise averages out. To see which directions stand out across the $L$ MoE layers, we compute the layer-averaged router covariance from the checkpoint's `gate.weight` tensors.

<div align="center">

$\displaystyle \Sigma_{\text{route}} = \frac{H}{L}\sum_{l=0}^{L-1} \frac{\tilde{W}_l^\top \tilde{W}_l}{\lVert\tilde{W}_l\rVert_F^2}.$

</div>

The scaling gives each layer's Gram matrix a mean eigenvalue of one. A few directions dominate the spectrum (Figure 2). The leading eigenvalue is **54.9×** the median on Inkling-FP8 (30.71 vs. 0.559) and **82.1×** the median on DeepSeek-V4.1-Flash.

<p align="center">
<img src="/assets/figures/2026-12-12-cov-eplb/fig2-routing-spectrum.svg?v=2" alt="The largest router covariance eigenvalue is 54.9 times the median on Inkling-FP8 and 82.1 times the median on DeepSeek-V4.1-Flash." width="100%">
<br>
<em>Figure 2. Top 64 eigenvalues of the layer-averaged router covariance. Inkling-FP8 has 64 MoE layers and DeepSeek-V4.1-Flash has 40.</em>
</p>

**From router weights to synthetic probes.** We can use these shared directions to approximate the missing inputs $X$. Each expert contributes one probe. We normalize each row $\tilde{w}_{l,i}^\top$ of $\tilde{W}_l$ to unit length so that experts with large weight norms don't dominate. The unit rows $p_{l,i}^\top$ form $P_l \in \mathbb{R}^{E\times H}$. Stacking all $L$ layers gives $LE$ probes in $P \in \mathbb{R}^{(LE)\times H}$.

<div align="center">

$\displaystyle p_{l,i} = \frac{\tilde{w}_{l,i}}{\lVert\tilde{w}_{l,i}\rVert_2},\quad$
$\displaystyle \rule{0pt}{1.8em}P = \big[P_0^\top,\dots,P_{L-1}^\top\big]^\top,\quad$
$\displaystyle \rule{0pt}{1.9em}P^\top P = \sum_{l=0}^{L-1} P_l^\top P_l.$

</div>

We feed $P$ into layer $l$'s centered router to measure how strongly each expert responds to directions from all layers. Taking inner products of these probe scores gives

<div align="center">

$\displaystyle (\tilde{W}_l P^\top)(\tilde{W}_l P^\top)^\top$
$\displaystyle = \tilde{W}_l (P^\top P)\tilde{W}_l^\top.$

</div>

Now $P^\top P$ replaces the missing $X^\top X$. It is the row-normalized counterpart of $\Sigma_{\text{route}}$, giving more weight to directions shared across layers.

**Why apply ReLU?** Since the router weights are centered across experts, each probe's scores have zero mean before row-wise rescaling. With $k \ll E$, we assume that negative scores rarely enter the top $k$. Yet two negative scores on the same probe have a positive product, which can look like co-activation. Hard `Top-k` selection would leave only $k$ active experts per probe, increasing the risk of overfitting to the specific probes we chose.

We use ReLU to keep the strength of positive responses, then subtract each expert's mean response across the $LE$ probes.

<div align="center">

$\displaystyle Z_l = \max(0,\tilde{W}_l P^\top),\quad$
$\displaystyle \rule{0pt}{1.9em}\tilde{Z}_l = Z_l - \frac{1}{LE} Z_l \mathbf{1}_{LE}\,\mathbf{1}_{LE}^\top.$

</div>

Let $\tilde{z}_i^\top$ be row $i$ of $\tilde{Z}_l$. The inner product of two normalized rows gives their Pearson correlation $\rho_{ij}$, our proxy for $\mathrm{corr}_t(\ell_i,\ell_j)$.

<div align="center">

$\displaystyle \hat{z}_i = \frac{\tilde{z}_i}{\lVert\tilde{z}_i\rVert_2},\quad$
$\displaystyle \rule{0pt}{1.9em}\rho_{ij} = \hat{z}_i^\top\hat{z}_j.$

</div>

**What does the implementation compute?** The [code](https://github.com/vllm-project/vllm/blob/59ec63a9d46c282d7b5a73b24e035cbc8b2e8c9f/vllm/distributed/eplb/init_disperse.py#L66-L82) computes $\max(0,P_l P^\top)$ so it can reuse $P$ without storing $\tilde{W}_l$ separately. To see why this works, write $\tilde{w}_{l,i}=c_i p_{l,i}$ with $c_i=\lVert\tilde{w}_{l,i}\rVert_2>0$. For any probe $p$,

<div align="center">

$\displaystyle \mathrm{ReLU}(\tilde{w}_{l,i}^\top p) = c_i\,\mathrm{ReLU}(p_{l,i}^\top p).$

</div>

The factor $c_i$ scales both the response and its row mean. It cancels when we normalize the centered row. Row-wise scaling can change the expert ranking, but the two forms give the same $\rho_{ij}$ for nonconstant response profiles.

### Step 2: Variance minimization

Substituting $\rho_{ij}$ into our objective turns each rank's correlation sum into a squared vector norm.

<div align="center">

$\displaystyle \sum_{i,j\in\mathcal{E}_r}\rho_{ij}$
$\displaystyle \rule{0pt}{2.2em}=\sum_{i,j\in\mathcal{E}_r}\hat{z}_i^\top\hat{z}_j$
$\displaystyle \rule{0pt}{2.2em}=\left\lVert\sum_{i\in\mathcal{E}_r}\hat{z}_i\right\rVert_2^2.$

</div>

We minimize the sum of these squared norms across ranks. Positively correlated experts reinforce each other, so the solver favors placing them apart. Negatively correlated experts partially cancel, making them good candidates to share a rank.

For each expert, the solver considers ranks with free slots and picks the one whose experts have the lowest total correlation with it. It then swaps pairs across ranks whenever a swap reduces the objective.

The EP ranks solve disjoint sets of layers in parallel. Applying the same permutation to the router rows and the expert FFN weights preserves the MoE output. The entire placement step takes **3.54–4.53 s**, or **0.7%–1.5%** of startup time including checkpoint I/O.

---

## Technique 2: Online covariance-aware dynamic expert swapping

As traffic shifts, some experts get busier on average and new groups of experts start firing together. During serving, we can measure both effects and adapt the placement to the current workload.

### Step 1: Weight each step by its share of the work

Consider one MoE layer. We convert expert $i$'s token count $c_i(t)$ at step $t$ into a Grouped-GEMM tile cost. The kernel determines the M-tile size $B_M$ (`16` for MegaMoE, `128` for FP8 block-quantized DeepGEMM, with a fallback of `32`).

<div align="center">

$\displaystyle \phi(c)$
$\displaystyle =\begin{cases} 1 + \lceil c / B_M \rceil, & c > 0 \\ 0, & c = 0 \end{cases}$

</div>

The `1` accounts for reading an active expert's weights from HBM. Two experts running one tile each cost $2+2=4$, while one expert running two tiles costs $1+2=3$.

Let $\phi_t$ collect the expert costs and $T_t=\sum_i\phi(c_i(t))$ be the total work at step $t$. Over the $N$ active steps ($T_t>0$) in a window, let $D=\sum_t T_t$. We normalize each expert's load by the ideal per-rank cost $T_t/R$ and weight each step by its share of the work.

<div align="center">

$\displaystyle \ell_i(t)=\frac{R\,\phi(c_i(t))}{T_t},\quad$
$\displaystyle \rule{0pt}{1.9em}L_r(t)=\sum_{i\in\mathcal E_r}\ell_i(t),\quad$
$\displaystyle \rule{0pt}{1.9em}w_t=\frac{T_t}{D}.$

</div>

Applying the variance decomposition from Motivation with these weights gives an objective that captures both **mean skew** and **step-to-step fluctuations**.

<div align="center">

$\displaystyle V(\pi)$
$\displaystyle =\sum_{t=1}^{N}w_t\,\mathrm{Var}_r(L_r(t)).$

</div>

### Step 2: Minimize weighted variance with pairwise swaps

**How does this connect to Technique 1?** Represent each expert $i$ by an $N$-dimensional load-profile vector $x_i$ across the window, with entry $x_i(t)=\sqrt{w_t}\,\ell_i(t)$ at step $t$. Taking the inner product of two experts' vectors multiplies the two square roots into $w_t$, recovering the co-activation Gram matrix $G$:

<div align="center">

$\displaystyle G_{ij}=x_i^\top x_j=\sum_{t=1}^{N} w_t\,\ell_i(t)\ell_j(t)$
$\displaystyle \rule{0pt}{1.9em}=\mu_i\mu_j+\mathrm{Cov}_w(\ell_i,\ell_j),$

</div>

where $\mu_i=\sum_{t=1}^{N} w_t\,\ell_i(t)$ is expert $i$'s weighted mean load and $\mathrm{Cov}_w(\ell_i,\ell_j)$ is the weighted covariance (from the standard identity $\mathbb{E}_w[\ell_i\ell_j]=\mu_i\mu_j+\mathrm{Cov}_w(\ell_i,\ell_j)$, since $\sum_t w_t=1$).

Now apply this to the work-weighted cross-rank variance $V(\pi)=\sum_t w_t\,\mathrm{Var}_r(L_r(t))$. Because the mean load across ranks is always $1$ at every step $t$, we have $\mathrm{Var}_r(L_r(t))=\frac{1}{R}\sum_r L_r(t)^2 - 1$. Expanding $L_r(t)^2=\bigl(\sum_{i\in\mathcal{E}_r}\ell_i(t)\bigr)^2$ $=\sum_{i,j\in\mathcal{E}_r}\ell_i(t)\ell_j(t)$ and summing over steps $t$ first isolates $G_{ij}$ from the placement $\pi$:

<div align="center">

$\small\displaystyle V(\pi)=\sum_{t=1}^{N} w_t\!\left(\frac{1}{R}\sum_{r=0}^{R-1} L_r(t)^2 - 1\right)$
$\small\displaystyle \rule{0pt}{2.3em}=\frac{1}{R}\sum_{r=0}^{R-1}\sum_{i,j\in\mathcal{E}_r}\!\left(\sum_{t=1}^{N} w_t\,\ell_i(t)\ell_j(t)\right)-1$
$\small\displaystyle \rule{0pt}{2.3em}=\frac{1}{R}\sum_{r=0}^{R-1}\sum_{i,j\in\mathcal{E}_r}G_{ij}-1.$

</div>

Because the factor $1/R > 0$ and offset $-1$ do not depend on $\pi$, dropping them leaves the optimal placement unchanged. Moreover, substituting $G_{ij}=x_i^\top x_j$ turns each rank's pairwise sum into the squared norm of its vector sum: $\sum_{i,j\in\mathcal{E}_r} x_i^\top x_j = \bigl\lVert\sum_{i\in\mathcal{E}_r} x_i\bigr\rVert_2^2$. Over balanced placements with $E/R$ experts per rank, all three objectives therefore share **the exact same minimizers**:

<div align="center">

$\displaystyle \underset{\pi}{\arg\min}\;V(\pi)$
$\displaystyle \rule{0pt}{2.3em}=\underset{\pi}{\arg\min}\sum_{r=0}^{R-1}\sum_{i,j\in\mathcal{E}_r}G_{ij}$
$\displaystyle \rule{0pt}{2.3em}=\underset{\pi}{\arg\min}\sum_{r=0}^{R-1}\left\lVert\sum_{i\in\mathcal{E}_r}x_i\right\rVert_2^2.$

</div>

Geometrically, the rank sum $\sum_{i\in\mathcal{E}_r} x_i$ has $t$-th entry $\sqrt{w_t}\,L_r(t)$—rank $r$'s weighted load trajectory across the window, so minimizing the sum of squared norms pushes every rank's load toward $1$ at every step. This is the exact same vector-norm objective as Technique 1, with one key upgrade: at load time, we had no traffic data and represented each expert by a centered, unit-length probe vector $\hat{z}_i$, which stripped out mean load and scale and captured only pairwise correlations ($\rho_{ij}$) under an equal-variance assumption. Online, $x_i$ is neither centered nor normalized, so it retains each expert's measured average load ($\mu_i$) and fluctuation scale—allowing the same pairwise-swap solver to jointly minimize first-order mean skew ($\mu_i\mu_j$) and second-order step-to-step fluctuations ($\mathrm{Cov}_w(\ell_i,\ell_j)$) without assuming equal expert variances.

**How do we compute and store $G$?** At each rebalance, the main GPU stream snapshots the load window in about 10 µs and resumes inference. A background worker copies the snapshot to pinned host memory, maps physical slots to logical experts and aggregates token counts across ranks with Gloo. The [CPU implementation](https://github.com/vllm-project/vllm/blob/924a0eeed6e0a02df014478fa7c679ce7c1a4c3d/vllm/distributed/eplb/policy/covariance.py#L54-L106) stacks rows $U_{t,:}=\phi_t^\top/\sqrt{T_t}$ and computes all layers' Gram matrices in one batched matrix multiplication.

<div align="center">

$\displaystyle G=\frac{R^2}{D}\sum_t\frac{\phi_t\phi_t^\top}{T_t}$
$\displaystyle \rule{0pt}{2.2em}=\frac{R^2}{D}U^\top U.$

</div>

With one copy of each expert, a snapshot of $W$ steps holds $W\times E$ token counts per layer. The CPU stores $G$ in **$O(E^2)$ space per layer**. Since $G$ depends only on the observed loads, we can reuse it for every candidate placement without replaying the window.

**How do we score a swap?** The diagonal of $G$ contributes the same amount to every placement. The [solver](https://github.com/vllm-project/vllm/blob/924a0eeed6e0a02df014478fa7c679ce7c1a4c3d/vllm/distributed/eplb/policy/covariance.py#L139-L173) skips it and caches each expert's score against each rank in an $E\times R$ table $C_{ir}=\sum_{k\in\mathcal E_r,\,k\ne i}G_{ik}$.

Suppose we swap expert $i$ on rank $a$ with expert $j$ on rank $b$. Their combined score changes from $C_{ia}+C_{jb}$ to $C_{ib}+C_{ja}-2G_{ij}$. We subtract $2G_{ij}$ because the two experts remain on different ranks. Each pair appears twice in the objective, so multiplying the score reduction by $2/R$ gives the variance drop $\Delta V_{\text{swap}}$.

Starting from the current layout, the solver scores each candidate in constant time, selects the largest variance drop and updates only columns $a$ and $b$ of $C$.

**When is migration worthwhile?** The solver stops when the best swap no longer clears the noise floor $2/(E\sqrt{N})$ or after $\lfloor E/2\rfloor$ swaps. It then compares the current and proposed layer variances, $V_{\text{old}}$ and $V_{\text{new}}$. We migrate experts in layer $l$ only if both checks pass.

<div align="center">

$\displaystyle \frac{V_{\text{old}}-V_{\text{new}}}{V_{\text{old}}}\ge\frac{1}{2\sqrt{N}},\quad$
$\displaystyle \rule{0pt}{1.9em}\hat{N}_{\text{rank}}(\sqrt{V_{\text{old}}}-\sqrt{V_{\text{new}}}) > K\,m_l.$

</div>

* **Statistical noise floor.** The relative variance drop must clear the sampling noise threshold for $N$ active steps.
* **Migration cost.** We multiply the drop in load standard deviation by the expected routed token assignments per rank $\hat{N}_{\text{rank}}$ over the next $S$ steps. The estimated savings must exceed $K=1500$ routed tokens for each of the $m_l$ experts that move. A swap that pays off during a busy prefill interval can fall short during decode.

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

- **C1** uses 256 requests (16.8M tokens) on DeepSeek and 32 (2.1M tokens) on Inkling.
- **C2** mixes seven long-context domains (`book`, `code`, `dialogue`, `icl`, `multi_qa`, `single_qa`, and `struct`; 161 requests / 16.8M tokens on DeepSeek, 18 requests / 2.1M tokens on Inkling).
- **C3** simulates a mixed production gateway (`794` requests / `16.8M` tokens on DeepSeek, `89` requests / `2.05M` tokens on Inkling), interleaving high-frequency `math` and `chat` traffic (~85% of requests) with long-context requests from all seven `C2` domains across `2K–128K` prompt lengths, creating continuous length and domain shifts.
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

## Acknowledgements

We thank vLLM maintainers [**@abmfy**](https://github.com/abmfy) and [**@aoshen02**](https://github.com/aoshen02), along with the broader vLLM community, for their valuable feedback, thoughtful reviews, and continued support.
