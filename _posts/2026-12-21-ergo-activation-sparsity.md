---
layout: post
title: "Exploiting Activation Sparsity in Amazon Ergo"
author: "Roberto L. Castro (Red Hat)"
modern_tables: true
math: true
summary: "Ergo’s ReLU² activations let specialized vLLM kernels skip unused expert weights, speeding up memory-bound decode by up to 16% on Hopper and Blackwell GPUs."
image: /assets/figures/ergo-activation-sparsity/hero.png
social_image: /assets/figures/ergo-activation-sparsity/hero.png
tags:
  - sparsity
  - kernels
  - moe
  - performance
---

## TL;DR

- **Ergo’s use of squared ReLU (ReLU²) generates exploitable activation sparsity.** At batch size 16, 84–97% of its routed experts’ down-projection inputs are exactly zero. Specialized kernels skip the corresponding weight rows without pruning nonzero activations or fine-tuning the model.
- **Exploiting this sparsity can make decode up to 16% faster.** Across the tested concurrencies up to 64 requests, we measured 6–16% speedups on H200 and 9–16% on B200 and GB200. The kernels use different approaches to gather individual rows on Hopper and Blackwell.
- **The benefit depends on the workload.** Sparse execution helps memory-bound decode. Larger steps favor dense execution, and keeping a second weight copy reduces KV-cache capacity. We explore a single-copy decode prototype for long-context agentic serving below.

The experimental implementation is proposed in [vLLM](https://github.com/vllm-project/vllm/pull/73735) and [Humming](https://github.com/vllm-project/humming/pull/281).

## Introduction

Amazon Ergo [1] is a mixture-of-experts (MoE) model with one peculiarity: the experts use a squared ReLU (ReLU²) [2] as their activation function, while most recent LLMs use SiLU-gated FFNs (SwiGLU) or GELU [3, 4].
ReLU² turns every negative value into exactly zero, so many of the values that enter each expert's second matrix multiplication, the down projection, are zeros.
Figure 1 shows an illustration of this in one of Ergo's MoE layers.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-overview.html" title="One Ergo MoE layer in a real decode step: 16 tokens over 256 experts on 8 GPUs, and one expert opened to show GEMM1, squared ReLU and GEMM2" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 560px; border: 0; overflow: hidden;"></iframe>

*Figure 1. One real decode step through an Ergo MoE layer (top) and inside one of its experts (bottom). ReLU² zeros most of the input to GEMM2, the down projection.*

These zeros are worth exploiting.
During decode, each expert processes only a few tokens, so its down projection is limited by how fast its weights are read from memory, not by arithmetic.
However, exploiting unstructured sparsity on a GPU is hard.
The zeros are scattered and Ergo's weights are stored in MXFP4 (grouped quantization, $gs=32$), while GPUs are fast when they work on dense blocks.
In this post, we show how experimental vLLM kernels use this sparsity to make Ergo's decode faster on Hopper and Blackwell GPUs [5, 6].

## Background

### Ergo's MoE architecture

Ergo has 1.1T parameters, of which about 55B are active per token.
Of its 64 layers, 63 are MoE layers that send every token to 8 of 256 _routed experts_, and these experts hold nearly 98% of all parameters.
An expert $e$ has no gate: $W_1$ projects the 8,192-wide hidden state to 4,096 channels, a ReLU² is applied, and $W_2$ maps the result back to 8,192.
Its output is normalized with an RMSNorm and a learned per-expert scale $g_e$ *before* the weighted sum over the token's 8 experts:

$$
\begin{aligned}
y_e &= \text{ReLU}(x\,W_1^{(e)})^2\; W_2^{(e)} \\[10pt]
\text{out} &= \sum_{e \,\in\, \text{top-8}} p_e \; g_e \odot \text{RMSNorm}(y_e) \;+\; g_s \odot \text{RMSNorm}(y_s)
\end{aligned}
$$

In this post, we call the multiplication by $W_1$ GEMM1, the multiplication by $W_2$ GEMM2, and the normalization and sum the *finalizer*.
The routed experts' weights are stored in MXFP4.

The last term of the sum is the *shared expert* $s$, which every token goes through.
It has the same form as a routed expert, two matrix multiplications with a ReLU² in between, but it is twice as wide (8,192 channels) and stored in BF16.
vLLM splits it across the GPUs with tensor parallelism, so on 8 GPUs each one holds 1,024 of its channels (TP sharding).
Because the shared expert sees the whole batch while a routed expert sees only a few tokens, _the two behave very differently under activation sparsity_ (see [Characterizing Activation Sparsity in Ergo](#characterizing-activation-sparsity-in-ergo)).

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-arch.html" title="Ergo's MoE block: router, shared expert and routed experts drawn to scale with W1 and W2, the finalizer's normalize and weighted sum, and the output" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 784px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Ergo's MoE block for one token, with experts drawn to scale.*

### Squared ReLU and activation sparsity

So et al. [2] identified ReLU² through an architecture search for more efficient training. In *ReLU² Wins*, Zhang et al. [3] showed that dropping nearly 90% of neurons during inference degraded performance by less than 0.1% in their experiments.

Zhang et al. treat neurons as inactive when their outputs fall below a tuned threshold, so skipping them is an approximation.

*Ergo needs neither a threshold nor any fine-tuning.* Its experts were trained with ReLU², and most of their down-projection inputs are exactly zero. Skipping them leaves the product unchanged. The rest of this post is about turning those zeros into speed.

## Characterizing Activation Sparsity in Ergo

To measure how sparse Ergo is, we ran vLLM (TP8/EP8) on GSM8K prompts and captured every route (one token sent to one expert) over 32 decode steps, at batch sizes from 1 to 128.
At batch size 16, **84–97% of the GEMM2 inputs to Ergo's routed experts are exactly zero**, with the earliest layers being the sparsest (Figure 3).
These numbers barely depend on the workload: other prompts or later decode steps shift them by at most six percentage points.
They don't depend on the GPU either, so we use the same captures for Hopper and Blackwell.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-shared.html" title="Per layer and batch size, the share of GEMM2 inputs that are zero and of W2 rows that can be skipped, for the routed experts and the shared expert" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 670px; border: 0; overflow: hidden;"></iframe>

*Figure 3. Fraction of zero inputs and skippable rows by layer and batch size for routed experts and the shared expert.*

How much of $W_2$ can we skip? For a single token, each zero input lets us skip the corresponding row of $W_2$, if the kernels can skip single rows (we return to this below). When several tokens reach the same expert, we can skip a row only if its channel is zero for **every token**. The expert reads the union of the rows its tokens need (Figure 4).

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-gemm2.html" title="Real experts from one decode step: the union of their routes' nonzero channels selects the W2 rows to read" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 520px; border: 0; overflow: hidden;"></iframe>

*Figure 4. Rows of $W_2$ needed by experts serving different numbers of tokens in one decode step.*

How much this leaves to skip depends on how many tokens an expert receives. At batch size 16, routed experts skip 76–97% of their $W_2$ rows, depending on the layer (Figure 3). Even a busy expert that receives 16 tokens can still skip a third (Figure 4).

As more tokens are routed to the same expert, the union of their active channels grows, reducing the fraction of $W_2$ that can be skipped. Two effects keep the union of active channels from growing quickly:

* First, each expert processes relatively few tokens. Since each token is routed to 8 of 256 experts, even at batch size 128, each routed expert receives only four tokens on average. The shared expert, by comparison, processes all 128 (Figure 5b).

* Second, tokens routed to the same expert tend to activate similar channels. At layer 32, nine tokens on one expert require 56% of its $W_2$ rows, compared with about 80% for nine randomly sampled routes (Figure 5a).

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-union.html" title="W2 rows an expert must read as more routes land on it, measured against random routes" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 712px; border: 0; overflow: hidden;"></iframe>

*Figure 5. Fraction of $W_2$ rows read as the number of tokens per expert grows (a) and as the batch grows (b).*

We therefore focus on routed experts and leave the shared expert dense. What remains is to turn these zeros into fewer memory reads, and that depends on how finely we can skip.

The hardware's natural unit is a group of 32 channels, because MXFP4 stores one scale per 32 consecutive input channels. In Ergo, however, the zeros are scattered, and a single nonzero activation is enough to keep a whole group. For the typical route at layer 32 in Figure 6, skipping in blocks of 32 still reads 99% of $W_2$, and blocks of 8 still read 74%. Only skipping row by row gets close to what the zeros allow, reading just 15%.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-route.html" title="One real route: the W2 rows read when skipping blocks of channels against skipping single channels" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 880px; border: 0; overflow: hidden;"></iframe>

*Figure 6. One route's first 128 channels (top) and all 4,096 channels grouped into columns of 32 (bottom).*

Loading individual rows while applying the correct scale requires specialized kernels. On Hopper, we keep the weights in MXFP4 and apply the scale as we load each row. On Blackwell, we re-encode the weights once at model load time.

## Kernel Design

Both kernels use a **gathered GEMM**. Let $S$ be the list of channels active for at least one token in a group. We pack those columns of the activation matrix $A$ and gather the matching rows of $W_2$. This shortens the reduction dimension $K$ without changing the product.

$$
Y = A W_2 = A[:, S] \cdot W_2[S, :]
$$

We developed two specialized kernels, one for Blackwell and one for Hopper. The kernels differ in where they build $S$ and pack the activations (Figure 7). On Hopper, a separate **prep kernel** builds one list per expert. On Blackwell, GEMM2 builds the list as it goes, processing up to 16 tokens from one expert and 512 channels at a time.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-format.html" title="The compressed format of GEMM2's input on Hopper and Blackwell: a list of kept channels, the activations in those channels, and the rows of W2 the list selects" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 570px; border: 0; overflow: hidden;"></iframe>

*Figure 7. Four tokens use six of the expert's 16 channels. Hover over a channel index to see how many tokens use that row of $W_2$.*

### Hopper

Hopper's tensor cores lack native MXFP4 support, so the GEMM kernel must dequantize weights in software. We use this step to pack rows from different MXFP4 scale groups into the same tensor-core operation (Figure 8).

At model load time, we transpose $W_2$ so each input channel occupies one contiguous row. The prep kernel applies ReLU² as it packs the activations in BF16.

The GEMM gathers the listed rows into shared memory. In registers, it converts each 4-bit weight to BF16 and applies its original group scale before issuing the tensor-core matrix multiply-accumulate (MMA) instruction.

Each register holds a pair of values that share a scale. If a group contributes an odd number of rows, we repeat its last row and pair it with a zero activation.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-gather.html" title="Ergo's sparse GEMM2 on Hopper in four steps on a toy expert: dense reads all 128 rows, the prep lists the rows any token needs and compacts the activations, the GEMM loads only those rows by address, and each row takes its own group scale in registers" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 800px; border: 0; overflow: hidden;"></iframe>

*Figure 8. Gathering 16 of 128 rows reduces the multiply from eight tensor-core steps to two.*

Across the decode batch sizes we measured, GEMM2 is memory-bound (see [Roofline analysis](#roofline-analysis)).
Skipping rows reduces weight traffic, but switching from BF16 to block-scaled FP8 activations would still require loading the same 4-bit weights, and would add the cost of handling the FP8 activation scales in software.
We therefore expect little speedup from FP8.

### Blackwell

Blackwell's fifth-generation tensor cores natively support block-scaled arithmetic. On Blackwell, vLLM's default Ergo implementation uses MXFP4 weights and MXFP8 activations for GEMM2, with the tensor cores applying the scales directly during the multiply. For each operand, the hardware expects one scale per 32 consecutive values along $K$. Packing active channels can mix values from several scale groups into a single block (Figure 9).

- **Weights, once at model load.** We upconvert $W_2$ from MXFP4 to FP8 (E4M3), folding the group scales into the weights and keeping one scale per output column. This lets us pack any 32 rows together. On Hopper, [Humming's dense W4A8 kernel](https://vllm.ai/blog/2026-10-21-humming) performs this conversion inside each GEMM call. Because the scales are powers of two, rescaling shifts the exponent. Only the smallest weights round, with negligible impact on GEMM2 outputs in our tests.
- **Activations, at each decode step.** We pack the active channels into blocks of 32 and recompute the MXFP8 scale for each token in each block using its largest absolute activation.

The kernel gathers the matching rows of $W_2$ and accumulates in FP32. The result stays in FP32 until the finalizer.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-reencode.html" title="Blackwell in four steps on a toy expert: dense blocks, packing 4-bit rows mixes scale groups on both operands, re-encoding W2 once gives one scale per column, and re-scaling each packed block of activations at every step gives one activation scale per block" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 800px; border: 0; overflow: hidden;"></iframe>

*Figure 9. Packing the same 16 channels as in Figure 8 into one 32-channel block on Blackwell.*

Running sparse GEMM2 in a separate pipeline was **10–13% slower end to end** due to additional permutation, quantization and finalization kernels. To avoid this overhead, we introduce a hook into FlashInfer's fused TRT-LLM MoE runner immediately after GEMM1. This allows us to reuse the existing routing and GEMM1 kernels while replacing GEMM2 and the finalizer on the same CUDA stream. On B300, this speeds up the entire MoE stage by **1.12–1.30×**.

## Microbenchmark Results

### Kernel speedup

We replay 32 captured decode steps at layer 8 and benchmark the sparse and dense paths with a cold L2 cache (Figure 10).

On H200, the sparse GEMM2 stage is **1.7–2.1× faster** than vLLM's default Humming W4A8 path and **2.1–2.9× faster** than Marlin W4A16. The gap widens as Marlin slows down more quickly with increasing batch size.

On B300, we time the entire fused MoE pipeline. Even including routing and GEMM1, which remain unchanged, we see a **1.24–1.30× speedup** over TRT-LLM.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-micro.html" title="Layer 8 kernel speedup over the dense paths on H200 and B300" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 640px; border: 0; overflow: hidden;"></iframe>

*Figure 10. Speedup at layer 8 for GEMM2 on H200 and the full MoE stage on B300.*

### Roofline analysis

At every batch size we measured, the GEMM2 stage is limited by memory bandwidth and not by the tensor cores (Figure 11). Skipping rows gives the same result from fewer bytes, raising the performance limit set by memory bandwidth. The question is how much of the new limit a kernel can use.

On H200 the sparse kernel uses little of it: at best it reaches about a third of its limit, while the dense one reaches almost two thirds. On B300 the sparse kernel gets as close to its limit as the dense one from batch 16. However, 8-bit rows cost twice the bytes, so the limit itself rises less.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-roofline.html" title="Roofline of the dense and sparse GEMM2 stage on H200 and B300" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 640px; border: 0; overflow: hidden;"></iframe>

*Figure 11. Rooflines of the GEMM2 stage. Skipping rows moves each point right, under a higher limit. On H200 most of that room stays unused.*

### Why 8-bit rows beat 4-bit rows on Blackwell

The 8-bit sparse kernel is faster at every batch size in Figure 12. At batch size 16, it reads 82 MB per step, nearly twice the 4-bit kernel's 45 MB. Yet it finishes in **18.7 µs instead of 25 µs**.

The 4-bit kernel loads only the rows it needs, but those rows span nearly every MXFP4 scale group. It must widen the weights into the layout the tensor cores expect and process almost as many rows as the dense kernel. The tensor cores are busy only about 2% of the time. Most of the cost comes from preparing their inputs.

The 8-bit kernel can copy rows directly into the required layout and pack active rows from different groups together. At batch size 16, it feeds the tensor cores about 10,000 rows instead of 33,000. It also reads substantially less than the dense MXFP4 kernel's 146 MB.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-fp4fp8.html" title="Bytes read, rows fed to the tensor core and stage time for the dense kernel and sparse kernels with 4-bit and 8-bit rows on B300" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 470px; border: 0; overflow: hidden;"></iframe>

*Figure 12. 4-bit against 8-bit sparse rows on B300. 4-bit rows read the fewest bytes, but the tensor core still gets almost every row, most of them zero. Re-encoded rows read more bytes and give it only the rows that matter.*

> [!NOTE]
> Fewer bytes are necessary but not enough: on Hopper the 4-bit decode limits the kernel, and on Blackwell the rest of the MoE stage sets the ceiling.

## End-to-End Evaluation

Decode gets faster at every concurrency we measured up to 64 requests. At the PR commits [5, 6], we reproduced speedups of 1.06–1.16× on 8× H200 and 1.09–1.16× on B200 and GB200. Interleaved repeats agree within about 1%, and with the sparse path disabled the PR matches upstream within ±1%, which on Blackwell also rules out the JIT-built TRT-LLM module as the source of the gain.

Figure 13 shows the same runs as aggregate throughput against per-user decode speed. Up to 64 concurrent requests the sparse path moves every point up and to the right on both systems. On H200, with random prompts and the cutoff raised, the curves cross between 96 and 128 requests, and beyond that the dense path serves more.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-pareto.html" title="Aggregate output throughput against per-user decode speed for the dense and sparse paths on H200 and GB200" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 825px; border: 0; overflow: hidden;"></iframe>

*Figure 13. Throughput against per-user decode speed, one point per concurrency. Up and to the right is better.*

Agentic traffic changes the picture through memory rather than speed. On SemiAnalysis's AgentX benchmark, which replays coding-agent sessions with contexts of about 140K tokens, the second copy of $W_2$ shrinks the KV cache about fivefold on GB200. Up to 16 sessions, where the contexts still fit, each user decodes 7–11% faster. At 32 sessions the prefix cache can no longer hold the contexts, and throughput drops sharply one concurrency level earlier than upstream.

With a single copy of $W_2$, this drop disappears. In a disaggregated B200 prototype, a decode node that holds only the sparse $W_2$ decodes 7–10% faster per user than a dense-only one at 4 to 32 AgentX sessions, with the same throughput and time to first token (Figure 14). Since agents wait on their tools between turns, even 32 sessions keep only about 7.5 requests decoding at a time, about 70 tokens per verify step. This keeps the decode node below the crossover where the dense path becomes faster. Beyond 32 sessions, the prefill node saturates first.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-agentx.html" title="AgentX on a disaggregated B200 setup, 4 to 32 sessions: throughput against per-user decode speed for a decode node with only the dense or only the sparse W2" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 720px; border: 0; overflow: hidden;"></iframe>

*Figure 14. AgentX on a disaggregated B200 setup, where the decode node holds only one copy of W2. From 4 to 32 sessions the sparse copy is faster per user at the same throughput.*

**The slowest GPU determines the layer time.** Routing sends each GPU a different number of tokens, and every MoE layer ends in an all-reduce that waits for the slowest GPU (Figure 15). The sparse path saves the most time on the busiest GPU, so the whole layer finishes earlier. On H200 at batch 16, GEMM2 shrank by 1.21 ms per step on the average GPU, but by 1.37 ms on the slowest GPU of each layer, which accounts for nearly all of the 1.49 ms the step gained. A profiler shows this as a faster all-reduce, although no byte moved faster.

<iframe class="vllm-embed" src="/assets/figures/ergo-activation-sparsity/ergo-ep-wait.html" title="One MoE layer on 8x H200 at batch 16: the fast GPUs wait inside the all-reduce for the slowest" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 620px; border: 0; overflow: hidden;"></iframe>

*Figure 15. One MoE layer on 8× H200 at batch 16. Every layer ends when its slowest GPU finishes, so the saving that counts is the one on that GPU.*

The imbalance itself is a larger target than the sparse path. On GB200 with 32 concurrent requests, the slowest GPU of a layer is busy about 20% longer than the average one, so perfect balancing would save slightly more than skipping the zeros did; since routing changes at every step, a fixed expert placement could recover only part of it.

**The gain fades with tokens per step.** Each extra token on an expert can light up new channels, so the rows to read grow with the step until gathering them costs more than it saves. On H200 the sparse path peaks around 32 tokens per decode step and breaks even at about 128 with random-token prompts and about 200 with GSM8K prompts, whose tokens share more channels. What counts is tokens per step, not requests: prefill and mixed steps above the cutoff, `gathered_down_max_tokens`, run dense, and speculative decoding sends several draft tokens per request through GEMM2. The cutoff should therefore sit below the crossover; the PR's default of 64 does, and about 128 is still safe for real prompts.

> [!IMPORTANT]
> The sparse path is worth about 1.1× per token on both GPU generations. GEMM2 is only about a fifth of the decode step, and under expert parallelism the saving on the slowest GPU, which is larger than average, sets the pace. On Blackwell the sparse GEMM2 alone is worth up to 1.09×, the rest comes from the faster finalizer it brings along.

## Conclusion

Ergo’s ReLU² activations leave most routed-expert inputs at exactly zero. Turning those zeros into faster decode requires kernels that skip individual weight rows while handling MXFP4’s scales. The best gains come at moderate decode batch sizes, where reading weights dominates; dense execution remains the better choice for larger steps.

The experimental sparse path is off by default in the proposed [vLLM implementation](https://github.com/vllm-project/vllm/pull/73735), with Hopper kernels in [Humming](https://github.com/vllm-project/humming/pull/281). Related work is bringing activation sparsity to ROCm through [vLLM](https://github.com/vllm-project/vllm/pull/75278) and [amd-kernels](https://github.com/Inferact/amd-kernels/pull/49).

Early signs seem to indicate that a similar approach could accelerate [Mistral 5](https://mistral.ai/news/mistral-5/). We are looking into this as a follow-up.

## References

1. Inferact and Amazon Frontier Model Research, "Day 0 support for Amazon Ergo on vLLM," vLLM Blog, Dec. 2026. [vllm.ai/blog/2026-12-01-amazon-ergo](https://vllm.ai/blog/2026-12-01-amazon-ergo)
2. D. R. So et al., "Primer: Searching for Efficient Transformers for Language Modeling," NeurIPS 2021. [arxiv.org/abs/2109.08668](https://arxiv.org/abs/2109.08668)
3. Z. Zhang et al., "ReLU² Wins: Discovering Efficient Activation Functions for Sparse LLMs," 2024. [arxiv.org/abs/2402.03804](https://arxiv.org/abs/2402.03804)
4. I. Mirzadeh et al., "ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models," ICLR 2024. [arxiv.org/abs/2310.04564](https://arxiv.org/abs/2310.04564)
5. vllm-project/humming#281: gathered-K sparse grouped GEMM for MXFP4. [github.com/vllm-project/humming/pull/281](https://github.com/vllm-project/humming/pull/281)
6. vllm-project/vllm#73735: Leveraging activation sparsity in Ergo. [github.com/vllm-project/vllm/pull/73735](https://github.com/vllm-project/vllm/pull/73735)

<script>
(function () {
  // Resize embedded interactive figures to their content height (they post it when framed).
  window.addEventListener('message', function (event) {
    var d = event.data;
    if (!d || d.type !== 'vllm-embed-resize' || typeof d.height !== 'number') return;
    var frames = document.querySelectorAll('iframe.vllm-embed');
    for (var i = 0; i < frames.length; i++) {
      if (frames[i].contentWindow === event.source) {
        frames[i].style.height = Math.ceil(d.height) + 'px';
      }
    }
  });
})();
</script>
