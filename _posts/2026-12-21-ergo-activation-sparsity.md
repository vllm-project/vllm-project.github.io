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

- **Ergo’s use of squared ReLU (ReLU²) generates exploitable activation sparsity.** At batch size 16, 84–97% of the inputs to its routed experts’ down projections are exactly zero. Our experimental kernels in [vLLM](https://github.com/vllm-project/vllm/pull/73735) and [Humming](https://github.com/vllm-project/humming/pull/281) exploit those zeros without pruning or fine-tuning.
- **On AgentX, our B200 prototype sped up decode by 7–10% per user** across 4–32 concurrent coding-agent sessions. With random prompts, we measured up to **16% faster decode**.
- **The benefit depends on the workload.** As more tokens reach the same expert, fewer weights can be skipped. For large decode steps, the dense path is still fast.

## Introduction

Amazon Ergo [1] is a mixture-of-experts (MoE) model with 8 routed experts and 1 shared expert active per token, all of which use squared ReLU (ReLU²) [2]. Because ReLU² turns every negative value into exactly zero, most inputs to the down projection (the second half of each expert) are zero (Figure 1).

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-overview.html" title="One Ergo MoE layer in a real decode step: 16 tokens over 256 experts on 8 GPUs, and one expert opened to show GEMM1, squared ReLU and GEMM2" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 560px; border: 0; overflow: hidden;"></iframe>

*Figure 1. One real decode step through an Ergo MoE layer (top) and inside one of its experts (bottom). ReLU² zeros most of the input to GEMM2, the down projection.*

During decode, the GPU spends much of its time fetching weights from memory (i.e., decode is memory-bound). If every token routed to an expert would multiply a row of weights by zero, we can skip loading that row entirely, reducing the amount of data the GPU has to read from memory. In this blog, we present the specialized kernels we implemented in [vLLM](https://github.com/vllm-project/vllm/pull/73735) and [Humming](https://github.com/vllm-project/humming/pull/281) to exploit the natural sparsity in Ergo’s ReLU² activations on both Hopper and Blackwell GPUs.

## Ergo's MoE architecture

Ergo is a 1.1 trillion-parameter MoE model that sends each token to 8 of 256 routed experts and 1 shared expert (Figure 2). On each forward pass, about 55 billion parameters are active per token.

Inside each expert, we multiply the hidden state by $W_1$ (GEMM1), apply ReLU², then multiply by $W_2$ (GEMM2). The routed experts use MXFP4 weights and the shared expert uses BF16.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-arch.html" title="How one token passes through GEMM1, ReLU² and GEMM2 in Ergo's routed and shared experts" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 784px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Inside each expert, ReLU² turns negative outputs from GEMM1 into zeros before GEMM2.*

Earlier work on activation sparsity explored skipping activations below a tuned threshold [3] or fine-tuning pretrained models to use ReLU [4]. Ergo was trained with ReLU², so we can skip exact zeros without either step.

## Characterizing Activation Sparsity in Ergo

To measure how sparse Ergo is, we ran vLLM (TP8/EP8) on GSM8K prompts and captured every route (one token sent to one expert) over 32 decode steps, at batch sizes from 1 to 128.
At batch size 16, **84–97% of the GEMM2 inputs to Ergo's routed experts are exactly zero**, with the earliest layers being the sparsest (Figure 3).
These numbers barely depend on the workload: other prompts or later decode steps shift them by at most six percentage points.
They don't depend on the GPU either, so we use the same captures for Hopper and Blackwell.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-shared.html" title="Per layer and batch size, the share of GEMM2 inputs that are zero and of W2 rows that can be skipped, for the routed experts and the shared expert" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 670px; border: 0; overflow: hidden;"></iframe>

*Figure 3. Fraction of zero inputs and skippable rows by layer and batch size for routed experts and the shared expert.*

How much of $W_2$ can we skip? For a single token, each zero input lets us skip the corresponding row of $W_2$, if the kernels can skip single rows (we return to this below). When several tokens reach the same expert, we can skip a row only if its channel is zero for **every token**. The expert reads the union of the rows its tokens need (Figure 4).

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-gemm2.html" title="Real experts from one decode step: the union of their routes' nonzero channels selects the W2 rows to read" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 520px; border: 0; overflow: hidden;"></iframe>

*Figure 4. Rows of $W_2$ needed by experts serving different numbers of tokens in one decode step.*

At batch size 16, routed experts can skip 76–97% of their $W_2$ rows, depending on the layer (Figure 3). Tokens routed to the same expert often activate many of the same channels. Select **16 routes** in Figure 4 to see an example. Together, those 16 tokens need only 67% of the expert's rows.

Even at batch size 128, each routed expert sees just four tokens on average. In layer 32, for example, we can skip an average of **59%** of the $W_2$ rows across active routed experts, compared with just **7%** for the shared expert, which sees all 128 tokens (Figure 3). We therefore focus on routed experts and leave the shared expert dense.

## End-to-end results

We ran SemiAnalysis’s AgentX benchmark on two 8×B200 nodes, one for prefill and one for decode. With 4–32 concurrent coding-agent sessions, our prototype sped up decode by **7–10% per user** at similar total throughput. At 16 sessions, decode speed rose from **295 to 325 tokens per second per user** (Figure 5).

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-pareto.html" title="Dense and sparse decode speed and throughput on B200 with AgentX and on H200 and GB200 with random and GSM8K prompts" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 825px; border: 0; overflow: hidden;"></iframe>

*Figure 5. Per-user decode speed and total throughput on AgentX (B200), random prompts and GSM8K (H200 and GB200).*

### When does skipping weights pay off?

As more tokens reach the same expert, they need more of its weights. Eventually, figuring out which rows to skip costs more than we save.

By default, we switch back to the dense path above 64 tokens per step, including draft tokens. We raised that cutoff to find the crossover using `vllm bench serve` on 8×H200. With 1,024 random input tokens and 1,024 output tokens per request, the dense path pulled ahead between 96 and 128 concurrent requests (Figure 5).

## Kernel Design

In theory, skipping rows of $W_2$ is straightforward enough, but in practice, writing kernels that can efficiently exploit this sparsity is quite challenging. In this section, we cover how we implemented these kernels on Hopper and Blackwell.

Ergo stores its routed experts' weights in MXFP4, with one scale per 32 consecutive input channels. Since each input channel corresponds to one row of $W_2$, we could keep the MXFP4 groups intact by skipping 32 rows at a time.

The problem is that even a single nonzero activation in a group means we'd have to load all 32 rows. For the typical route at layer 32 in Figure 6, skipping in blocks of 32 still reads 99% of $W_2$, and blocks of 8 still read 74%. Skipping individual rows brings that down to **15%**.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-route.html" title="One real route: the W2 rows read when skipping blocks of channels against skipping single channels" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 880px; border: 0; overflow: hidden;"></iframe>

*Figure 6. One route's first 128 channels (top) and all 4,096 channels grouped into columns of 32 (bottom).*

Loading individual rows while applying the correct scale requires specialized kernels. On Hopper, we keep the weights in MXFP4 and apply the scale as we load each row. On Blackwell, we re-encode the weights once at model load time.

Both kernels use a **gathered GEMM**. Let $S$ be the list of channels active for at least one token in a group. We pack those columns of the activation matrix $A$ and gather the matching rows of $W_2$. This shortens the reduction dimension $K$ without changing the product.

$$
Y = A W_2 = A[:, S] \cdot W_2[S, :]
$$

Our [Hopper kernel in Humming](https://github.com/vllm-project/humming/pull/281) and [Blackwell kernel in vLLM](https://github.com/vllm-project/vllm/pull/73735) differ in where they build $S$ and pack the activations (Figure 7). On Hopper, a separate **prep kernel** builds one list per expert. On Blackwell, GEMM2 builds the list as it goes, processing up to 16 tokens from one expert and 512 channels at a time.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-format.html" title="The compressed format of GEMM2's input on Hopper and Blackwell: a list of kept channels, the activations in those channels, and the rows of W2 the list selects" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 570px; border: 0; overflow: hidden;"></iframe>

*Figure 7. Four tokens use six of the expert's 16 channels. Hover over a channel index to see how many tokens use that row of $W_2$.*

### Hopper

Hopper's tensor cores lack native MXFP4 support, so the GEMM kernel must dequantize weights in software. We use this step to pack rows from different MXFP4 scale groups into the same tensor-core operation (Figure 8).

At model load time, we transpose $W_2$ so each input channel occupies one contiguous row. The prep kernel applies ReLU² as it packs the activations in BF16.

The GEMM gathers the listed rows into shared memory. In registers, it converts each 4-bit weight to BF16 and applies its original group scale before issuing the tensor-core matrix multiply-accumulate (MMA) instruction.

Each register holds a pair of values that share a scale. If a group contributes an odd number of rows, we repeat its last row and pair it with a zero activation.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-gather.html" title="Ergo's sparse GEMM2 on Hopper in four steps on a toy expert: dense reads all 128 rows, the prep lists the rows any token needs and compacts the activations, the GEMM loads only those rows by address, and each row takes its own group scale in registers" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 800px; border: 0; overflow: hidden;"></iframe>

*Figure 8. Gathering 16 of 128 rows reduces the multiply from eight tensor-core steps to two.*

Across the decode batch sizes we measured, GEMM2 is memory-bound (see [Roofline analysis](#roofline-analysis)).
Skipping rows reduces weight traffic, but switching from BF16 to block-scaled FP8 activations would still require loading the same 4-bit weights, and would add the cost of handling the FP8 activation scales in software.
We therefore expect little speedup from FP8.

### Blackwell

Blackwell's fifth-generation tensor cores natively support block-scaled arithmetic. On Blackwell, vLLM's default Ergo implementation uses MXFP4 weights and MXFP8 activations for GEMM2, with the tensor cores applying the scales directly during the multiply. For each operand, the hardware expects one scale per 32 consecutive values along $K$. Packing active channels can mix values from several scale groups into a single block (Figure 9).

- **Weights, once at model load.** We upconvert $W_2$ from MXFP4 to FP8 (E4M3), folding the group scales into the weights and keeping one scale per output column. This lets us pack any 32 rows together. On Hopper, [Humming's dense W4A8 kernel](https://vllm.ai/blog/2026-10-21-humming) performs this conversion inside each GEMM call. Because the scales are powers of two, rescaling shifts the exponent. Only the smallest weights round, with negligible impact on GEMM2 outputs in our tests.
- **Activations, at each decode step.** We pack the active channels into blocks of 32 and recompute the MXFP8 scale for each token in each block using its largest absolute activation.

The kernel gathers the matching rows of $W_2$ and accumulates in FP32, keeping the result in FP32 until we normalize the expert outputs.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-reencode.html" title="Blackwell in four steps on a toy expert: dense blocks, packing 4-bit rows mixes scale groups on both operands, re-encoding W2 once gives one scale per column, and re-scaling each packed block of activations at every step gives one activation scale per block" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 800px; border: 0; overflow: hidden;"></iframe>

*Figure 9. Packing the same 16 channels as in Figure 8 into one 32-channel block on Blackwell.*

Running sparse GEMM2 in a separate pipeline was **10–13% slower end to end** because we needed extra kernels to permute and quantize the inputs and combine the expert outputs. To avoid this overhead, we introduce a hook into FlashInfer's fused TRT-LLM MoE runner immediately after GEMM1. We reuse the existing routing and GEMM1 kernels, then run sparse GEMM2 and our kernel for normalizing and combining expert outputs on the same CUDA stream. On B300, this speeds up the entire MoE stage by **1.12–1.30×**.

## Microbenchmark Results

### Kernel speedup

We replay 32 captured decode steps at layer 8 and benchmark the sparse and dense paths with a cold L2 cache (Figure 10).

On H200, the sparse GEMM2 stage is **1.7–2.1× faster** than vLLM's default Humming W4A8 path and **2.1–2.9× faster** than Marlin W4A16. The gap widens as Marlin slows down more quickly with increasing batch size.

On B300, we time the entire fused MoE pipeline. Even including routing and GEMM1, which remain unchanged, we see a **1.24–1.30× speedup** over TRT-LLM.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-micro.html" title="Layer 8 kernel speedup over the dense paths on H200 and B300" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 640px; border: 0; overflow: hidden;"></iframe>

*Figure 10. Speedup at layer 8 for GEMM2 on H200 and the full MoE stage on B300.*

### Roofline analysis

At every batch size we measured, the GEMM2 stage is limited by memory bandwidth and not by the tensor cores (Figure 11). Skipping rows gives the same result from fewer bytes, raising the performance limit set by memory bandwidth. The question is how much of the new limit a kernel can use.

On H200 the sparse kernel uses little of it: at best it reaches about a third of its limit, while the dense one reaches almost two thirds. On B300 the sparse kernel gets as close to its limit as the dense one from batch 16. However, 8-bit rows cost twice the bytes, so the limit itself rises less.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-roofline.html" title="Roofline of the dense and sparse GEMM2 stage on H200 and B300" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 640px; border: 0; overflow: hidden;"></iframe>

*Figure 11. Rooflines of the GEMM2 stage. Skipping rows moves each point right, under a higher limit. On H200 most of that room stays unused.*

### Why 8-bit rows beat 4-bit rows on Blackwell

The 8-bit sparse kernel is faster at every batch size in Figure 12. At batch size 16, it reads 82 MB per step, nearly twice the 4-bit kernel's 45 MB. Yet it finishes in **18.7 µs instead of 25 µs**.

The 4-bit kernel loads only the rows it needs, but those rows span nearly every MXFP4 scale group. It must widen the weights into the layout the tensor cores expect and process almost as many rows as the dense kernel. The tensor cores are busy only about 2% of the time. Most of the cost comes from preparing their inputs.

The 8-bit kernel can copy rows directly into the required layout and pack active rows from different groups together. At batch size 16, it feeds the tensor cores about 10,000 rows instead of 33,000. It also reads substantially less than the dense MXFP4 kernel's 146 MB.

<iframe class="vllm-embed" src="/assets/interactive_pages/ergo-fp4fp8.html" title="Bytes read, rows fed to the tensor core and stage time for the dense kernel and sparse kernels with 4-bit and 8-bit rows on B300" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 470px; border: 0; overflow: hidden;"></iframe>

*Figure 12. 4-bit against 8-bit sparse rows on B300. 4-bit rows read the fewest bytes, but the tensor core still gets almost every row, most of them zero. Re-encoded rows read more bytes and give it only the rows that matter.*

> [!NOTE]
> Fewer bytes are necessary but not enough: on Hopper the 4-bit decode limits the kernel, and on Blackwell the rest of the MoE stage sets the ceiling.

## Conclusion

Ergo’s ReLU² activations leave most routed-expert inputs at exactly zero. Turning those zeros into faster decode requires kernels that skip individual weight rows while handling MXFP4’s scales. The best gains come at moderate decode batch sizes, where reading weights dominates; dense execution remains the better choice for larger steps.

The experimental sparse path is off by default in the proposed [vLLM implementation](https://github.com/vllm-project/vllm/pull/73735), with Hopper kernels in [Humming](https://github.com/vllm-project/humming/pull/281). Related work is bringing activation sparsity to ROCm through [vLLM](https://github.com/vllm-project/vllm/pull/75278) and [amd-kernels](https://github.com/Inferact/amd-kernels/pull/49).

Early signs seem to indicate that a similar approach could accelerate [Mistral 5](https://mistral.ai/news/mistral-5/). We are looking into this as a follow-up.

## Acknowledgements

We thank Tyler Michael Smith (Red Hat) for the original idea and Lucas Wilkinson (Red Hat) for reviewing this post.

## References

1. Inferact and Amazon Frontier Model Research, "Day 0 support for Amazon Ergo on vLLM," vLLM Blog, Dec. 2026. [vllm.ai/blog/2026-12-01-amazon-ergo](https://vllm.ai/blog/2026-12-01-amazon-ergo)
2. D. R. So et al., "Primer: Searching for Efficient Transformers for Language Modeling," NeurIPS 2021. [arxiv.org/abs/2109.08668](https://arxiv.org/abs/2109.08668)
3. Z. Zhang et al., "ReLU² Wins: Discovering Efficient Activation Functions for Sparse LLMs," 2024. [arxiv.org/abs/2402.03804](https://arxiv.org/abs/2402.03804)
4. I. Mirzadeh et al., "ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models," ICLR 2024. [arxiv.org/abs/2310.04564](https://arxiv.org/abs/2310.04564)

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
