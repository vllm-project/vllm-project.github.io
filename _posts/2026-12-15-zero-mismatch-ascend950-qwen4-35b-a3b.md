---
layout: post
title: "Zero-Mismatch RL with Qwen4-35B-A3B on Atlas 950 SuperPoD"
author: "Ciqing"
date: 2026-12-15 09:00:00 +0000
summary: "On Atlas 950 SuperPoD, rollout and training matched bit for bit on every sampled Qwen4-35B-A3B response token. On GSM8K, the aligned run produced 133 more correct responses out of 800 with training step time on par with the baseline."
image: /assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg
social_image: /assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg
math: true
tags:
  - reinforcement-learning
  - qwen4
  - hardware
  - vllm-ascend
---

We trained Qwen4-35B-A3B on **eight neural processing units (NPUs) in a single Atlas 950 SuperPoD node**. vLLM-Ascend generated responses and verl with FSDPTurbo trained the policy on the same devices. With routing replay disabled, the trainer chose its own experts. Before each update, it reproduced the rollout log probability of **every valid response token, bit for bit**, across 100 steps of reinforcement learning (RL) on GSM8K.

> **Scope of the result.** We compared the sampled token’s single-precision (FP32) log probability at the same policy version and prefix. We checked rollout against independent old-policy scoring, then old-policy scoring against the actor’s gradient-enabled forward pass. These checks cover sampled tokens only. They do not establish equality of all vocabulary logits or gradients.

**TL;DR**

- **Numerical agreement.** Both checks passed at all **88,359 valid response positions**. With Rollout Routing Replay (Native + R3), the two training passes agreed, but rollout and old-policy scoring differed at 53,566 of 92,307 positions.
- **Training reward.** The aligned run produced **133 more correct training responses out of 800**. Mean reward rose from 0.32875 to 0.49500. **Mean training step time was on par with Native + R3.**
- **Inference throughput.** At concurrency 64, one aligned replica retained 98.10% of native output throughput for 1K input and 2K output, and 85.63% for 8K input and 1K output.

## 1. Why rollout and training scores diverge

Rollout generates one token at a time. The trainer scores packed responses in parallel. Even with identical weights and prefixes, batching can change the attention path and the order of floating-point additions. In a mixture-of-experts (MoE) model, small rounding differences can even change which experts a token visits.

These differences matter before the first optimizer update. For a sampled token `aₜ` and prefix `sₜ`, the ratio between the current policy and the rollout policy factors into two terms.

$$
\frac{\pi_{\theta}(a_t\mid s_t)}{\pi_{\mathrm{rollout}}(a_t\mid s_t)}
=
\underbrace{\frac{\pi_{\theta}(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}}_{r_t}
\cdot
\underbrace{\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}{\pi_{\mathrm{rollout}}(a_t\mid s_t)}}_{w_t}
$$

The first term, `rₜ`, tracks policy changes. The importance weight `wₜ` corrects for the difference between the trainer’s old policy and the rollout distribution. Large weights can increase gradient variance and destabilize training. **When both engines assign the same log probability to the sampled token under the same scoring rules, `wₜ = 1` at that position.**

## 2. One trajectory, three forward passes, two checks

For each response, we saved the sampled tokens and their rollout scores. Before updating the weights, the trainer recomputed the old-policy scores without gradients and scored the same tokens again during the actor’s gradient-enabled forward pass.

![Rollout, old-policy recomputation, the actor forward pass, and weight synchronization](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/01-loop.svg)

*Figure 1. For each sampled token, we compare the old-policy log probability with the rollout value and, separately, with the actor’s forward-pass value. After each update, both rollout replicas load the new weights.*

We matched scores by request, sampled token and position, excluding the prompt and padding with the response mask. The output at the last prompt position scores the first response token. The output at the first response position scores the second. This one-position shift matters when the trainer packs several responses together.

The first check compares vLLM’s `processed_logprobs` with scores the trainer computes independently using the same vocabulary mask and normalization order. We average the absolute differences over valid response positions in the step to obtain `logpdiff_mean`. Copying rollout scores into the old-policy field would make this check pass by construction. The second check catches changes in the training forward pass when gradients are enabled.

**Why check bits as well as the mean?** Two adjacent FP32 values near −1 can differ by about 1.19 × 10⁻⁷. Their absolute difference prints as `0.000000` to six decimal places. We therefore count positions with different FP32 bit patterns separately for each check. A step passes only when both counts are zero.

## 3. How we aligned vLLM-Ascend and the trainer

### Experimental setup

We used the same initial bfloat16 (BF16) weights and prompt order for the two GSM8K runs. **Native + R3** enabled Rollout Routing Replay (R3), so the trainer reused the expert choices recorded during rollout. **Aligned** disabled R3. The trainer selected experts independently using the same operator paths and reduction order as rollout.

Both runs used group relative policy optimization (GRPO). The trainer used fully sharded data parallelism, expert parallelism and vocabulary parallelism, each across the same eight NPUs. Two rollout replicas used four-way tensor parallelism (TP4) each. Both runs used chunked prefill, temperature 1.0, top-p 1.0 and a learning rate of 1 × 10⁻⁶.

| GSM8K training configuration | Setting |
|---|---|
| Model | Qwen4-35B-A3B, all 40 layers, BF16 |
| Training batches | 100 batches of 2 prompts × 4 responses |
| Prompt / response limits | 1,024 / 128 tokens |
| Sampling | Non-thinking mode, seed 100 |
| Kullback–Leibler loss coefficient | 0 |

*Table 1. Both runs used the same prompts and sampled their own responses. Native + R3 enabled prefix caching for route replay. Aligned disabled it. The last baseline batch was scored from saved responses as described in Section 4.4.*

### 3.1 Numerical constraints on the forward pass

Qwen4’s 30 Gated DeltaNet layers carry recurrent state. Its 10 sparse attention layers select key blocks. When scoring a packed response, the actor must reconstruct both **at each query position** using only the prefix visible during rollout.

**Batch invariance.** We set `torch_npu.npu.set_deterministic_level(3)` in both engines. [TorchNPU Level 3](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-set_deterministic_level.md) requires CANN 9.2.0 or later. We ran the same request alone, in a mixed batch and after reordering, then restored request order and compared valid outputs bit for bit.

| Source of drift | Alignment rule | Verification point |
|---|---|---|
| Recurrent state | Derive the chunk boundary from the unpadded prompt length, independent of scheduler splits. | State at the last parallel chunk and the final prompt position. |
| Sparse attention | Select blocks using each query’s visible prefix. Switch from dense to sparse after 2,048 tokens. | Ordered logical block IDs at the first sparse query. |
| Cross-device sums | Match both the reduction tree and the BF16 rounding after each pairwise sum. | Local partial sums and the reduced tensor. |

*Table 2. We hold the policy and token sequence fixed. For attention, we map physical cache pages back to logical block IDs before comparing the two engines.*

In vLLM’s explicit four-shard reduction, we pair shards (0, 2) and (1, 3) and round each partial sum to BF16 before the final addition, matching the actor. This path applies to BF16 matrices of width 2,048 with 6,144–8,192 rows and quantized reduction disabled.

### 3.2 Isolating a mismatch at the prefill–decode boundary

The last prompt position predicts the first response token. Both engines keep that position on the recurrent path by rounding the prompt length minus one down to a multiple of 32. A 1,024-token prompt therefore splits into **992 parallel positions and 32 recurrent positions**.

If vLLM has already processed 768 tokens, the remaining 256 still split into **224 parallel + 32 recurrent**. The actor derives the same boundary from the full prompt. If the first response score differs, compare the states after tokens 992 and 1,024. Agreement at 992 followed by divergence at 1,024 isolates the state handoff and final 32 recurrent steps.

## 4. Verifying alignment through training

### 4.1 From a small reproducer to a live update

We saved the sampled trajectory and held the weights, token IDs and response mask fixed. We changed one input condition at a time to find the first operator with identical inputs and different outputs.

1. **Reproduce with fewer layers.** Keep the affected layers, routes and state. Replay the same prefix with full prefill, chunked prefill and token-by-token decode.
2. **Restore all 40 layers and simulate the target parallel layout.** Compare local and reduced tensors separately. Test both sides of the sparse attention threshold. GSM8K reaches at most 1,152 tokens, so we also ran two steps with 8,192-token prompts. Both bitwise checks passed.
3. **Run the update on all eight NPUs.** After the optimizer step, publish the weights to both replicas. Spot-check first-layer weights on all eight workers and verify that the fused residual operator refreshed its cached normalization weights. Sample again at the new policy version and repeat both score checks.

![Reproducing a discrepancy, checking the full model and measuring performance after both comparisons pass](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-validation.svg)

*Figure 2. Replay the failing trajectory after each change. Once both score checks pass, compare fixed-length serving and online training separately. Apply reusable optimizations to the native baseline as well.*

### 4.2 Bitwise agreement across 100 GSM8K steps

**With alignment, `logpdiff_mean` was zero at every step.** Rollout and independent old-policy scoring matched bit for bit at all 88,359 valid response positions. The gradient-enabled actor forward pass matched the old policy at those same positions.

![GSM8K log-probability gap across 100 steps for Native + R3 and Aligned](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-logpdiff.svg)

*Figure 3. Light lines show each step’s mean absolute log-probability difference. Dark lines show the trailing 20-step mean. The overall means weight each step by its number of valid response tokens.*

With Native + R3, the two training passes also agreed. The difference appeared at the rollout boundary, where 53,566 of 92,307 positions differed and the token-weighted mean gap was **0.005983**.

### 4.3 End-to-end training time

**Mean step time was on par with Native + R3** over steps 2–99. We excluded startup and the final checkpoint step from both runs. The runs generated different response lengths, so rollout time alone cannot establish a throughput gain.

![GSM8K full training step, rollout generation and actor update times over steps 2–99](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-timing-actor.svg)

*Figure 4. Each panel shows seconds per step, with a trailing 10-step mean in bold. The two values above each panel are averages over the 98 measured steps. Rollout and actor updates are two components of the full step, which also includes old-policy scoring and weight synchronization.*

### 4.4 Higher training reward on the same GSM8K prompts

**Aligned produced 396 correct responses out of 800, compared with 263 for Native + R3.** Mean training reward rose from 0.32875 to 0.49500, a difference of **0.16625**. Over steps 51–100, the gap widened to **0.2150**, with mean rewards of 0.7000 for Aligned and 0.4850 for Native + R3.

![GSM8K reward curves and mean training rewards across all 100 steps, the last 50 and the last 10](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg)

*Figure 5. The shaded region covers steps 51–100. The dark curves show trailing 20-step means. The table uses the original step rewards and reports Aligned minus Native + R3. Each run sampled 800 responses to training prompts.*

The baseline stopped during the final checkpoint save. We rescored the eight saved responses from that batch and counted four correct answers. Across the first 99 fully logged steps, Aligned scored 393/792 and Native + R3 scored 259/792.

## 5. Rollout throughput and fixed-length inference

### 5.1 How rollout throughput recovered

We replayed the same two prompt batches on eight NPUs for each version. All four aligned versions passed both bitwise checks. The initial version generated 481.98 tokens/s. Fixing the sparse reduction order and restoring decode graph replay raised throughput from 710.17 to 1,587.36 tokens/s, the largest change between successive versions.

![Native rollout throughput and four aligned implementations tested on the same two prompt batches](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-throughput.svg)

*Figure 6. Each run generated 160 responses across two steps. Throughput is total output tokens divided by generation time. The dashed line marks the native baseline. The last two columns compare throughput with native and with the preceding aligned version.*

A single long request could force short requests in the same batch off the dense decode graph. With `FULL_DECODE_ONLY`, vLLM selected a dense, sparse or mixed graph by context length. The mixed graph let vLLM-Ascend dispatch sparse attention only for queries beyond the threshold.

The final version reached **1,657.51 tokens/s**, close to the native **1,631.54 tokens/s** on these two batches. Output lengths varied, so we also measured fixed-length requests.

### 5.2 Fixed-length inference on one TP4 replica

We held prompt order and output length fixed to compare the two inference configurations at the same concurrency.

| Input → output | Concurrency | Native | Aligned | Throughput loss |
|---|---:|---:|---:|---:|
| 1K → 2K | 32 | 2,188.76 | 2,114.74 | 3.38% |
| 1K → 2K | 64 | 3,523.54 | 3,456.68 | **1.90%** |
| 8K → 1K | 1 | 94.85 | 86.18 | 9.13% |
| 8K → 1K | 32 | 1,505.78 | 1,312.18 | 12.86% |
| 8K → 1K | 64 | 2,037.06 | 1,744.37 | **14.37%** |

*Table 3. Output tokens per second for one four-device replica. Both configurations disabled prefix caching. Each row uses one measured batch per configuration after warm-up with identical inputs and fixed output lengths. One K equals 1,024 tokens. Losses use unrounded throughput values.*

At concurrency 64, the gap grew from **1.90%** to **14.37%** on the longer prompts. These measurements isolate serving from actor updates and weight synchronization.

## 6. What the measurements cover

The GSM8K results measure training reward. We did not evaluate held-out accuracy. Because the runs sampled different responses and used different prefix-cache settings, we cannot attribute the full reward gain to numerical alignment.

The fixed-length benchmark used one measured batch per setting. The two workloads differ in both prompt and response length. To isolate the cost of sparse prefill, we would hold output length and concurrency fixed, vary prompt length and time prefill separately from decode.

## Appendix

### A. Metric definitions

- **`logpdiff_mean`** is the per-step mean absolute difference between rollout and recomputed old-policy log probabilities over valid response tokens. The overall log-probability gap in Figure 3 weights each step by its valid response token count.
- **Bitwise mismatches** count each valid response position once per comparison if the two FP32 log probabilities differ in any bit.
- **Reward and timing** use unsmoothed observations. The dark lines in Figures 3–5 use trailing means over the available steps, including the current step.
- **Throughput loss** is `(1 − aligned rate / native rate) × 100%`.

### B. Longer responses on DAPO-Math-17K

The [vLLM Day-0 report](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#zero-mismatch-rl) reported zero mismatches across 682,536 response tokens in 10 DAPO steps on NVIDIA GB200 GPUs. Our separate [Qwen4 Ascend experiment](https://github.com/vllm-project/zero-mismatch-rl/blob/f6c79dfad56bf897a0774ca5ed2ebc2ac5b62f9f/cases/qwen4-35b-a3b/ascend/README.md) used a 2,048-token response limit, compared with 128 on GSM8K. That allowed the prompt and response together to cross the sparse attention threshold.

Across 50 updates with 16 prompts and five responses per prompt, **both checks passed at all 6,357,616 valid response positions**. All eight rollout workers passed sampled weight checks at initialization and after each update. Native + R3 recorded 4,097,640 rollout-to-trainer mismatches in 6,470,834 positions. Its two trainer passes agreed throughout.
