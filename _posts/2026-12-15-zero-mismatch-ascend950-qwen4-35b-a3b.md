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

We trained Qwen4-35B-A3B on **eight neural processing units (NPUs) in a single Atlas 950 SuperPoD node**. vLLM-Ascend generated responses and verl with FSDPTurbo trained the policy on the same devices. With routing replay disabled, the trainer chose its own experts. Before each update, it reproduced the rollout log probability of **every valid response token, bit for bit**, across two reinforcement learning (RL) experiments.

> **Scope of the result.** We compared the sampled token’s single-precision (FP32) log probability at the same policy version and prefix. We checked rollout against independent old-policy scoring, then old-policy scoring against the actor’s gradient-enabled forward pass. These checks cover sampled tokens only. They do not establish equality of all vocabulary logits or gradients.

**TL;DR**

- **Training reward.** On GSM8K, the aligned run produced **133 more correct training responses out of 800** than the baseline with Rollout Routing Replay (Native + R3). Mean reward rose from 0.32875 to 0.49500. **Average training step time was on par with Native + R3.**
- **Numerical agreement.** Both checks passed at all **88,359** valid response positions over 100 GSM8K steps and **6,357,616** positions over 50 DAPO updates. On DAPO, routing replay alone left a rollout-to-trainer mismatch at 63.32% of baseline positions.
- **Inference throughput.** At concurrency 64, one aligned replica retained 98.10% of native output throughput for 1K input and 2K output, and 85.63% for 8K input and 1K output.

The [vLLM Day-0 report](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#zero-mismatch-rl) showed zero mismatches over 682,536 tokens in 10 DAPO training steps on eight NVIDIA GB200 GPUs. On Atlas 950 SuperPoD, we aligned how the engines split prompts, carry recurrent state across those splits and combine results across devices.

The [Qwen4 Ascend case in zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl/blob/f6c79dfad56bf897a0774ca5ed2ebc2ac5b62f9f/cases/qwen4-35b-a3b/ascend/README.md) documents the DAPO training setup, both log-probability checks and the fixed-length inference benchmark.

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

The first check compares vLLM’s `processed_logprobs` with scores the trainer computes independently. We average the absolute differences over valid response positions in the step to obtain `logpdiff_mean`. Copying rollout scores into the old-policy field would make this check pass by construction. The second check catches changes in the training forward pass when gradients are enabled.

**Why check bits as well as the mean?** Two adjacent FP32 values near −1 can differ by about 1.19 × 10⁻⁷. Their absolute difference prints as `0.000000` to six decimal places. We therefore count positions with different FP32 bit patterns separately for each check. A step passes only when both counts are zero.

## 3. How we aligned vLLM-Ascend and the trainer

### Experimental setup

We used the same initial bfloat16 (BF16) weights and prompt order for each pair of runs. **Native + R3** enabled Rollout Routing Replay (R3), so the trainer reused the expert choices recorded during rollout. **Aligned** disabled R3. The trainer selected experts independently using the same operator paths and reduction order as rollout.

Both experiments used group relative policy optimization (GRPO). The trainer used fully sharded data parallelism, expert parallelism and vocabulary parallelism, each across the same eight NPUs. Two rollout replicas used four-way tensor parallelism (TP4) each. Both experiments used chunked prefill, temperature 1.0, top-p 1.0 and a learning rate of 1 × 10⁻⁶.

| Training configuration | DAPO-Math-17K | GSM8K |
|---|---:|---:|
| Prompt batches scored per run | 50 | 100 |
| Prompts × responses per prompt | 16 × 5 | 2 × 4 |
| Prompt / response limits (tokens) | 1,024 / 2,048 | 1,024 / 128 |
| Kullback–Leibler loss coefficient | 0.01 | 0 |
| Seed | 42 | 100 |

*Table 1. Each run used the full 40-layer model. Native + R3 enabled prefix caching for route replay. Aligned disabled it. Each run sampled its own responses. For GSM8K, we count scored batches, including the final baseline batch described in Section 4.3.*

### 3.1 Which computations have to match?

Each of Qwen4’s ten layer groups contains three Gated DeltaNet layers followed by one Qwen Sparse Attention (QSA) layer. The recurrent layers carry state across prompt chunks. The attention layers select blocks from the key–value cache. The trainer must reconstruct both from its own inputs.

**Batch invariance.** We set `torch_npu.npu.set_deterministic_level(3)` in both engines. [TorchNPU Level 3](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-set_deterministic_level.md) requires CANN 9.2.0 or later. We ran the same request alone, in a mixed batch and after reordering, then restored request order and compared valid outputs bit for bit.

vLLM schedules requests. vLLM-Ascend maps those requests to operators in Huawei’s Compute Architecture for Neural Networks (CANN). The actor reuses the inference rules for local computation. For cross-device sums, vLLM follows the actor’s reduction order.

| Computation | What changed | What we compare |
|---|---|---|
| Gated residual | Both engines use the same fused CANN operator, with blocks of up to 128 rows for short prompts and decode. | The same row before and after rebatching. |
| Gated DeltaNet | Both engines split the unpadded prompt at the same 32-token boundary and pass each request’s state to recurrent decode. | State at the split and at the end of the prompt. |
| Sparse attention | The actor calls `lightning_indexer` on its own hidden states, using the visible prefix for each query. | Logical key blocks and their order as the context grows from 2,048 to 2,049 tokens. |
| Tensor and expert parallelism | vLLM rounds each pairwise sum to BF16 before the final sum, matching the actor. Expert outputs return to token order before weighted reduction. | Local sums, expert weights and merged outputs. |
| Token scoring | The actor applies the same vocabulary mask and calls vLLM-Ascend’s `compute_token_logprobs` on its own logits. | The sampled token’s FP32 log probability after normalization. |

*Table 2. Each check replays the same prefix and weights. The explicit reduction pairs shards (0, 2) and (1, 3). It applies to two-dimensional BF16 tensors with 6,144–8,192 rows and width 2,048 when quantized reduction is disabled.*

### 3.2 Tracing the first response token

Consider a 1,024-token prompt. Both engines reserve at least the last prompt position for recurrent processing because it predicts the first response token. For a prompt of length `L`, both engines round `L − 1` down to the nearest multiple of 32. That gives **992 positions in parallel and 32 recurrently**.

Suppose vLLM has already scheduled 768 tokens. The final 256 positions still split into **224 parallel + 32 recurrent**. vLLM-Ascend retrieves the state for that request, batches the parallel work with other requests and hands each final state to the recurrent operator. The actor computes the same split from the full prompt length.

If the first response score differs, compare the states after token 992. If those match, compare them again after token 1,024. A difference there narrows the search to the last 32 recurrent positions and the state handoff. If the states still match, continue through the remaining layers and the scoring head.

## 4. Verifying alignment through training

### 4.1 From a small reproducer to a live update

We saved the sampled trajectory and held the weights, token IDs and response mask fixed. We changed one input condition at a time to find the first operator with identical inputs and different outputs.

1. **Reproduce with fewer layers.** Keep the affected layers, routes and state. Replay the same prefix with full prefill, chunked prefill and token-by-token decode.
2. **Restore all 40 layers and simulate the target parallel layout.** Compare local and reduced tensors separately. Test both sides of the sparse attention threshold. GSM8K reaches at most 1,152 tokens, so we also ran two steps with 8,192-token prompts. Both bitwise checks passed.
3. **Run the update on all eight NPUs.** After the optimizer step, publish the weights to both replicas. Spot-check first-layer weights on all eight workers and verify that the fused residual operator refreshed its cached normalization weights. Sample again at the new policy version and repeat both score checks.

![Reproducing a discrepancy, checking the full model and measuring performance after both comparisons pass](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-validation.svg)

*Figure 2. Replay the failing trajectory after each change. Once both score checks pass, compare fixed-length serving and online training separately. Apply reusable optimizations to the native baseline as well.*

### 4.2 Zero mismatches across 6,357,616 DAPO tokens

| Over 50 steps | Native + R3 | Aligned |
|---|---:|---:|
| Valid response tokens | 6,470,834 | 6,357,616 |
| Rollout vs. old-policy recomputation (mismatched tokens) | 4,097,640 | **0** |
| Old-policy recomputation vs. actor forward pass (mismatched tokens) | 0 | **0** |
| Mean of per-step `logpdiff_mean` | 0.008612 | **0** |
| Policy versions passing sampled weight checks | 51 / 51 | 51 / 51 |

*Table 3. Both comparisons use the same valid response tokens within each run. A token counts once per comparison if any bit of its FP32 log probability differs. We checked sampled weights on all eight rollout workers at initialization and after each of 50 updates.*

With R3, the two trainer passes agreed, yet rollout differed from old-policy scoring at **63.32%** of valid positions. After alignment, **`logpdiff_mean` was zero at every step**, and neither check found a single differing bit.

![Per-step log-probability gap and trailing mean training reward over 50 DAPO steps](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/02-training.svg)

*Figure 3. The top panel shows the mean absolute log-probability gap between rollout and old-policy scoring at each step. The bottom panel shows mean training reward over the latest five steps, using the available steps at the start.*

Mean DAPO training reward rose from **−0.1015 to −0.0570**. Over steps 26–50, the gap reached +0.0530. Average training step time was comparable over steps 2–50.

### 4.3 133 more correct responses on GSM8K

GSM8K gives a direct interpretation of the reward. We disabled thinking and awarded one point when the final numeric answer after `####` matched the reference, and zero otherwise. With eight responses per step, one more correct response raised the step reward by 0.125.

**Native + R3 scored 263/800 (32.875%) and Aligned scored 396/800 (49.500%).** That is a gain of **16.625 percentage points** on the training set. The baseline stopped during the final checkpoint save. We rescored its last eight saved responses and counted four correct answers. The first 99 logged steps alone gave 259/792 and 393/792, respectively.

![GSM8K training rewards and token log-probability differences over 100 steps](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg)

*Figure 4. Light lines show individual steps. Dark lines show the trailing 20-step mean, using all available steps at the start. Over the last 20 steps, mean reward was 0.55000 for Native + R3 and 0.69375 for Aligned. The lower panel compares rollout with old-policy recomputation.*

The baseline differed at 53,566 of 92,307 valid response positions, with a token-weighted mean absolute log-probability gap of 0.005983. **Aligned had zero mismatches at all 88,359 positions**, and `logpdiff_mean` stayed at zero for all 100 steps. The old-policy and actor passes agreed in both runs.

## 5. Training time and inference throughput

On GSM8K, **average training step time was on par with Native + R3** over steps 2–99, excluding startup and the final checkpoint step.

### 5.1 How rollout throughput recovered

We replayed the same two prompt batches on eight NPUs for each version. All four aligned versions passed both bitwise checks. The initial version generated 481.98 tokens/s. The largest gain came when we fixed the sparse reduction order and restored decode graph replay.

![Native rollout throughput and four aligned implementations tested on the same two prompt batches](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-throughput.svg)

*Figure 5. Each run generated 160 responses across two steps. Throughput is total output tokens divided by generation time. The dashed line marks the native baseline. The last two columns compare throughput with native and with the preceding aligned version.*

We passed preallocated output slices to the existing CANN gated residual operator, avoiding per-block allocation and concatenation. With `FULL_DECODE_ONLY`, vLLM replayed a dense, sparse or mixed decode graph according to the batch. Finally, vLLM-Ascend batched prompt prefixes and ran sparse attention only on the rows that needed it. The final version reached **1,657.51 tokens/s**, close to the native **1,631.54 tokens/s** on these two batches. Output lengths varied, so we also measured fixed-length requests.

### 5.2 Fixed-length inference on one TP4 replica

We held prompt order and output length fixed to compare the two inference configurations at the same concurrency.

| Input → output | Concurrency | Native | Aligned | Throughput loss |
|---|---:|---:|---:|---:|
| 1K → 2K | 32 | 2,188.76 | 2,114.74 | 3.38% |
| 1K → 2K | 64 | 3,523.54 | 3,456.68 | **1.90%** |
| 8K → 1K | 1 | 94.85 | 86.18 | 9.13% |
| 8K → 1K | 32 | 1,505.78 | 1,312.18 | 12.86% |
| 8K → 1K | 64 | 2,037.06 | 1,744.37 | **14.37%** |

*Table 4. Output tokens per second for one four-device replica. Both configurations disabled prefix caching. Each row uses one measured batch per configuration after warm-up with identical inputs and fixed output lengths. One K equals 1,024 tokens. Losses use unrounded throughput values.*

At concurrency 64, the gap grew from **1.90%** to **14.37%** on the longer prompts. These measurements isolate serving from actor updates and weight synchronization.

## 6. What the measurements cover

Within each experiment, the two runs started from the same weights and saw the same prompts, but sampled their own responses and used different prefix-cache settings. We cannot attribute the full reward difference to numerical alignment. Both reward comparisons use training data. We did not measure held-out accuracy.

The fixed-length benchmark used one measured batch per setting. The two workloads change both prompt and response length. To isolate the cost of sparse prefill, we would hold output length and concurrency fixed, vary prompt length and time prefill separately from decode.

## Appendix: Metric definitions

- **`logpdiff_mean`** is the per-step mean absolute difference between rollout and recomputed old-policy log probabilities over valid response tokens. Table 3 averages DAPO steps equally. The overall log-probability gap in Figure 4 weights each step by its valid response token count.
- **Bitwise mismatches** count each valid response position once per comparison if the two FP32 log probabilities differ in any bit.
- **Reward and timing** use unsmoothed observations. The reward curves in Figure 3 and the dark lines in Figure 4 use trailing means.
- **Throughput loss** is `(1 − aligned rate / native rate) × 100%`.
