---
layout: post
title: "Zero-Mismatch RL with Qwen4-35B-A3B on Ascend 950DT"
author: "Ciqing"
date: 2026-12-15 09:00:00 +0000
summary: "Qwen4-35B-A3B matched rollout and training log probabilities on Ascend 950DT. On GSM8K, the aligned run produced 133 more correct responses out of 800 with training step time on par with the baseline."
image: /assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg
social_image: /assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg
math: true
tags:
  - reinforcement-learning
  - qwen4
  - hardware
  - vllm-ascend
---

We trained Qwen4-35B-A3B on eight Ascend 950DT neural processing units (NPUs) using vLLM-Ascend for rollout and verl with FSDPTurbo for training. With the two engines aligned, the trainer selected experts independently and reproduced the rollout log probability of **every valid response token, bit for bit**, across two reinforcement learning (RL) experiments.

- **GSM8K.** The aligned run produced **133 more correct training responses** out of 800 than the baseline with expert routing replay (Native + R3). Mean reward rose from 0.32875 to 0.49500. **Average training step time was on par with Native + R3.**
- **DAPO-Math-17K.** Across 50 updates, both log-probability checks passed at all **6,357,616 valid response positions**. Mean training reward was 0.0445 higher with alignment.

The [vLLM Day-0 report](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#zero-mismatch-rl) showed zero mismatches over 682,536 tokens in 10 DAPO training steps on eight NVIDIA GB200 GPUs. On Ascend, we aligned how the two engines split prompts, carry recurrent state across those splits, and combine results across devices.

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

Independent recomputation matters. If the trainer reused the rollout scores, the first check would always pass. Both checks compare the single-precision (FP32) bit patterns of log probabilities at valid response positions. They do not test the full vocabulary or the gradients.

## 3. How we aligned vLLM-Ascend and the trainer

### Experimental setup

We used the same initial BF16 weights and prompt order for each pair of runs. **Native + R3** enabled Rollout Routing Replay (R3), so the trainer reused the expert choices recorded during rollout. **Aligned** disabled R3. The trainer selected experts independently using the same operator paths and reduction order as rollout.

Both experiments used group relative policy optimization (GRPO). The trainer used fully sharded data parallelism, expert parallelism and vocabulary parallelism, each across the same eight NPUs. We ran two rollout replicas, each using four-way tensor parallelism (TP4). Both experiments used chunked prefill, temperature 1.0, top-p 1.0 and a learning rate of 1 × 10⁻⁶.

| Training configuration | DAPO-Math-17K | GSM8K |
|---|---:|---:|
| Prompt batches scored per run | 50 | 100 |
| Prompts × responses per prompt | 16 × 5 | 2 × 4 |
| Prompt / response limits (tokens) | 1,024 / 2,048 | 1,024 / 128 |
| Kullback–Leibler loss coefficient | 0.01 | 0 |
| Seed | 42 | 100 |

*Table 1. Each run used the full 40-layer model. Native + R3 enabled prefix caching for route replay. Aligned disabled it. Each run sampled its own responses. For GSM8K, we count scored batches, including the final baseline batch described in Section 4.2.*

### 3.1 Matching prefill and decode

Qwen4 repeats a group of three Gated DeltaNet layers and one Qwen Sparse Attention (QSA) layer ten times. The 30 recurrent layers carry a fixed-size state. The 10 QSA layers read from a key–value cache.

**Recurrent state.** The last prompt position predicts the first response token. Both engines reserve that position for recurrent processing, even when the prompt length is a multiple of 32. With 1,024 input tokens, they process 992 in parallel chunks and 32 recurrently. At 1,025 tokens, the split becomes 1,024 plus 1.

With prefix caching and speculative decoding disabled, vLLM schedules intermediate prefill chunks on 32-token boundaries. vLLM-Ascend batches the aligned prefixes and passes each request’s final state to the recurrent operator for the remaining prompt and response tokens. The actor uses the unpadded prompt length to make the same split.

### 3.2 Aligning attention and distributed computation

**Sparse attention.** The FSDPTurbo actor runs the vLLM-Ascend indexer on its own hidden states. Both engines call `lightning_indexer` from Huawei’s Compute Architecture for Neural Networks (CANN) to select key blocks per request for sparse prompts and per query for responses. They also share the fused gated residual operator.

**Decode graphs.** vLLM selects a captured graph based on the sequence lengths in the batch. Requests up to 2,048 tokens use dense attention. Longer requests use sparse attention. A third graph handles mixed batches so that vLLM-Ascend runs sparse attention only on the rows that need it.

**Batch invariance.** We set `torch_npu.npu.set_deterministic_level(3)` in both engines. [TorchNPU Level 3](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-set_deterministic_level.md) requires CANN 9.2.0 or later. We ran the same request alone, in a mixed batch and after reordering, then restored request order and compared valid outputs bit for bit.

**Cross-device reductions.** For four-way tensor parallelism, vLLM matches the actor’s reduction order. It adds shard 0 to shard 2 and shard 1 to shard 3, rounds both sums to BF16, then adds them and rounds once more. For expert parallelism, both engines restore token order, apply routing weights and combine routed and shared expert outputs in a fixed order.

## 4. Training reward and log-probability agreement

### 4.1 Zero mismatches across 6,357,616 DAPO tokens

| Over 50 steps | Native + R3 | Aligned |
|---|---:|---:|
| Valid response tokens | 6,470,834 | 6,357,616 |
| Rollout vs. old-policy recomputation (mismatched tokens) | 4,097,640 | **0** |
| Old-policy recomputation vs. actor forward pass (mismatched tokens) | 0 | **0** |
| Mean of per-step `logpdiff_mean` | 0.008612 | **0** |
| Policy versions passing sampled weight checks | 51 / 51 | 51 / 51 |

*Table 2. Both comparisons use the same valid response tokens within each run. A token counts once per comparison if any bit of its FP32 log probability differs. We checked sampled weights on all eight rollout workers at initialization and after each of 50 updates.*

With R3, the two trainer passes agreed, yet rollout differed from old-policy scoring at **63.32%** of valid positions. After alignment, **`logpdiff_mean` was zero at every step**, and neither check found a single differing bit. A separate two-step run with 8,192-token prompts also passed both checks.

Mean DAPO training reward rose from **−0.1015 to −0.0570**. Over steps 26–50, the gap reached +0.0530. Average training step time was comparable over steps 2–50.

### 4.2 133 more correct responses on GSM8K

GSM8K gives a direct interpretation of the reward. We disabled thinking and awarded one point when the final numeric answer after `####` matched the reference, and zero otherwise. With eight responses per step, one more correct response raised the step reward by 0.125.

**Native + R3 scored 263/800 (32.875%) and Aligned scored 396/800 (49.500%).** That is a gain of **16.625 percentage points** on the training set. The baseline stopped during the final checkpoint save. We rescored its last eight saved responses and counted four correct answers. The first 99 logged steps alone gave 259/792 and 393/792, respectively.

![GSM8K training rewards and token log-probability differences over 100 steps](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg)

*Figure 2. Light lines show individual steps. Dark lines show the trailing 20-step mean, using all available steps at the start. Over the last 20 steps, mean reward was 0.55000 for Native + R3 and 0.69375 for Aligned. The lower panel compares rollout with old-policy recomputation.*

The baseline differed at 53,566 of 92,307 valid response positions, with a token-weighted mean absolute log-probability gap of 0.005983. **Aligned had zero mismatches at all 88,359 positions**, and `logpdiff_mean` stayed at zero for all 100 steps. The old-policy and actor passes agreed in both runs.

The reward gains describe these training runs. Different responses and cache settings prevent us from attributing the entire gain to alignment. We did not evaluate held-out GSM8K accuracy.

## 5. Training time and inference throughput

On GSM8K, **average training step time was on par with Native + R3** over steps 2–99, excluding startup and the final checkpoint step.

### Fixed-length inference on one TP4 replica

We held prompt order and output length fixed to compare the two inference configurations at the same concurrency.

| Input → output | Concurrency | Native | Aligned | Throughput loss |
|---|---:|---:|---:|---:|
| 1K → 2K | 32 | 2,188.76 | 2,114.74 | 3.38% |
| 1K → 2K | 64 | 3,523.54 | 3,456.68 | **1.90%** |
| 8K → 1K | 1 | 94.85 | 86.18 | 9.13% |
| 8K → 1K | 32 | 1,505.78 | 1,312.18 | 12.86% |
| 8K → 1K | 64 | 2,037.06 | 1,744.37 | **14.37%** |

*Table 3. Output tokens per second for one four-device replica. Both configurations disabled prefix caching. Each row uses one measured batch per configuration after warm-up with identical inputs and fixed output lengths. One K equals 1,024 tokens. Losses use unrounded throughput values.*

At concurrency 64, the aligned implementation retained **98.10%** of native throughput on the decode-heavy workload and **85.63%** on the long-prompt workload. These measurements isolate serving from actor updates and weight synchronization.

## 6. From a small reproducer to an eight-device run

We saved a failing trajectory and held the policy weights, token IDs and response mask fixed. Replaying one change at a time let us identify the first operator whose inputs matched but whose outputs differed.

1. **Reproduce with fewer layers.** Keep the affected layers, expert routes and recurrent state. For a mismatch on the first response token, check the final prompt position and the state passed from chunked prefill to recurrent decode.
2. **Restore the full model and simulate the target parallel layout.** Recreate sharding and reduction order. Vary batch composition and padding separately, then test sequence lengths on both sides of the 2,048-token attention boundary.
3. **Verify an update on all eight NPUs.** Run forward and backward passes, update the actor and publish the weights to both replicas. If scores diverge only after synchronization, compare checksums of the first layer’s sampled weights and check that each worker refreshed its derived parameters.

![Reproducing a discrepancy, checking the full model and measuring performance after both comparisons pass](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-validation.svg)

*Figure 3. After each fix, replay the original response and compare the old-policy scores with both rollout and the actor forward pass. Then measure fixed-length serving and online training separately. Test reusable optimizations on the native implementation as well.*

## Appendix: Metric definitions

- **`logpdiff_mean`** is the per-step mean absolute difference between rollout and recomputed old-policy log probabilities over valid response tokens. Table 2 averages DAPO steps equally. The overall log-probability gap in Figure 2 weights each step by its valid response token count.
- **Bitwise mismatches** count each valid response position once per comparison if the two FP32 log probabilities differ in any bit.
- **Reward and timing** use unsmoothed observations. Only the dark lines in Figure 2 use moving averages.
- **Throughput loss** is `(1 − aligned rate / native rate) × 100%`.
