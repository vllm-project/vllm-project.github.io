---
layout: post
title: "Zero-Mismatch RL with Qwen4-35B-A3B on Ascend 950DT"
author: "Ciqing"
date: 2026-12-15 09:00:00 +0000
summary: "Qwen4-35B-A3B matched rollout and training log probabilities on Ascend 950DT. On GSM8K, the aligned run produced 133 more correct responses out of 800 with a 0.38% difference in step time."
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

- **GSM8K.** The aligned run produced **133 more correct training responses** out of 800 than the baseline with expert routing replay (Native + R3). Mean reward rose from 0.32875 to 0.49500. Average training step time was nearly unchanged at **37.35 s for Native + R3 and 37.21 s for Aligned**.
- **DAPO-Math-17K.** Across 50 updates, both log-probability checks passed at all **6,357,616 valid response positions**. Mean training reward was 0.0445 higher with alignment.

The [vLLM Day-0 report](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#zero-mismatch-rl) showed zero mismatches over 682,536 tokens in 10 DAPO training steps on eight NVIDIA GB200 GPUs. On Ascend, we aligned how the two engines split prompts, carry recurrent state across those splits, and combine results across devices.

[Qwen4 on Ascend 950DT · DAPO recipe and fixed-length benchmarks](https://github.com/vllm-project/zero-mismatch-rl/blob/f6c79dfad56bf897a0774ca5ed2ebc2ac5b62f9f/cases/qwen4-35b-a3b/ascend/README.md)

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

The [trainer’s `old` hook](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/trainer/ppo/v1/trainer_base.py#L1662-L1666) and [actor loss hook](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/workers/utils/losses.py#L136-L137) use the [same comparison function](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py) to compare single-precision (FP32) bit patterns at valid response positions. The checks cover sampled tokens under the same policy version, prefix and scoring rules. They do not establish equality across the entire vocabulary or between gradients.

## 3. How we aligned vLLM-Ascend and the trainer

### Experimental setup

We compared two configurations on each dataset using the same initial BF16 weights and prompt order. **Native + R3** enabled [Rollout Routing Replay (R3)](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/transfer_to_npu_guide.html#general-routing-stability-solution-for-large-moe-models). The trainer replayed the experts selected by the rollout engine. **Aligned** disabled R3. The trainer computed routes independently using the same operator paths and reduction order as rollout.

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

[Qwen4’s 40 layers](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#model-architecture) repeat a pattern of three Gated DeltaNet layers followed by one Qwen Sparse Attention (QSA) layer. The 30 recurrent layers carry a fixed-size state. The 10 QSA layers read from a key–value cache. Each path needs a different consistency check.

**Recurrent state.** The last prompt position predicts the first response token. Both engines reserve that position for recurrent processing, even when the prompt length is a multiple of 32. With 1,024 input tokens, they process 992 in parallel chunks and 32 recurrently. At 1,025 tokens, the split becomes 1,024 plus 1.

The [vLLM scheduler](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/vllm/v1/core/sched/scheduler.py#L684-L691) aligns intermediate prefill cuts to 32 tokens when prefix caching and speculative decoding are off. [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py#L119-L161) batches the prefixes and writes each final state to its request’s slot. The actor computes the [same boundary calculation](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py#L14-L16) from the unpadded prompt length.

### 3.2 Aligning attention and distributed computation

**Sparse attention.** The [FSDPTurbo actor](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) reuses the vLLM-Ascend indexer with its own hidden states. Both engines call `lightning_indexer` from Huawei’s Compute Architecture for Neural Networks (CANN), selecting key blocks per request for sparse prompts and per query for responses. They also share the fused gated residual operator.

**Decode graphs.** vLLM [selects a captured graph](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_decode_classes.py) using the sequence lengths in the batch. Up to 2,048 tokens, all rows use dense attention. Longer sequences use the sparse path. For mixed batches, vLLM-Ascend runs sparse attention only on the rows that need it.

**Batch invariance.** We set `torch_npu.npu.set_deterministic_level(3)` in both engines. [TorchNPU Level 3](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-set_deterministic_level.md) requires CANN 9.2.0 or later. We ran the same request alone, in a mixed batch and after reordering, then restored request order and compared valid outputs bit for bit.

**Distributed computation.** In vLLM’s explicit four-way tensor-parallel reduction, both engines use the same reduction tree and round partial sums to BF16 at the same points. When expert outputs return, we restore token order, apply routing weights and combine routed and shared expert outputs in a fixed order.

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

With R3, the two trainer passes agreed, yet [rollout differed from old-policy scoring](https://github.com/vllm-project/zero-mismatch-rl/blob/f6c79dfad56bf897a0774ca5ed2ebc2ac5b62f9f/cases/qwen4-35b-a3b/ascend/README.md#two-boundary-verification) at **63.32%** of valid positions. After alignment, **`logpdiff_mean` was zero at every step**, and neither check found a single differing bit. A separate two-step run with 8,192-token prompts also passed both checks.

Mean DAPO training reward rose from **−0.1015 to −0.0570**. Over steps 26–50, the gap reached +0.0530. Average training step time was comparable over steps 2–50.

### 4.2 133 more correct responses on GSM8K

GSM8K gives a direct interpretation of the reward. We disabled thinking and awarded one point when the final numeric answer after `####` matched the reference, and zero otherwise. With eight responses per step, one more correct response raised the step reward by 0.125.

**Native + R3 scored 263/800 (32.875%) and Aligned scored 396/800 (49.500%).** That is a gain of **16.625 percentage points** on the training set. The baseline stopped during the final checkpoint save. We rescored its last eight saved responses and counted four correct answers. The first 99 logged steps alone gave 259/792 and 393/792, respectively.

![GSM8K training rewards and token log-probability differences over 100 steps](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/gsm8k-reward.svg)

*Figure 2. Light lines show individual steps. Dark lines show the trailing 20-step mean, using all available steps at the start. Over the last 20 steps, mean reward was 0.55000 for Native + R3 and 0.69375 for Aligned. The lower panel compares rollout with old-policy recomputation.*

The baseline differed at 53,566 of 92,307 valid response positions, with a token-weighted mean absolute log-probability gap of 0.005983. **Aligned had zero mismatches at all 88,359 positions**, and `logpdiff_mean` stayed at zero for all 100 steps. The old-policy and actor passes agreed in both runs.

The reward gains describe these training runs. Different responses and cache settings prevent us from attributing the entire gain to alignment. We did not evaluate held-out GSM8K accuracy.

## 5. Training time and inference throughput

### 5.1 Nearly unchanged time per GSM8K step

We compared log steps 2–99 in both runs, excluding startup and the final checkpoint step. Mean training step time changed by **−0.38%**, from 37.352 to 37.208 seconds. Rollout took 0.901 seconds less per step, while weight synchronization took 0.689 seconds more and actor updates took 0.082 seconds more.

Responses averaged 115.50 tokens for Native + R3 and 110.31 for Aligned. This difference affects rollout time. Training throughput, including prompt and response tokens, averaged 5.877 and 5.804 tokens/s per NPU, respectively (−1.24%).

### 5.2 Fixed-length inference on one TP4 replica

To control for response length, we ran a [fixed-length serving benchmark](https://github.com/vllm-project/zero-mismatch-rl/blob/f6c79dfad56bf897a0774ca5ed2ebc2ac5b62f9f/cases/qwen4-35b-a3b/ascend/recipe.md#fixed-length-rollout-benchmark) with the same ordered prompts in both configurations.

| Input → output | Concurrency | Native | Aligned | Throughput loss |
|---|---:|---:|---:|---:|
| 1K → 2K | 32 | 2,188.76 | 2,114.74 | 3.38% |
| 1K → 2K | 64 | 3,523.54 | 3,456.68 | **1.90%** |
| 8K → 1K | 1 | 94.85 | 86.18 | 9.13% |
| 8K → 1K | 32 | 1,505.78 | 1,312.18 | 12.86% |
| 8K → 1K | 64 | 2,037.06 | 1,744.37 | **14.37%** |

*Table 3. Output tokens per second for one four-device replica. Both configurations disabled prefix caching. Each row uses one measured batch per configuration after warm-up with identical inputs and fixed output lengths. One K equals 1,024 tokens. Losses use unrounded rates from the [serving measurements](https://github.com/vllm-project/zero-mismatch-rl/blob/f6c79dfad56bf897a0774ca5ed2ebc2ac5b62f9f/cases/qwen4-35b-a3b/ascend/README.md#rollout-cost-ascend-950dt).*

At concurrency 64, the aligned implementation retained **98.10%** of native throughput on the decode-heavy workload and **85.63%** on the long-prompt workload. These measurements isolate serving from actor updates and weight synchronization.

## 6. From a small reproducer to an eight-device run

We saved a failing trajectory and held the policy weights, token IDs and response mask fixed. Replaying one change at a time let us identify the first operator whose inputs matched but whose outputs differed.

1. **Reproduce with fewer layers.** Keep the affected layers, expert routes and recurrent state. For a mismatch on the first response token, check the final prompt position and the state passed from chunked prefill to recurrent decode.
2. **Restore the full model and simulate the target parallel layout.** Recreate sharding and reduction order. Vary batch composition and padding separately, then test sequence lengths on both sides of the 2,048-token attention boundary.
3. **Verify an update on all eight NPUs.** Run forward and backward passes, update the actor and publish the weights to both replicas. If a difference first appears after synchronization, check the policy version and derived weights on each worker before tracing operators again.

![Reproducing a discrepancy, checking the full model and measuring performance after both comparisons pass](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-validation.svg)

*Figure 3. After each fix, replay the original response and compare the old-policy scores with both rollout and the actor forward pass. Then measure fixed-length serving and online training separately. Test reusable optimizations on the native implementation as well.*

## Appendix: Metric definitions

- **`logpdiff_mean`** is the per-step mean absolute difference between rollout and recomputed old-policy log probabilities over valid response tokens. Table 2 averages DAPO steps equally. The overall log-probability gap in Figure 2 weights each step by its valid response token count.
- **Bitwise mismatches** count each valid response position once per comparison if the two FP32 log probabilities differ in any bit.
- **Reward and timing** use unsmoothed observations. Only the dark lines in Figure 2 use moving averages.
- **Throughput loss** is `(1 − aligned rate / native rate) × 100%`.
