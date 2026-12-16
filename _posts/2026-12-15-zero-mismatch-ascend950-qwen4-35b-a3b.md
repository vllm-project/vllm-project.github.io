---
layout: post
title: "Zero-Mismatch RL with Qwen4-35B-A3B on Ascend 950DT"
author: "Ciqing"
date: 2026-12-15 09:00:00 +0000
summary: "vLLM-Ascend and the Qwen4 trainer matched log probabilities bit for bit across 6,357,616 response tokens in 50 DAPO steps on Ascend 950DT, with expert routing replay disabled."
image: /assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/02-training.svg
social_image: /assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/02-training.svg
math: true
tags:
  - reinforcement-learning
  - qwen4
  - hardware
  - vllm-ascend
---

**[Code and reproduction guide](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md)** · [Ascend results](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/README.md)

We trained Qwen4-35B-A3B on eight Ascend 950DT neural processing units (NPUs) using vLLM-Ascend for rollout and verl with FSDPTurbo for training. Across **50 reinforcement learning (RL) steps on DAPO math prompts**, the two engines produced **bitwise-identical log probabilities for all 6,357,616 valid response tokens**. The trainer selected experts independently. Both pre-update checks passed at every step, with `logpdiff_mean = 0`.

The [vLLM Day-0 report](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#zero-mismatch-rl) showed zero mismatches over 682,536 tokens in 10 DAPO training steps on eight NVIDIA GB200 GPUs. On Ascend, we aligned how the two engines split prompts, carry recurrent state across those splits, and combine results across devices.

- **Training reward** averaged 0.0445 higher in the aligned run than in the baseline with expert routing replay (Native + R3).
- **Inference throughput** depended on sequence length. At concurrency 64, the aligned implementation retained 98.10% of native throughput for 1K input and 2K output, and 85.63% for 8K input and 1K output.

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

*Figure 1. Check A compares rollout with the old policy. Check B compares the old policy with the actor. After each update, both rollout replicas load the new weights.*

The [trainer’s `old` hook](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/trainer/ppo/v1/trainer_base.py#L1662-L1666) and [actor loss hook](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/workers/utils/losses.py#L136-L137) use the [same comparison function](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py) to compare single-precision (FP32) bit patterns at valid response positions. The checks cover sampled tokens under the same policy version, prefix and scoring rules. They do not establish equality across the entire vocabulary or between gradients.

## 3. How we aligned vLLM-Ascend and the trainer

### Experimental setup

Both runs started from the same BF16 weights and used identical prompt batches. **Native + R3** enabled [Rollout Routing Replay (R3)](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/transfer_to_npu_guide.html#general-routing-stability-solution-for-large-moe-models). The trainer reused the expert choices recorded during rollout. Routing replay leaves differences in operator implementations and rounding order unresolved. **Aligned** disabled R3 and let the trainer compute its own routes.

| Component | Configuration |
|---|---|
| Model and hardware | Qwen4-35B-A3B, all 40 layers, BF16 weights, one node with 8 Ascend 950DT NPUs |
| Trainer | verl with fully sharded data parallelism (FSDP), expert parallelism (EP), and vocabulary parallelism (VP), each of degree 8 |
| Rollout | vLLM scheduling and vLLM-Ascend execution. Two replicas, each with tensor parallelism (TP) of 4 and pipeline parallelism of 1 |
| Workload | DAPO math prompts, 16 prompts per step, 5 responses per prompt, 80 responses per step for 50 steps |
| Length limits | Up to 1,024 prompt tokens and 2,048 response tokens |
| Sampling and scoring | Temperature 1.0, top-p 1.0, `processed_logprobs`, chunked prefill, `FULL_DECODE_ONLY` graphs |
| Optimization | Learning rate 1 × 10⁻⁶, Kullback–Leibler (KL) divergence loss coefficient 0.01, seed 42 |

*Table 1. Both runs used the same eight devices sequentially. The training parallelism groups shared those devices. Native + R3 used prefix caching as required by the replay connector. Aligned disabled it. Each run sampled its own responses.*

### 3.1 Matching prefill and decode

[Qwen4’s 40 layers](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#model-architecture) repeat a pattern of three Gated DeltaNet layers followed by one Qwen Sparse Attention (QSA) layer. The 30 recurrent layers carry a fixed-size state. The 10 QSA layers read from a key–value cache. Each path needs a different consistency check.

**Recurrent state.** The last prompt position predicts the first response token. Both engines reserve that position for recurrent processing, even when the prompt length is a multiple of 32. With 1,024 input tokens, they process 992 in parallel chunks and 32 recurrently. At 1,025 tokens, the split becomes 1,024 plus 1.

The [vLLM scheduler](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/vllm/v1/core/sched/scheduler.py#L684-L691) aligns intermediate prefill cuts to 32 tokens when prefix caching and speculative decoding are off. [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py#L119-L161) batches the prefixes and writes each final state to its request’s slot. The actor computes the [same boundary calculation](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py#L14-L16) from the unpadded prompt length.

### 3.2 Aligning attention and distributed computation

**Sparse attention.** The [FSDPTurbo actor](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) reuses the vLLM-Ascend indexer with its own hidden states. Both engines call `lightning_indexer` from Huawei’s Compute Architecture for Neural Networks (CANN), selecting key blocks per request for sparse prompts and per query for responses. They also share the fused gated residual operator.

**Batch invariance.** We set `torch_npu.npu.set_deterministic_level(3)` in both engines. [TorchNPU Level 3](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-set_deterministic_level.md) requires CANN 9.2.0 or later. We ran the same request alone, in a mixed batch and after reordering, then restored request order and compared valid outputs bit for bit.

**Distributed computation.** For the tensor shapes in Table 4, both engines use the same tensor-parallel reduction tree and round partial sums to BF16 at the same points. When expert outputs return, we restore token order, apply routing weights and combine routed and shared expert outputs in a fixed order.

## 4. Results over 50 DAPO steps

### 4.1 Zero mismatches at both checks

| Over 50 steps | Native + R3 | Aligned |
|---|---:|---:|
| Valid response tokens | 6,470,834 | 6,357,616 |
| A. Rollout vs. old-policy mismatches | 4,097,640 | **0** |
| B. Old-policy vs. actor mismatches | 0 | **0** |
| Mean of per-step `logpdiff_mean` | 0.008612 | **0** |
| Policy versions passing sampled weight checks | 51 / 51 | 51 / 51 |

*Table 2. A and B cover the same positions within each run. We checked sampled weights on all eight rollout workers at initialization and after each of 50 updates.*

With R3, the two trainer passes agreed, yet [rollout differed from old-policy scoring](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/README.md#what-the-checks-measure) at **63.32%** of valid positions. After alignment, **`logpdiff_mean` was zero at every step**, and neither check found a single differing bit. A separate two-step run with 8,192-token prompts also passed both checks.

### 4.2 Training reward averaged 0.0445 higher

![Log-probability differences and training reward over all 50 steps](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/02-training.svg)

*Figure 2. The top panel shows the per-step mean absolute log-probability difference. The bottom panel uses a trailing five-step reward average, with shorter windows for steps 1–4. The downloadable metrics contain the raw rewards.*

Mean reward was **−0.1015** for Native + R3 and **−0.0570** for Aligned. Over steps 26–50, the gap grew to **+0.0530**. Aligned scored higher on eight of the last ten steps. The runs sampled different responses and used different cache settings, so this comparison cannot isolate the effect of alignment or establish better held-out accuracy.

## 5. Performance results

Across steps 2–50, **average online training step time was on par with Native + R3**.

On the same two prompt batches, aligned rollout reached **1,657.51 tokens/s** versus **1,631.54 tokens/s** for native rollout, a 1.59% increase.

![Output throughput for native rollout and four successive aligned implementations](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/03-throughput.svg)

*Figure 3. All four aligned versions passed both checks on the same two prompt batches. Rates include warm-up and count actual output tokens across 160 responses. The dashed line is native throughput.*

In the [fixed-length benchmark](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md#fixed-length-rollout-benchmark) at concurrency 64, throughput fell by **1.90%** for 1K input and 2K output and by **14.37%** for 8K input and 1K output.

| Input → output | Concurrency | Native | Aligned | Throughput loss |
|---|---:|---:|---:|---:|
| 1K → 2K | 32 | 2,188.76 | 2,114.74 | 3.38% |
| 1K → 2K | 64 | 3,523.54 | 3,456.68 | **1.90%** |
| 8K → 1K | 1 | 94.85 | 86.18 | 9.13% |
| 8K → 1K | 32 | 1,505.78 | 1,312.18 | 12.86% |
| 8K → 1K | 64 | 2,037.06 | 1,744.37 | **14.37%** |

*Table 3. Output tokens per second for one four-device replica at matched concurrency. One K equals 1,024 tokens. Losses use unrounded rates and the native inference baseline. See [batch timings](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/README.md#fixed-length-rollout-time).*

## 6. Iterating with MindSpeed-Agent

[MindSpeed-Agent](https://gitcode.com/Ascend/MindSpeed-Agent) gives coding agents a library of workflows for Ascend NPU development. Developers use these skills to port models, tune training and inference, optimize operators and deploy models. Each skill describes what to capture, which tests to run and how to decide whether a change worked.

For Qwen4, we used the [train–inference consistency skill](https://gitcode.com/wangxiaoxin-sherie/MindSpeed-Agent/tree/ca3a671e610bc08dc749ed52c9f7ff5674106728/skills/rl-model-skills/alignment/train-inference-consistency) to replay a failing response with the policy weights, token IDs and response mask held fixed. We varied one factor at a time, such as batch composition or the prefill split, then traced the first operator whose inputs matched but whose outputs differed.

![A reduced reproducer, a full-model parallel replay, and validation on the original topology](/assets/figures/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/04-skill.svg)

*Figure 4. Reproduce the mismatch with fewer layers, restore full weights and simulate the target parallel layout, then check a complete update on the original eight devices.*

For example, a mismatch at the first response token calls for checking the prompt boundary in vLLM, the request’s state slot in vLLM-Ascend and the state passed to the CANN operator. After a fix, we replayed the same response and repeated checks A and B before timing the change. We also tested reusable optimizations on the native path to keep the comparison fair.

### Verify the results

Download [verify.py](/blog-assets/repro/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/verify.py) with [metrics.csv](/blog-assets/repro/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/metrics.csv), [rollout.csv](/blog-assets/repro/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/rollout.csv), [rollout-stages-v33.csv](/blog-assets/repro/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/rollout-stages-v33.csv) and [audit.json](/blog-assets/repro/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/audit.json). Run `python verify.py` to recompute the exported metrics. Token totals, weight checks and two phase timings come from the audit summary. Raw tensors are excluded.

Download [parity.py](/blog-assets/repro/2026-12-15-zero-mismatch-ascend950-qwen4-35b-a3b/parity.py) and run `python parity.py` to see why a one-bit difference can print as `0.000000`. Both scripts use only the Python 3 standard library.

## Appendix

### A. Metric definitions

- **`logpdiff_mean`** is `training/rollout_logprobs_diff_mean`, the mean absolute difference at check A over valid response positions. The run average weights each step equally.
- **Bitwise mismatches** count unequal FP32 encodings separately at A and B.
- **Reward** averages raw `critic/rewards/mean` values. Only the plot uses smoothing.
- **Throughput loss** is `(1 − aligned rate / native rate) × 100%`.

### B. Source revisions and an Ascend smoke test

The [Qwen4 Ascend recipe in PR #14](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md) covers [training settings and checks](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md#configuration-and-checks), [implementation changes](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md#what-changed-in-the-measured-implementation) and [mismatch diagnosis](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md#where-to-investigate-a-mismatch). Measurements came from snapshot `1ae6be46`. The four split repositories passed the source check but have not been retrained together.

| Component and revision | Where to inspect the computation |
|---|---|
| [vLLM · 4bd9008a](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/vllm/distributed/parallel_state.py#L769-L773) | The shape guard selects [pairwise BF16 reduction](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_tp_pairwise.py#L9-L27). [Graph selection](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_decode_classes.py#L71-L81) uses the actual sequence lengths. |
| [vLLM-Ascend · 7f70843d](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py) | `prefix_length` and `packet_forward` control the recurrent boundary. [`_dispatch_qsa`](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/vllm_ascend/models/qwen4_exp/qsa.py#L891-L980) chooses which rows need sparse attention. |
| [FSDPTurbo · 49ad3d20](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) | The actor selects dense indices through 2,048 positions and uses the inference indexer for the sparse path. |
| [verl · b5c15d4e](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py) | `capture` applies the response mask and compares FP32 bit patterns at the two pre-update hooks. |

*Table 4. These are source revisions for review. The four-way pairwise branch requires a two-dimensional BF16 tensor with 2,048 columns and 6,144–8,192 rows, with quantized reduction disabled.*

<details markdown="1">
<summary>Show the source check and two-step Ascend launch commands</summary>

Follow the [versioned setup guide](https://github.com/verl-project/verl-ascend-recipe/blob/36b31ef1a75c6a65283bf439a5de91d5608a13e7/Zero-Mismatch-RL-Training/Qwen4-35B-A3B/README.md) to fetch the four repositories as sibling directories. Run this source check from their parent directory before building the runtime.

```bash
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$PWD/aligned-runtime" --check-only
```

After building the runtime and setting `PYTHONPATH`, export paths for the full BF16 checkpoint, [converted DAPO training data](https://github.com/vllm-project/zero-mismatch-rl/blob/c8a8271409304fcce0490f9bf65e2b07763bc70f/cases/qwen4-35b-a3b/ascend/recipe.md#training-data) and validation file. Configure the math reward function for the [launcher](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/run_qwen4.sh) and use a directory shared by all workers.

```bash
set -eu
: "${MODEL_PATH:?Set MODEL_PATH}" "${TRAIN_FILE:?Set TRAIN_FILE}" "${TEST_FILE:?Set TEST_FILE}"
export MODEL_PATH TRAIN_FILE TEST_FILE
Q4_EXACT_EVIDENCE="$(mktemp -d "$PWD/q4-check.XXXXXXXX")"
export Q4_EXACT_EVIDENCE
touch "$Q4_EXACT_EVIDENCE/FAIL_ON_NONZERO"
GEN_TP=4 GEN_PP=1 FSDP_SIZE=8 EP_SIZE=8 VP_SIZE=8 \
TRAIN_BATCH_SIZE=16 ROLLOUT_N=5 TOTAL_TRAINING_STEPS=2 \
MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048 \
  bash verl/run_qwen4.sh actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0
```

Require 80 distinct responses per step in each phase, matching valid positions and zero `bad` counts in both `Q4_EXACT old` and `Q4_EXACT update`. If the update records omit step numbers, match old scores and mask positions. Missing or ambiguous matches invalidate the check. Keep token-level evidence private.

</details>

### References

- [Qwen4-35B-A3B on vLLM: Day-0 Support](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) describes the model architecture and a separate NVIDIA GB200 experiment.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) explains batch invariance and floating-point reduction order.
- [verl’s guide to routing stability in MoE models](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/transfer_to_npu_guide.html#general-routing-stability-solution-for-large-moe-models) distinguishes R2 from R3.
- [TorchNPU’s deterministic level API](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-set_deterministic_level.md) documents batch consistency and CANN requirements.
