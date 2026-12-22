---
layout: post
title: "Bitwise on-policy RL for Qwen3-Omni in verl-omni"
author: "Chenrui Gao"
summary: "On Qwen3-Omni, the actor and vLLM-Omni assigned different log-probs to 29,259 of 32,768 tokens before the first update. With true_on_policy enabled, all 229,376 matched over seven steps."
image: /assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/hero.png
social_image: /assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/hero.png
tags:
  - reinforcement-learning
  - vllm-omni
  - kernels
---

With `true_on_policy` enabled, the Qwen3-Omni thinker in [verl-omni](https://github.com/verl-project/verl-omni) reproduced all 229,376 token log-probabilities recorded by [vLLM-Omni](https://github.com/vllm-project/vllm-omni) over seven steps of low-rank adaptation (LoRA). Mean step time on two H20 GPUs increased from 29.37 to 34.18 seconds.

In on-policy reinforcement learning, the old policy in the loss is the policy that generated the data. In practice, a single policy often has two implementations. vLLM-Omni samples one token at a time. The training model, or _actor_, scores complete responses. Given the same weights and context, do the two engines assign the same probability to a token?

The baseline run logged these counts before the first weight update.

```text
actor/old_logprobs_mismatch_count
    0
training/rollout_logprobs_mismatch_count
    29259
```

The batch contained 32,768 response tokens. One counter reports that every log-probability matched. The other reports 29,259 mismatches. Which log-probs does each counter compare?

## Three log-probs for one token

In this setup the actor runs Hugging Face Transformers with PyTorch's Fully Sharded Data Parallel (FSDP2). By default, verl computes a log-prob for each response token three times.

1. **Sampling.** vLLM-Omni samples the token given the current context and records its log-prob in `rollout_log_probs`.
2. **Recomputation.** Once the response is complete, the actor processes the sequence in a single forward pass and saves the log-probs of the response tokens in `old_log_probs`.
3. **Policy update.** The actor scores the sequence again, this time with gradients enabled. These log-probs enter the loss.

The first counter compares recomputation with the policy update. Both passes run on the actor. The second compares sampling with recomputation, so it measures agreement between the two engines.

Both runs used two-way tensor parallelism (TP=2) for rollouts. Each step produced 32 responses of 1,024 tokens each. The baseline used FlashAttention-3 with batch invariance disabled on both engines. Enabling `true_on_policy` brought both counters to zero and changed the [time spent in each phase](#cost).

The distinction matters for the probability ratio in proximal policy optimization (PPO). For a single token, the ratio is `exp(log_prob - old_log_prob)`. Suppose a token has probability 0.1 at sampling time and 0.2 in both actor passes. With the recomputed probability in the denominator, the ratio is 0.2 / 0.2 = 1. With the probability recorded at sampling time, it is 0.2 / 0.1 = 2. The weights have yet to change in either case.

A separate run on the 48-layer model illustrates the size of this effect. The expert weights in the mixture-of-experts (MoE) layers were frozen. The rollout used TP=1 and stopped at the end-of-sequence token. Both engines used FlashAttention-3. Over five steps, 2,345 to 2,902 of roughly 3,200 to 4,000 response tokens per step had different log-probs. The largest gap was 0.79 nats, a factor of 2.2 in probability.

Frequent discrepancies can also occur when the probabilities are close. In [an experiment with a four-layer model](https://github.com/verl-project/verl-omni/issues/637), the correlation between the two sets of probabilities was 0.998. All 8,192 log-probs differed.

Here, _bitwise agreement_ means that for a fixed weight version, token history and sampling configuration, the two sets of log-probs have the same dtype, contain only finite values and have zero unequal entries under `!=`. The comparison covers valid response tokens. Applying `exp` first can hide a difference. For example, the two distinct fp32 values `-0.10000000149` and `-0.10000000894` both round to `0.90483743` after exponentiation.

## Batch composition

The sampler decodes one token at a time. The actor packs several complete sequences into a batch. Even within a single engine, changing the batch can change a token's log-prob.

Consider two packed inputs, `[B, A]` and `[C, A]`. Attention stops at each sequence boundary, so every token in A sees the same history in both inputs. On the actor, the log-probs for A differed by as much as 0.033.

One source of variation is the shape of the matrices. A matrix multiplication kernel can choose different tile sizes for different shapes, changing the order in which it adds floating-point numbers. A computation has [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) if a sequence gets the same result regardless of the other sequences in its batch.

With `VLLM_BATCH_INVARIANT=1`, replaying a decoded sequence as a prefill in vLLM reproduced the log-probs of all 256 tokens. Running a sequence alone and in a batch of 32 also gave identical results. In verl-omni, `fsdp_config.batch_invariant=true` enables the corresponding kernels on the actor and sets this environment variable for the rollout.

## Operator implementations

Suppose the outputs of RMSNorm differ between the two engines. How much of that difference comes from RMSNorm itself? In a full forward pass, the hidden states entering RMSNorm may already differ. Feeding the same hidden state to both implementations isolates the effect of normalization.

| Component                                                               | Results on the same input                                                                                                        |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Synced weights, embeddings, Q/K/V/O projections, gate matmul, `lm_head` | Bitwise equal                                                                                                                    |
| RMSNorm and Q/K norm                                                    | 74% of elements matched. Transformers casts the normalized values to bf16 before multiplying by the weight.                      |
| Residual addition and normalization                                     | vLLM's fused kernel normalizes `x + residual` before rounding the sum to bf16.                                                   |
| Rotary position embeddings (RoPE)                                       | 73% of elements matched                                                                                                          |
| MoE                                                                     | Both selected the same experts. Routing weights were rounded at different points, and the expert matmuls used different kernels. |

For RMSNorm, residual addition, the RoPE rotation and MoE routing, the thinker's `hf_numerics` option in vLLM-Omni follows the order of operations in Transformers. For attention and the MoE experts, the actor uses vLLM's kernels.

<p align="center">
<img src="/assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/ownership.svg" alt="The actor uses vLLM attention and expert kernels. The rollout follows Transformers for normalization, residual addition, RoPE and routing." width="100%">
<br>
<em>Figure 1. Each arrow points to the reference implementation. For example, the actor uses vLLM's attention kernel, and the rollout follows the Transformers order of operations for RMSNorm.</em>
</p>

**RoPE frequencies and rotations.** RoPE first computes angles from positions and inverse frequencies. It then rotates the queries and keys by those angles. The two operations appear separately in Figure 1.

Transformers stores the inverse frequencies in a floating-point buffer, `inv_freq`. Calling `model.to(torch.bfloat16)` rounds this buffer along with the weights. Converting the buffer back to fp32 in the forward pass preserves the rounded values. The rollout retains the original fp32 values.

In the four-layer test, with all other operators aligned, the standard rotary embedding in Transformers 5.19.0 gave zero mismatches for two steps when the model loaded in fp32. Loading in bf16, as in the training script, produced 1,724 mismatches out of 1,728 tokens on the first step and 1,410 out of 1,410 on the second.

The actor preserves the fp32 bit pattern by storing the frequencies in an integer buffer.

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# Later, when computing the angles
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

Both views refer to the same bytes. Casting the model to bf16 skips integer buffers, so the second view recovers the original fp32 values. The rollout uses `hf_numerics` for the rotation itself. PyTorch custom operators preserve the order of operations here and in the other `hf_numerics` kernels. They keep `torch.compile` from fusing the operations and allow CUDA graph capture.

**Attention.** In the test environment, Transformers defaulted to FlashAttention-2 and vLLM selected FlashAttention-3 on Hopper. With those defaults, 240 of 304 token log-probs differed. Running FlashAttention-2 on both sides left 189 mismatches. Running FlashAttention-3 on both sides gave zero.

The actor registers the variable-length FlashAttention-3 kernel used by vLLM through `AttentionInterface`. Each zero in the packed position IDs marks the beginning of a new sequence.

**From logits to log-probs.** The V1 sampler in vLLM 0.33.0 applies `log_softmax` in fp32 over the full vocabulary, then uses `gather` to read the sampled token's entry. Given identical logits for 4,096 tokens, the two existing paths in verl differed from the sampler on 4,096 and 559 tokens, respectively. The actor reproduced all 4,096 values when it followed the sampler's computation.

## Forward and backward passes through the experts

Recomputing the old policy requires only the values of the log-probs. Updating the actor also requires their gradients. FlashAttention-3 provides a backward pass. The `fused_experts` kernel in vLLM implements only the forward pass.

During recomputation, the actor returns the output of `fused_experts` directly. During the update, the implementation registered with `ExpertsInterface` also passes the same hidden states, expert indices and routing weights to Transformers' `grouped_mm` implementation to build a computation graph.

In the function below, `value` is the output of `fused_experts` under `no_grad` and `reference` is the output of `grouped_mm`.

```python
class _ValueWithGradientOf(torch.autograd.Function):
    """Returns ``value`` and sends its gradient to ``reference``."""

    @staticmethod
    def forward(ctx, reference, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None
```

The next layer receives `value`. On the backward pass, the function sends the upstream gradient to `reference`, so autograd differentiates `grouped_mm` at those inputs. Bitwise agreement applies to the forward values. Each MoE layer evaluates the experts twice when gradients are enabled.

A separate test compared attention gradients with Transformers' scaled dot product attention (SDPA) implementation. With the same inputs and loss, the relative L2 error across 12 gradient tensors ranged from 1.4e-3 to 2.0e-2 for FlashAttention-3 and from 2.2e-3 to 3.1e-2 for eager attention.

## Merging LoRA weights

After a weight sync in full-parameter training, the actor and the rollout use the same weight matrices. With LoRA, the result also depends on when the adapter is merged.

Consider a linear layer with base weight `W` and adapter matrices `A` and `B`. By default, PEFT computes the base and adapter outputs separately, giving `base(x) + B(A(x)) * scaling`. A rollout with merged weights receives `W + (B @ A) * scaling` and applies a single linear transformation. The two expressions are equivalent in real arithmetic. In bf16 they round intermediate results at different points.

The actor can also merge the weights before applying the linear transformation. Keeping the merge in the computation graph allows gradients to reach `A` and `B`. This change gave bitwise agreement on the small model. On the 48-layer model, thousands of token log-probs still differed after the first update.

One difference between the two setups was parameter offload. On the larger model, the adapter shards were on the CPU at export time and on the GPU during the actor's forward pass. Two tests examined the effects of sharding and device placement separately.

Splitting `B @ A` into two row blocks and concatenating the products gave the same result as computing the full product. The same held for two DTensors sharded along dimension zero. The next test kept the matrix shapes fixed and changed the device. For a rank-32 adapter, the multiplication was `(4096, 32) @ (32, 2048)`.

| Precision of `B @ A` | CPU vs. GPU mismatches out of 8,388,608 elements |
| -------------------- | -----------------------------------------------: |
| fp32                 |                                                0 |
| bf16                 |                                              179 |

Moving the shards to the GPU before merging still left 1,917, 2,292, 2,103 and 2,013 mismatches on steps 2 through 5. The run did not save the merged weights, and the isolated tests could not reproduce the offloaded layout. The source of these remaining differences is unresolved.

The final implementation uses one merge function for export and for the forward pass. It gathers the full `W`, `A` and `B`, casts them to the forward dtype on the training GPU and merges them there. For `q_proj` in layer 0 and `o_proj` in layer 1, the weights used in each forward pass on both ranks matched the most recent export bit for bit. With the instrumentation removed, runs at learning rates of 3e-6 and 1e-4 both gave zero mismatches on steps 2 through 4.

## Summation in tensor-parallel rollouts

Tensor parallelism also changes where rounding occurs. Consider the attention output projection, `o_proj`. At TP=4, each rank multiplies one quarter of the input features by the corresponding slice of the weight matrix. The result on each rank is a bf16 partial sum. With batch invariance enabled, vLLM's all-reduce adds the four partial sums in fp32 in rank order, then casts the result back to bf16.

A single matmul over all input features skips the rounding of each partial sum. To reproduce the rollout's computation, the actor splits `o_proj` and the MoE experts according to the rollout's TP degree and adds the results locally in the same order.

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

The Q/K/V projections, embedding and `lm_head` retain their original implementations. With the rollout fixed at TP=4 and the actor computing two partial sums, the mismatch counts were 2,625 and 2,524 over two steps. With four partial sums, the count was zero over four LoRA steps, three steps with frozen experts and three with trainable experts.

The TP=4 tests ran on a single machine with NVLink between every pair of H20 GPUs. Above TP=2, this version of vLLM requires full connectivity to use its fixed-order all-reduce.

## Agreement after a weight update

After each weight sync, the rollout generates new responses and the actor scores them using the same version of the weights. Repeating the comparison at each step tests whether the two engines continue to agree as the weights change.

Figure 2 shows three training configurations. In the LoRA run in the middle panel, the rollout used TP=2 and generated 32 responses of 1,024 tokens each per step. The baseline had 29,259 to 30,302 mismatches per step. With `true_on_policy` enabled, both counters stayed at zero for seven steps.

<p align="center">
<img src="/assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/mismatch.svg" alt="Fraction of response tokens with mismatched log-probs over seven training steps on three workloads." width="100%">
<br>
<em>Figure 2. Fraction of response tokens with different log-probs at each step. The counts below the lines give the number of such tokens. Both runs in each pair used FlashAttention-3. The baseline disabled batch invariance on both the actor and the rollout.</em>
</p>

The experts account for 28.99B of the 31.72B parameters in the Qwen3-Omni thinker. Freezing the experts reduces memory use, but leaves those weights unchanged across syncs. In the runs with trainable experts, an additional counter tracked the fraction of expert weights in layers 0 and 47 that changed at each sync.

Over three syncs at the default learning rate of 3e-6, the fraction of weights that changed ranged from 1.38% to 3.92%. At 1e-4, the range was 38.8% to 79.0%. The log-probs matched at both learning rates.

In the TP=2 run at 1e-4, the mean response length went from 110 to 922 to 1 token over the first three steps. On the third step, every response ended after one token and the gradient norm was zero. The two engines can agree on the probability of every sampled token even as the model's output degenerates.

<details markdown="1">
<summary>Step counts and mismatches by configuration</summary>

All runs used the 48-layer thinker on H20 GPUs with CUDA graphs enabled for rollouts. The last two columns give the number of response tokens with different log-probs per step, with `true_on_policy` enabled and disabled. A dash indicates that no corresponding baseline was measured.

| Training                                      | Rollout TP | Steps with mode on |  On |           Off |
| --------------------------------------------- | ---------- | ------------------ | --: | ------------: |
| Frozen experts, natural length                | 1          | 5                  |   0 |   2,345–2,902 |
| Frozen experts, 1,024 tokens                  | 1          | 5                  |   0 |             — |
| Trainable experts                             | 1 and 2    | 9 total            |   0 |             — |
| Trainable experts, CPU offload between phases | 2          | 5                  |   0 |   2,070–2,655 |
| LoRA, natural length                          | 1 and 2    | 7 each             |   0 |   2,259–2,724 |
| LoRA, frozen experts, trainable experts       | 4          | 10 total           |   0 |             — |
| Same three setups, 1,024 tokens               | 2          | 7 each             |   0 | 29,259–30,438 |

</details>

## Cost

A training step includes response generation, recomputation of the old log-probs, the actor update and weight synchronization. Enabling `true_on_policy` changes both the kernels used for generation and the way LoRA weights are merged during synchronization. The share of step time spent on each depends on response length.

Each step in Figure 3 used 16 prompts with two samples per prompt. Letting the model stop at the end-of-sequence token gave about 3,300 response tokens per step. Fixing the response length at 1,024 tokens gave 32,768.

<p align="center">
<img src="/assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/step_time.svg" alt="Time spent on generation, log-prob recomputation, actor updates and weight sync across four workloads." width="100%">
<br>
<em>Figure 3. Mean time per phase over steps 2 through 7, one run per configuration, rollout TP=2. In the first three groups the rollout engine remained in GPU memory on two H20s. In the fourth, training and generation took turns using the memory on four H20s. This group has a separate time scale.</em>
</p>

**Variable-length responses.** In the LoRA runs, generation took 1.51 seconds longer (1.81 to 3.32 seconds), while weight sync took 2.44 seconds less (6.40 to 3.96 seconds). Including recomputation and the actor update, mean step time fell by 1.37 seconds, from 12.57 to 11.20 seconds.

A separate run measured each part of weight sync. The LoRA merge accounted for 2.20 seconds of the difference. PEFT took 2.62 seconds to merge the adapter on each rank's shards. Merging the full weights in bf16 on the GPU took 0.42 seconds. In a run with frozen experts and no adapter to merge, mean step time increased from 10.53 to 11.93 seconds.

**Fixed-length responses.** At 1,024 tokens per response, LoRA generation took an additional 10.42 seconds. Total step time increased by 4.81 seconds, or 16%. Excluding weight sync from both totals gives a 35% increase.

At the same response length, step time increased by 20% with frozen experts. The four-GPU run with trainable experts offloaded parameters and optimizer state to the CPU between phases. Recomputation, the actor update and weight sync together took 62 to 68 seconds. Generation time rose from 9.90 to 19.84 seconds, and step time rose from 78.24 to 82.41 seconds, a 5% increase.

<details markdown="1">
<summary>Timings by phase and polling interval</summary>

All times are in seconds. By default, the trainer checks for completed rollouts every two seconds. For example, if generation takes 1.99 seconds in one run and 2.01 seconds in another, the trainer may receive the results after two and four seconds, respectively. Early measurements of 2.03 and 4.03 seconds included this wait. The runs in Figure 3 and the table below used a polling interval of 0.05 seconds.

| Workload                                     | Mode               |  Step | Generation | Recompute | Update |  Sync |
| -------------------------------------------- | ------------------ | ----: | ---------: | --------: | -----: | ----: |
| LoRA, natural length                         | Off                | 12.57 |       1.81 |      1.36 |   2.70 |  6.40 |
|                                              | On                 | 11.20 |       3.32 |      1.24 |   2.37 |  3.96 |
|                                              | On + `bypass_mode` | 10.06 |       3.50 |      0.05 |   2.42 |  3.80 |
| LoRA, 1,024 tokens                           | Off                | 29.37 |      10.99 |      2.52 |   8.56 |  7.02 |
|                                              | On                 | 34.18 |      21.41 |      1.84 |   6.62 |  4.03 |
|                                              | On + `bypass_mode` | 32.54 |      21.59 |      0.05 |   6.73 |  3.89 |
| Frozen experts, 1,024 tokens                 | Off                | 28.32 |      11.10 |      2.54 |   9.62 |  4.78 |
|                                              | On                 | 34.05 |      20.82 |      1.80 |   7.53 |  3.62 |
| Trainable experts, 1,024 tokens, CPU offload | Off                | 78.24 |       9.90 |     19.76 |  26.09 | 22.22 |
|                                              | On                 | 82.41 |      19.84 |     17.69 |  23.45 | 21.14 |

Several other runs used the default two-second interval and variable-length responses. At TP=1, mean step time was 12.89 seconds in both LoRA runs and increased from 10.70 to 14.48 seconds with frozen experts. At TP=2 with trainable experts and CPU offload between phases, the mean went from 56.29 to 55.61 seconds. Individual steps ranged from 54.0 to 57.4 seconds.

</details>

A separate rollout benchmark measured the effects of batch invariance and `hf_numerics` on throughput. At TP=2, each of 32 requests generated 512 tokens. Over four runs after warmup, throughput averaged 3,243 tokens/s with the default settings, 1,749 tokens/s with batch invariance enabled and 1,497 tokens/s with `hf_numerics` enabled as well.

Mean actor update time fell in all four comparisons in Figure 3. This phase includes the forward and backward passes of the entire model. Its duration does not isolate the cost of the second forward pass through the experts.

## How vLLM computes log-probs

**December 2026 update**

The experiments above used vLLM 0.33.0. Its V1 sampler and the V2 sampler in 0.35.0 use different kernels to compute log-probs. The choice of kernel can affect the result even when the logits are identical.

A two-GPU regression test runs a small, randomly initialized thinker for two steps. Between the two comparisons it checks for a nonzero gradient norm, updates the weights and synchronizes them with the rollout. At TP=2, both counters read zero on both steps with vLLM 0.33.0. With 0.35.0, the two actor passes still agreed, but the rollout and actor differed on 120 tokens in the first step and 136 in the second. The largest absolute difference was 4.77e-7.

The V2 sampler computes log-probs in blocks using Triton. To isolate this operation, a separate test used 2,048 rows of random bf16 logits over a vocabulary of 151,936 tokens. For one sampled token per row, the V2 kernel and the previous fp32 `log_softmax` followed by `gather` gave different results on 334 rows.

With [the V2 kernel on the actor](https://github.com/verl-project/verl/pull/9208), the 48-layer model on vLLM 0.35.0 at TP=2 had zero mismatches over four LoRA steps and three steps with frozen experts. The CPU tests for RMSNorm, residual addition, RoPE and routing do not exercise this GPU kernel.

## Scope of the comparison

The comparison covers the log-probs of the tokens the model sampled. Agreement on a sampled token leaves the other entries in the vocabulary untested.

The experiments used synthetic text on Hopper GPUs and covered the text path of the Qwen3-Omni thinker. The actor currently raises an error for batches containing image, audio or video features. Most configurations ran once for a few steps. The effect of bitwise agreement on convergence remains untested.

## Code and settings

[verl-omni #898](https://github.com/verl-project/verl-omni/pull/898) added support for full-parameter training at TP=1 via `actor_rollout_ref.model.true_on_policy=true`. The experiments used the synchronous trainer with `temperature=1`, `top_p=1`, `top_k=-1` and prefix caching disabled. The [configuration guide](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md) lists the remaining settings.

Leaving recomputation enabled (`bypass_mode=false`) makes both counters available when testing a configuration. Once sampling and recomputation agree, the trainer can use `rollout_log_probs` directly as `old_log_probs`. Enabling `bypass_mode` skips one actor forward pass and removes the comparison between sampling and recomputation.

In the two LoRA workloads in Figure 3, skipping recomputation saved 1.14 and 1.64 seconds per step, respectively. For 1,024-token responses, the overhead relative to the baseline fell from 16% to 11%.

[vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051) added tensor parallelism support for rollouts. The LoRA and actor-side TP changes used in these experiments are under review in [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952).

The implementation builds on [verl's DeepSeek-V4 true on-policy recipe](https://github.com/verl-project/verl/pull/7688) and [vLLM's batch invariance support](https://docs.vllm.ai/en/stable/features/batch_invariance/). [verl #8025](https://github.com/verl-project/verl/pull/8025) compares rollout and actor log-probs. [verl #8026](https://github.com/verl-project/verl/pull/8026) compares the two actor passes and enables batch invariance on the actor. [vLLM-Omni #8186](https://github.com/vllm-project/vllm-omni/pull/8186) implements `hf_numerics`.

This article also appears in [English](https://cr-gao.github.io/blog/2026/bitwise-on-policy-qwen3-omni/) and [Chinese](https://cr-gao.github.io/blog/2026/bitwise-on-policy-qwen3-omni/zh/) on Chenrui Gao's blog.
