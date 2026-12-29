---
layout: post
title: "Bitwise on-policy RL for Qwen3-Omni in verl-omni"
author: "Chenrui Gao"
summary: "On Qwen3-Omni, the actor and vLLM-Omni assigned different log-probs to 29,259 of 32,768 tokens before the first update. With true_on_policy enabled, all 229,376 matched over seven steps."
image: /assets/figures/2026-12-24-bitwise-on-policy-qwen3-omni/hero.png
social_image: /assets/figures/2026-12-24-bitwise-on-policy-qwen3-omni/hero.png
tags:
  - reinforcement-learning
  - vllm-omni
  - kernels
---

With `true_on_policy` enabled, the Qwen3-Omni thinker in [verl-omni](https://github.com/verl-project/verl-omni) reproduced all 229,376 token log-probabilities recorded by [vLLM-Omni](https://github.com/vllm-project/vllm-omni) over seven steps of low-rank adaptation (LoRA). Mean step time on two H20 GPUs increased from 29.37 to 34.18 seconds. With the rollout kernels described [below](#rollout-kernels-that-keep-the-bits), the same workload took 28.64 seconds on vLLM 0.35.0, against 29.74 for its baseline.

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

In proximal policy optimization (PPO), the probability ratio for one token is `exp(log_prob - old_log_prob)`. Suppose the sampler assigns a token a probability of 0.1 and the actor gives it 0.2 on both passes.

- With the actor's recomputed probability in the denominator, the ratio is 0.2 / 0.2 = 1.
- With the probability recorded at sampling time, the ratio is 0.2 / 0.1 = 2.

The ratio is one in the first case because the actor supplies both terms. The second counter shows whether the denominator matches the probability used to sample the token.

As in [verl's DeepSeek-V4 recipe](https://github.com/verl-project/verl/pull/7688), the goal of [`true_on_policy` in verl-omni](https://github.com/verl-project/verl-omni/issues/637) is to make all three log-probs agree bit for bit. With the weights, token history and sampling settings held fixed, where can the two engines start to differ? How does making them agree affect [training time](#cost)?

## Batch composition

The sampler decodes one token at a time. The actor packs several complete sequences into a batch. Even within a single engine, changing the batch can change a token's log-prob.

Consider two packed inputs, `[B, A]` and `[C, A]`. Attention stops at each sequence boundary, so every token in A sees the same history in both inputs. On the actor, the log-probs for A differed by as much as 0.033.

One source of variation is the shape of the matrices. A matrix multiplication kernel can choose different tile sizes for different shapes, changing the order in which it adds floating-point numbers. A computation has [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) if a sequence gets the same result regardless of the other sequences in its batch.

In verl-omni, `fsdp_config.batch_invariant=true` enables batch-invariant kernels on the actor and sets `VLLM_BATCH_INVARIANT=1` in [vLLM](https://docs.vllm.ai/en/stable/features/batch_invariance/). This allows the kernels to use the same summation order during incremental decoding and full-sequence recomputation.

## Operator implementations

Suppose the outputs of RMSNorm differ between the two engines. How much of that difference comes from RMSNorm itself? In a full forward pass, the hidden states entering RMSNorm may already differ. Feeding the same hidden state to both implementations isolates the effect of normalization.

Two rounding decisions matter here. Transformers casts the normalized values to bf16 before multiplying by the RMSNorm weight. vLLM's default kernel multiplies in fp32 and rounds the product. At a residual connection, Transformers rounds `x + residual` to bf16 before normalization, while vLLM's fused kernel normalizes the unrounded sum.

Either engine can serve as the reference for an operator. For RMSNorm, residual addition, rotary position embeddings (RoPE) and mixture-of-experts (MoE) routing, [`hf_numerics`](https://github.com/vllm-project/vllm-omni/pull/8186) in vLLM-Omni follows the order of operations in Transformers. For attention and the experts, the actor uses vLLM's kernels.

<p align="center">
<img src="/assets/figures/2026-12-24-bitwise-on-policy-qwen3-omni/ownership.svg" alt="Both engines compute RoPE angles in fp32. The actor uses vLLM attention and expert kernels. The rollout follows Transformers for normalization, residual addition, rotation and routing." width="100%">
<br>
<em>Figure 1. Each arrow points to the reference implementation. The log-prob calculation shown here uses the V1 sampler in vLLM 0.33.0.</em>
</p>

**RoPE frequencies and rotations.** RoPE computes angles from positions and inverse frequencies, then rotates the queries and keys by those angles. To get the same angles, both engines need the same inverse frequencies.

Transformers stores the inverse frequencies in a floating-point buffer, `inv_freq`. Calling `model.to(torch.bfloat16)` rounds this buffer along with the weights. Converting the buffer back to fp32 in the forward pass preserves the rounded values.

The actor preserves the fp32 bit pattern by storing the frequencies in an integer buffer.

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# Later, when computing the angles
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

Both views refer to the same bytes. Casting the model to bf16 skips integer buffers, so the second view recovers the original fp32 values.

The rollout also changes. With `hf_numerics` enabled, `HFNumericsRotaryEmbedding` builds `inv_freq` in fp32 on the CPU, as Transformers does. On each forward pass, `hf_mrope` multiplies positions by those frequencies element by element in fp32 and rotates Q and K. Both engines use elementwise multiplication here because vLLM's batch-invariant batched matmul would use TF32 precision.

**Attention.** On Hopper, the rollout uses FlashAttention-3 to decode one token at a time. The actor registers vLLM's variable-length FlashAttention-3 kernel through `AttentionInterface`. Each time the position IDs return to zero, a new sequence begins. These boundaries let the actor compute attention for several responses independently in a single forward pass.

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

The next layer receives `value`. On the backward pass, the function sends the upstream gradient to `reference`, so autograd differentiates `grouped_mm` at those inputs. Both actor passes use the forward value from `fused_experts`. During the update, the actor also evaluates `grouped_mm` to supply the gradients.

## Merging LoRA weights

After a weight sync in full-parameter training, the actor and the rollout use the same weight matrices. With LoRA, the result also depends on when the adapter is merged.

Consider a linear layer with base weight `W` and adapter matrices `A` and `B`. By default, PEFT computes the base and adapter outputs separately, giving `base(x) + B(A(x)) * scaling`. The rollout receives the merged weight `W + (B @ A) * scaling` and applies a single linear transformation.

The two expressions are equivalent in real arithmetic. In bf16, the first rounds the intermediate adapter outputs and the second rounds the merged weight.

The actor now uses the same merge function in the forward pass and when exporting weights for rollouts. It gathers the full `W`, `A` and `B`, casts them to the forward dtype on the training GPU and merges them there. Both engines then use identical merged weights. The actor keeps the merge in the computation graph so gradients reach `A` and `B`.

## Summation in tensor-parallel rollouts

Even with identical weights, rounding depends on how the engines split a matrix multiplication. Consider the attention output projection, `o_proj`. With four-way tensor parallelism (TP=4), each rollout rank multiplies one quarter of the input features by the corresponding slice of the weight matrix. The result on each rank is a bf16 partial sum. With batch invariance enabled, vLLM's all-reduce adds the four partial sums in fp32 in rank order, then casts the result back to bf16. For TP above 2, this fixed-order all-reduce requires a direct connection between every pair of GPUs.

A single matmul over all input features skips the rounding of each partial sum. To reproduce the rollout's computation, the actor splits `o_proj` and the MoE experts according to the rollout's TP degree and adds the results locally in the same order.

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

## From logits to log-probs

The last step is to read the sampled token's log-prob from the logits. The training runs in Figures 2 and 3 used vLLM 0.33.0. Its V1 sampler cast the logits to fp32, applied `log_softmax` over the vocabulary and used `gather` to select the token. [verl #8026](https://github.com/verl-project/verl/pull/8026) gave the actor the same sequence of operations.

vLLM removed V1 in 0.34.0. When every request in a batch has temperature `T = 1`, the V2 sampler passes the model's bf16 logits directly to `compute_token_logprobs`. That choice of input dtype matters. In [verl #9208](https://github.com/verl-project/verl/pull/9208), the V2 kernel matched the batch-invariant fp32 `log_softmax` on all 4,096 rows when given fp32 inputs. Passing the same values in bf16 changed the last bit in 103 rows.

Temperature scaling introduces another rounding point. At `T = 0.7`, for example, V2 applies `x * (1 / T)` to an fp32 copy instead of computing `x / T`. The batch-invariant GPU path in verl now targets V2 directly. It calls `apply_temperature` when scaling is needed, then `compute_token_logprobs`.

## Agreement after a weight update

After each update, the actor sends the new weights to the rollout engine. The engine samples the next batch of responses, and the actor scores each sampled token with that same version of the weights.

The middle panel of Figure 2 shows the LoRA run from the opening example. Each step produced 32 responses of 1,024 tokens each. The baseline had 29,259 to 30,302 mismatches per step. With `true_on_policy` enabled, all three log-probs matched bit for bit on all 229,376 response tokens over seven steps.

<p align="center">
<img src="/assets/figures/2026-12-24-bitwise-on-policy-qwen3-omni/mismatch.svg" alt="Fraction of response tokens with mismatched log-probs over seven training steps on three workloads." width="100%">
<br>
<em>Figure 2. Fraction of response tokens with different log-probs at each step on the 48-layer Qwen3-Omni thinker with rollout TP=2. The right panel uses frozen experts, as in the third group of Figure 3. Both configurations used FlashAttention-3. The baseline disabled batch invariance on both engines.</em>
</p>

## Cost

Generation took longer in all four workloads in Figure 3. In the first workload, total step time fell. Peak GPU memory was lower in all four.

The rollout engine runs a decoding step for each token it generates. The actor merges LoRA weights once per weight sync. As responses get longer, decoding accounts for a larger share of step time.

<p align="center">
<img src="/assets/figures/2026-12-24-bitwise-on-policy-qwen3-omni/step_time.svg" alt="Time spent on generation, log-prob recomputation, actor updates and weight sync across four workloads." width="100%">
<br>
<em>Figure 3. Mean time per phase over steps 2 through 7, with 16 prompts and two responses per prompt, rollout TP=2 and vLLM 0.33.0. The first three groups used two H20s. The fourth used four H20s and has a separate time scale. The baseline had true_on_policy and batch invariance disabled.</em>
</p>

**Short responses.** In the first LoRA workload, generation stopped at the end-of-sequence token, giving about 3,300 response tokens per step. Generation took an extra 1.51 seconds, while weight sync saved 2.44 seconds. Most of the savings came from the merge function described above. Merging full weights in bf16 on the GPU took 0.42 seconds, down from 2.62 seconds for the merge on each rank's shards. Including recomputation and the actor update, mean step time fell from 12.57 to 11.20 seconds.

**Long responses.** At 1,024 tokens per response, generation time rose from 10.99 to 21.41 seconds. The savings on weight sync offset part of the extra decoding time. Mean step time increased from 29.37 to 34.18 seconds, or 16%.

Once sampling and recomputation agree bit for bit, the trainer can use `rollout_log_probs` directly as `old_log_probs` and skip one actor forward pass. Enabling `bypass_mode` brought step time for long responses down to 32.54 seconds, reducing the overhead from 16% to 11%.

**Training the experts.** The third group keeps the expert weights fixed and updates the rest of the model. The fourth updates the experts too. To fit the model and optimizer state on four H20s, the trainer offloads parameters and optimizer state to host memory between phases. With `true_on_policy` enabled, recomputation, the actor update and weight sync together take 62.3 seconds in this group, up from 13.0 seconds with frozen experts.

**Why did the actor get faster?** In the long-response LoRA run, recomputation fell from 2.52 to 1.84 seconds and the update from 8.56 to 6.62 seconds. The extra expert pass adds work, but both phases also compute log-probs. A separate actor profile showed 4,198 calls to `log_softmax` in one baseline update. The V1-compatible path applies `log_softmax` to a block of rows at a time, cutting that per-row overhead in both phases.

**GPU memory.** Each card holds one rollout rank and one actor rank. Memory use was read from `nvidia-smi` every five seconds, and the peak is the highest reading on any card during a run. An H20 has 95.6 GiB. With `true_on_policy` enabled, the peak for short LoRA responses was 62.2 GiB, against 63.1 for the baseline. For long responses it was 72.6 against 78.0 GiB, and with frozen experts 73.5 against 79.7 GiB. With trainable experts on four H20s, it was 78.6 against 85.4 GiB. With `bypass_mode`, the long-response peak stayed at 72.6 GiB.

## Rollout kernels that keep the bits

Where does the extra generation time in Figure 3 go? A profile of the rollout pointed to two kernels that batch-invariant mode swaps in.

The first is the dense matmul. With `VLLM_BATCH_INVARIANT=1`, vLLM sends every unquantized linear layer through a Triton kernel instead of cuBLAS. For a decode batch of 32 tokens, one call to the attention output projection took 77 microseconds in the Triton kernel and 10 in cuBLAS.

The second is the fused MoE kernel. Batch-invariant mode fixes its tile sizes and pads the rows routed to each expert to a multiple of 64. A decode batch of 32 tokens with 8 experts per token spreads 256 rows over 128 experts, about two rows per expert.

Does the rollout need either choice to match the actor? The actor's `nn.Linear` already calls `F.linear`, which runs on cuBLAS. On Hopper, batch-invariant mode turns off split-K in cuBLAS. With that setting, `F.linear` returned the same bits for a row at each of 26 batch sizes from 1 to 20,000 on the thinker's projection shapes, and those bits matched the Triton kernel's. The rollout can therefore make the same call as the actor.

For the experts, twelve tile configurations produced identical rows at 15 batch sizes from 1 to 4,096. A 16-row tile is faster than the 64-row default up to 256 tokens, at 503 against 631 microseconds per call for 256 tokens, and slower beyond that. The rollout uses it for batches of at most 256 tokens.

[verl-omni #1203](https://github.com/verl-project/verl-omni/pull/1203) makes both changes without touching vLLM or vLLM-Omni. A subclass of vLLM-Omni's thinker replaces the linear method of the attention projections and the LM head, and the forward of the MoE block. vLLM loads the class through its plugin entry point, and the rollout adapter selects it when `true_on_policy` is enabled.

The batch-size check sits inside a custom op. With the check in the module's `forward`, a rollout at TP=1 stayed at 1,199 tokens per second, the rate of the linear change alone. Moving the check into the op raised it to 1,567.

<p align="center">
<img src="/assets/figures/2026-12-24-bitwise-on-policy-qwen3-omni/step_time_kernels.svg" alt="Time spent on generation, log-prob recomputation, actor updates and weight sync across three workloads, before and after the rollout kernel change." width="100%">
<br>
<em>Figure 4. Mean time per phase over steps 2 through 7 on two H20s, with 16 prompts and two responses per prompt, rollout TP=2 and vLLM 0.35.0. B runs vLLM-Omni's thinker class and C the subclass. Each bar is one run. The baseline had true_on_policy and batch invariance disabled.</em>
</p>

**Long responses.** For 1,024-token LoRA responses, generation fell from 21.03 to 15.85 seconds, against 10.80 for the baseline. Mean step time went from 33.77 to 28.64 seconds, against 29.74 for the baseline. With `bypass_mode`, the step took 26.76 seconds. With frozen experts, step time went from 34.01 to 29.19 seconds, against 28.12 for the baseline.

**Short responses.** At natural length, generation fell from 3.26 to 2.83 seconds and step time from 10.92 to 10.49 seconds.

Generation is still slower than the baseline. RMSNorm, RoPE and routing follow Transformers' order of operations as separate custom ops. In a rollout profile at TP=1, these small kernels took 616 milliseconds over 323,011 launches, against 162 milliseconds over 66,790 for the baseline.

**GPU memory.** The subclass did not raise peak memory. For long LoRA responses, B and C both reached 70.6 GiB per card, against 77.0 for the baseline. With frozen experts, both reached 71.4 GiB, against 78.6. At natural length, B reached 60.2 GiB and C 60.1, against 62.7 for the baseline.

## Enabling bitwise agreement in verl-omni

For text-only training on the Qwen3-Omni thinker, the [configuration guide](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md) covers [full-parameter training at TP=1](https://github.com/verl-project/verl-omni/pull/898). The LoRA and actor-side TP examples use [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952), still under review. Rollout TP above 1 also requires [vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051). The rollout kernels in Figure 4 come from [verl-omni #1203](https://github.com/verl-project/verl-omni/pull/1203) and apply to thinker-only rollouts.

On Hopper, use the unquantized Triton MoE backend (`--moe-backend triton`) and enable both `actor_rollout_ref.model.true_on_policy=true` and `actor_rollout_ref.actor.fsdp_config.batch_invariant=true`. For LoRA, use FSDP2 and set `actor_rollout_ref.model.lora.merge=true`. The synchronous trainer needs rollout log-probs (`actor_rollout_ref.rollout.calculate_log_probs=true`), `temperature=1`, `top_p=1`, `top_k=-1` and prefix caching disabled.

For a new configuration, start with recomputation enabled (`bypass_mode=false`). If [the two actor passes](https://github.com/verl-project/verl/pull/8026) agree but [sampling and recomputation](https://github.com/verl-project/verl/pull/8025) differ, pick one response and change the other sequences in its batch. Once its scores are stable across batches, feed identical inputs to each pair of operators to find the first place where the two engines diverge.

This article also appears in [English](https://cr-gao.github.io/blog/2026/bitwise-on-policy-qwen3-omni/) and [Chinese](https://cr-gao.github.io/blog/2026/bitwise-on-policy-qwen3-omni/zh/) on Chenrui Gao's blog.
