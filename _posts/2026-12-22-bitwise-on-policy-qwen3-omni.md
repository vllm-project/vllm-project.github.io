---
layout: post
title: "Bitwise on-policy RL for Qwen3-Omni in verl-omni"
author: "Chenrui Gao"
summary: "On a Qwen3-Omni LoRA run, the actor and vLLM-Omni disagreed on 29,259 of 32,768 token log-probs before the first update. Here’s how I got them to agree on every token and what it cost."
image: /assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/hero.png
social_image: /assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/hero.png
tags:
  - reinforcement-learning
  - vllm-omni
  - kernels
---

With `true_on_policy` enabled, the Qwen3-Omni actor in [verl-omni](https://github.com/verl-project/verl-omni) reproduced all 229,376 token log-probs that [vLLM-Omni](https://github.com/vllm-project/vllm-omni) recorded over seven steps of low-rank adaptation (LoRA). Here is what the first step looked like before I enabled it.

```text
actor/old_logprobs_mismatch_count
    0
training/rollout_logprobs_mismatch_count
    29259
```

There were 32,768 response tokens in that batch. By one count, every log-prob matched. By the other, almost nine out of ten differed. The optimizer hadn't touched the weights yet.

The training loop scores each token three times. vLLM-Omni samples it and records its log-prob. Once the response is complete, the actor running Hugging Face Transformers with PyTorch’s Fully Sharded Data Parallel (FSDP2) scores the token again and saves the result in `old_log_probs`. To compute the loss, the actor makes another pass, this time with gradients enabled.

The first counter compares the two actor passes. A zero there means the actor agrees with itself. Only the second counter checks `old_log_probs` against the scores recorded by the model that sampled the tokens.

That run used the 48-layer model on two H20 GPUs, with two-way tensor parallelism (TP) on the rollout. I sampled two responses per prompt for 16 prompts, forcing each response to 1,024 tokens. I reran it with `true_on_policy`, an option I added to verl-omni. Both counters read zero for seven consecutive steps of 32,768 response tokens each. The mean step time went from 29.37 to 34.18 seconds. With shorter responses, a step actually got 1.37 seconds faster. That saving came from [how I exported the LoRA weights](#cost).

## The old policy in PPO

In PPO the per-token probability ratio is `exp(log_prob - old_log_prob)`. Before the first update the weights are identical, so we'd expect a ratio of one.

Suppose the sampler assigns a token a probability of 0.1 and the actor gives it 0.2. If the actor supplies both terms, we get 0.2 / 0.2 = 1. The token was sampled with probability 0.1, though. Use that in the denominator and we get 0.2 / 0.1 = 2 before the model has learned anything.

A factor of two is quite possible. In a separate run I froze the mixture-of-experts (MoE) weights, set rollout TP to 1 and let the model decide when to stop. Both sides ran FlashAttention-3. Over five steps, 2,345 to 2,902 of roughly 3,200 to 4,000 response tokens per step had different log-probs. The largest gap in that run was 0.79 nats, a factor of 2.2 in probability.

For on-policy training I'd like the old policy in the loss to be the one that sampled the data. In an [early four-layer experiment](https://github.com/verl-project/verl-omni/issues/637), the correlation between the two sets of probabilities was already 0.998. All 8,192 log-probs differed.

I decided to aim for exact agreement. I held the weight version, token history and sampling settings fixed and compared only valid response tokens. The log-probs had to be finite, have the same dtype and give a count of zero under `!=`. The original probability metric in verl would miss differences like the one between `-0.10000000149` and `-0.10000000894`. Take `exp` in fp32 and both round to `0.90483743`.

## A change of batch

Here's a way to reproduce part of the problem without vLLM. Pack two sequences into one row, `[B, A]`, and record the log-probs for A. Now run `[C, A]`. Attention stops at the sequence boundary, so each token in A sees exactly the same history both times.

On the actor, I saw A's log-probs move by as much as 0.033.

The sampler decodes a token at a time. The actor gets complete responses and packs them together for training. Getting the same batch shapes on both sides is impractical. What we need is _batch invariance_, where a sequence gets the same scores regardless of its neighbors. [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) explains how a change in matrix shape can change the order of additions inside a kernel.

With `VLLM_BATCH_INVARIANT=1` I replayed a decoded sequence as a prefill. All 256 log-probs matched. Running it alone or in a batch of 32 also gave identical results. In verl-omni, `fsdp_config.batch_invariant` installs the corresponding kernels on the actor and sets that environment variable for the rollout.

To isolate the remaining differences I gave each pair of operators the same input. For instance, I fed a single hidden state to both implementations of RMSNorm. Comparing the outputs captured from two separate model runs would have charged RMSNorm for every difference upstream of it.

| What I compared                                                         | What matched                                                                                                          |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Synced weights, embeddings, Q/K/V/O projections, gate matmul, `lm_head` | Every element                                                                                                         |
| RMSNorm and Q/K norm                                                    | 74% of elements. Transformers casts to bf16 before multiplying by the weight.                                         |
| Residual add followed by norm                                           | vLLM's fused kernel normalizes the sum before rounding it to bf16.                                                    |
| RoPE                                                                    | 73% of elements                                                                                                       |
| MoE                                                                     | Both picked the same experts. They rounded the routing weights at different points and used different expert matmuls. |

## Loading RoPE in bf16

At one point I thought I could delete my rotary embedding implementation. With the other operators aligned, I put the stock module from Transformers 5.19.0 back into the four-layer test model. Both test steps still passed.

The test loaded the model in fp32. The training script loaded it in bf16. With the test set to bf16 too, 1,724 of 1,728 tokens disagreed on the first step and all 1,410 disagreed on the second.

The culprit was `model.to(torch.bfloat16)`. The inverse frequencies for rotary position embeddings (RoPE) live in a floating-point buffer called `inv_freq`, so the cast rounded them along with the weights. By the time the forward pass converted them back to fp32 to compute the angles, the low bits were gone. The sampler still had the original fp32 values.

I stored the buffer as a view of the same data in `int32`.

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# Later, when computing the angles
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

The first `view` leaves the bits alone. Casting the model to bf16 skips integer buffers. The second `view` reads those bits as fp32 again, ready for the elementwise multiply. The test now loads the model in bf16.

RoPE shows up twice in Figure 1. Computing the angles was an actor change. Applying the rotation to Q and K was easier to fix in vLLM-Omni. The thinker's `hf_numerics` option follows the Transformers order of operations for that rotation, RMSNorm, residual addition and MoE routing. PyTorch custom ops keep `torch.compile` from fusing those operations back together and still allow CUDA graph capture.

<p align="center">
<img src="/assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/ownership.svg" alt="The actor uses vLLM attention and expert kernels. The rollout follows Transformers for normalization, residual addition, RoPE and routing." width="100%">
<br>
<em>Figure 1. Each arrow starts on the side I changed and points to the implementation it follows.</em>
</p>

For attention and the experts I kept vLLM's kernels. Transformers defaulted to FlashAttention-2 and vLLM picked FlashAttention-3 on Hopper. With those defaults, 240 of 304 tokens differed in an end-to-end check. Forcing vLLM to use FlashAttention-2 still left 189 mismatches. I registered the FlashAttention-3 variable-length kernel on the actor through `AttentionInterface`. The wrapper finds sequence boundaries by looking for zeros in the packed position IDs.

I also checked the last operation, turning logits into log-probs. The V1 sampler in vLLM 0.33.0 computed an fp32 `log_softmax` over the whole vocabulary, then used `gather` to read the sampled token's entry. I tried the two existing paths in verl on 4,096 tokens. One disagreed with the sampler on every token, the other on 559. Following the sampler's order on the actor brought both sides into agreement.

## Gradients for MoE experts

FlashAttention-3 comes with a backward pass. vLLM's `fused_experts` doesn't. This is where the two actor passes in the opening log need different treatment.

When recomputing `old_log_probs`, the actor can return the output of `fused_experts` directly. When computing the loss, the function I registered with `ExpertsInterface` also feeds the same hidden states, expert indices and routing weights through Transformers' `grouped_mm` implementation.

I pass the `grouped_mm` output as `reference` and the `fused_experts` output, computed under `no_grad`, as `value`.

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

The next layer sees `value`. On the way back, `grad_output` goes to the first argument, so autograd differentiates `grouped_mm` at those inputs. This costs an extra evaluation of the experts in each MoE layer when gradients are enabled.

The bitwise check covers forward values. I ran a separate gradient comparison for attention. I held the input and loss fixed and compared 12 gradient tensors with Transformers' scaled dot product attention (SDPA) implementation. Relative L2 error ranged from 1.4e-3 to 2.0e-2 for FlashAttention-3 and from 2.2e-3 to 3.1e-2 for Transformers' own eager attention.

## Merging LoRA weights

For full-parameter training, checking the weights after a sync was straightforward. With LoRA, matching base weights only gets you partway.

I merged the adapter on export. The sampler got `W + (B @ A) * scaling` and ran a single linear layer. On the actor, PEFT computed `base(x) + B(A(x)) * scaling`. The expressions agree on paper, but they round to bf16 at different points.

I changed the actor to merge first and run one linear layer too. Autograd could still reach `A` and `B` through the merge. The small model passed. On the 48-layer model, thousands of tokens disagreed after the first weight update.

I suspected FSDP sharding. I split `B @ A` into two row blocks, multiplied each separately and concatenated the results. Every element matched the full product. Multiplying two DTensors sharded along dimension zero also gave the right row shards, down to the last bit.

One more thing changed on the larger model. With parameter offload, the adapter shards were on the CPU at export time. The actor merged on the GPU during its forward pass. I took a rank-32 adapter and tried a single `(4096, 32) @ (32, 2048)` product, the size of an actual projection.

| Precision of `B @ A` | CPU vs. GPU mismatches out of 8,388,608 elements |
| -------------------- | -----------------------------------------------: |
| fp32                 |                                                0 |
| bf16                 |                                              179 |

At this point I expected moving the shards back to the GPU to fix it. I tried that. The mismatch counts for steps 2 through 5 were **1,917, 2,292, 2,103 and 2,013**. I didn't save the weights from that version, and I couldn't reproduce the offloaded layout in isolation. I still don't know why that attempt failed.

What worked was sharing one merge function between export and the forward pass. It gathers the full `W`, `A` and `B`, casts them to the forward dtype on the training GPU and merges them there. This time I saved `q_proj` from layer 0 and `o_proj` from layer 1. On both ranks, the merged weights in every forward pass matched the most recent export exactly. With the instrumentation removed, I ran at learning rates of 3e-6 and 1e-4. Both runs had zero mismatches on steps 2 through 4.

## Replaying a four-way sum

In one control run I told the actor that the rollout used TP=2 when it actually used TP=4. Over two steps I got 2,625 and 2,524 mismatches.

Take the attention output projection, `o_proj`. At TP=4, each rank multiplies its quarter of the input features by the corresponding slice of the weight matrix. Each partial result has already been rounded to bf16 by the time it reaches the all-reduce. With batch invariance enabled, vLLM adds the four partials in fp32 in rank order, then casts the sum back to bf16.

A single matmul on the actor skips that intermediate rounding. Splitting the work in two puts the rounding points in the wrong places. So the actor splits `o_proj` and the MoE experts according to the rollout's TP degree and reproduces the sum locally.

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

The Q/K/V projections, embedding and `lm_head` needed no changes. With four slices on the actor I got zero mismatches over four LoRA steps, three steps with the experts frozen and three with the experts trainable. I used a single machine with NVLink between every pair of H20s. Above TP=2, this version of vLLM needs full connectivity to use its fixed-order all-reduce.

## Checking the 48-layer model

The middle panel of Figure 2 is the run from the opening log. With `true_on_policy` off, the two engines disagreed on 29,259 to 30,302 tokens per step. With it on, all 229,376 response tokens across seven steps matched.

<p align="center">
<img src="/assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/mismatch.svg" alt="Fraction of response tokens with mismatched log-probs over seven training steps on three workloads." width="100%">
<br>
<em>Figure 2. Fraction of response tokens with different log-probs at each step, with rollout TP=2. Counts appear below the lines. The control keeps FlashAttention-3 on the actor and disables batch invariance on both sides.</em>
</p>

The experts account for 28.99B of the thinker's 31.72B parameters. I froze them in the early runs to fit on two H20s. Once I could train them too, I counted how many expert weights actually changed at each sync in layers 0 and 47.

At the default learning rate of 3e-6, only 1.38% to 3.92% of those weights changed across three syncs. I raised the learning rate to 1e-4 to push that fraction up to 38.8% to 79.0%. The log-probs still matched. Meanwhile, average response length in the TP=2 run went from 110 to 922 to 1 token over those three steps. Every response in that last batch ended after one token and the gradient norm was zero.

<details markdown="1">
<summary>Step counts and mismatches by configuration</summary>

All runs used the 48-layer thinker on H20s with CUDA graphs enabled on the rollout. The last two columns count mismatched response tokens per step. A dash means I have no corresponding control.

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

On the short workload the same two generation times kept coming up in the logs, 2.03 and 4.03 seconds. It turned out that the trainer checked for a finished rollout every two seconds. A pair of runs that actually took 1.99 and 2.01 seconds, for example, could show up as two and four seconds.

I shortened the polling interval to 0.05 seconds and reran the workloads below. Each step used 16 prompts with two samples apiece. Letting the model stop on its own gave about 3,300 response tokens per step. Forcing every response to 1,024 tokens gave exactly 32,768.

<p align="center">
<img src="/assets/figures/2026-12-22-bitwise-on-policy-qwen3-omni/step_time.svg" alt="Time spent on generation, log-prob recomputation, actor updates and weight sync across four workloads." width="100%">
<br>
<em>Figure 3. Mean time per step over steps 2 through 7, one run per configuration, rollout TP=2. The first three groups used two H20s with the rollout engine resident in GPU memory. In the last group, training and generation took turns using the memory on four H20s. That group has its own scale.</em>
</p>

Look at the first two bars on the left. With `true_on_policy` on, generation went from 1.81 to 3.32 seconds, yet the step got shorter, from 12.57 to 11.20 seconds. The biggest change was in weight sync, which fell from 6.40 to 3.96 seconds.

I ran the short workload again and timed the pieces of the sync separately. PEFT's default merge on each rank's shards took 2.62 seconds. The code I'd written to get identical weights, merging full tensors in bf16 on the GPU, took 0.42 seconds. The merge alone saved 2.20 seconds, more than the extra time spent generating. In a short-response run with frozen experts and no adapters to merge, step time went up from 10.53 to 11.93 seconds.

At 1,024 tokens per response, LoRA generation took an extra 10.42 seconds. The whole step took an extra 4.81 seconds, or 16%. Subtract weight sync from both runs and the increase comes to 35%. At the same response length, steps with frozen experts took 20% longer. In the four-GPU run with trainable experts, I offloaded parameters and optimizer state to the CPU between phases. Recomputing log-probs, updating the actor and syncing the weights took 62 to 68 seconds between them. The increase for the whole step was 5%.

<details markdown="1">
<summary>Timings by phase in seconds</summary>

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

I only have timings with the default two-second poll for a few other short-response runs. At TP=1, LoRA took 12.89 seconds either way and steps with frozen experts went from 10.70 to 14.48 seconds. At TP=2 with trainable experts and CPU offload between phases, the mean went from 56.29 to 55.61 seconds. Individual steps ranged from 54.0 to 57.4 seconds.

</details>

I also ran the sampler alone at TP=2, with 32 requests of 512 tokens each. Averaged over four runs after warmup, throughput was 3,243 tokens/s by default. Batch invariance alone brought it down to 1,749 tokens/s. Adding `hf_numerics` brought it down to 1,497 tokens/s. Most of the throughput loss was already there with batch invariance alone.

I couldn't isolate the cost of running the experts twice from these timings. Mean actor update time actually fell slightly in all four comparisons.

## A regression after a vLLM upgrade

**December update.** After a vLLM upgrade the two counters diverged again, this time on a small, randomly initialized thinker. I use it as a two-GPU regression test. I check both counters on two consecutive steps, with a nonzero gradient, an optimizer update and a weight sync in between.

I had measured step times on vLLM 0.33.0, where both test steps passed. With 0.35.0 the small TP=2 test reported 120 mismatches on step one and 136 on step two. The largest difference was just 4.77e-7. The actor still agreed with itself.

This time I could reproduce the difference starting from logits. The V2 sampler uses a blockwise Triton kernel to compute log-probs. I fed it 2,048 rows of random bf16 logits over a vocabulary of 151,936 and compared the sampled entries with fp32 `log_softmax` followed by `gather`. The two methods disagreed on 334 rows. With [the V2 kernel on the actor as well](https://github.com/verl-project/verl/pull/9208), the 48-layer TP=2 runs on 0.35.0 came back clean for four LoRA steps and three steps with frozen experts.

The CPU tests for RMSNorm, residual addition, RoPE and routing never run that GPU kernel.

On a new setup I now leave `bypass_mode` off for the first two steps and check that both counters read zero. Then I can turn it on and use the sampler's log-probs directly as `old_log_probs`. Skipping that actor pass saved 1.14 and 1.64 seconds per step in the two LoRA workloads in Figure 3. For the longer responses, that brought the overhead down from 16% to 11%. Once that pass is gone, verl can no longer compute the second counter.

## What the comparison covers

I compared the log-probs of the tokens the model sampled. I didn't check every entry in the vocabulary. These were short runs on synthetic text, mostly one run per configuration. I have no data on whether matching the log-probs helps convergence on a real task.

All the GPUs were Hopper. I only exercised the thinker's text path. The actor currently raises an error if a batch contains image, audio or video features.

## Code and settings

Full-parameter training with TP=1 landed in [verl-omni #898](https://github.com/verl-project/verl-omni/pull/898). I set `actor_rollout_ref.model.true_on_policy=true` and used the synchronous trainer with `temperature=1`, `top_p=1`, `top_k=-1` and prefix caching disabled. The [configuration guide](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md) lists the remaining settings. The trainer reports incompatible ones together at startup.

Rollout TP support landed in [vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051). The LoRA and actor-side TP changes used here are still under review in [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952).

I drew on [verl's DeepSeek-V4 true on-policy recipe](https://github.com/verl-project/verl/pull/7688) and [vLLM's batch invariance implementation](https://docs.vllm.ai/en/stable/features/batch_invariance/). [verl #8025](https://github.com/verl-project/verl/pull/8025) adds the rollout comparison. [verl #8026](https://github.com/verl-project/verl/pull/8026) adds the comparison between actor passes and enables batch invariance on the actor. The rollout operators live in [vLLM-Omni #8186](https://github.com/vllm-project/vllm-omni/pull/8186).

This post is cross-posted from [my blog](https://cr-gao.github.io/blog/2026/bitwise-on-policy-qwen3-omni/), which also has a [Chinese version](https://cr-gao.github.io/blog/2026/bitwise-on-policy-qwen3-omni/zh/).
