---
layout: post
title: "Zero Mismatch Across NVIDIA H20 and Huawei Ascend 950DT on DeepSeek-V4.1-Flash"
author: "Rong Liu (Huawei Ascend), XiaoXin Wang (Huawei Ascend), YongQiang Ma (Huawei Ascend), and Ao Shen (Inferact)"
date: 2026-12-15 09:00:00 +0000
summary: "Bitwise-identical FP32 log-probabilities (logp diff = 0, ratio = 1.0) between NVIDIA H20-3e vLLM rollout and Huawei Ascend 950DT PyTorch NPU GRPO training forward on DeepSeek-V4.1-Flash-1017 across live LoRA updates."
image: /assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/hero.png
social_image: /assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/hero.png
math: true
tags:
  - reinforcement-learning
  - deepseek
  - hardware
  - vllm-ascend
---

<p align="center">
<img src="/assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/hero.png" alt="Zero Mismatch RL on DeepSeek-V4.1-Flash across NVIDIA H20-3e and Huawei Ascend 950DT" width="100%">
</p>

In [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl), the REINFORCE Zero authors showed that the rollout-to-learner gap in reinforcement learning (RL) splits into two distinct phenomena: **weight lag** (smooth and well-behaved under plain importance sampling) and **kernel mismatch** (spiky numerical drift even at identical weights). Eliminating kernel mismatch—reaching exact bitwise identity between rollout and the learner's training forward—unlocked simple, stable RL on single-vendor NVIDIA GPU and AMD MI355X stacks.

What happens when RL rollout and RL training run on **different silicon vendors inside the same RL loop**?

In this post, we extend bitwise-identical train-inference alignment across hardware vendors on **`DeepSeek-V4.1-Flash-1017`**, running rollout in **`vLLM 0.31.0` on `4× NVIDIA H20-3e` GPUs** and GRPO LoRA training in **PyTorch NPU (`torch_npu`) on `8× Huawei Ascend 950DT` NPUs**.

> [!IMPORTANT]
> **What we measure (scope of the zero-mismatch guarantee).**
> We establish **strict bitwise FP32 identity** of sampled-token raw model log-probabilities directly between the **NVIDIA H20-3e `vLLM` rollout engine** and the **Huawei Ascend 950DT PyTorch NPU GRPO trainer's differentiable forward pass** (`_CanonicalLayerAutograd` + `_CanonicalHeadLogprobAutograd`). Before every `optimizer.step()`, every sampled token satisfies `train_new_lp == rollout_lp` in exact IEEE-754 FP32 bits (`train_vs_rollout_bit_diffs = 0`, exact pre-update raw-policy ratio `ratio == 1.0`, `clip_frac = 0.0`). Backward gradients are computed via a surrogate native-BF16 Jacobian recomputation over the trainable LoRA layers.
>
> **Why `vLLM-Ascend` appears in our 8-NPU harness:** Training itself runs in PyTorch NPU, not inside `vLLM-Ascend`. Because our LoRA trainer updates only layers `35..39` while keeping layers `0..34` frozen, our 8-NPU test harness hosts the shared 40-layer Scheme-1 weights in a co-located `vLLM-Ascend` (V2 ModelRunner) process so the trainer reuses those weights zero-copy, consumes frozen Layer-34 activations, and simultaneously cross-checks `vLLM` ↔ `vLLM-Ascend` engine-level parity. Standalone training frameworks (e.g., MindSpeed or Megatron-LM) invoke the same canonical operator library directly and do not require `vLLM-Ascend` on the training cluster.

**TL;DR**

- **Packed Scheme-1 canonical operators across NVIDIA and Ascend.** Keeping `DeepSeek-V4.1-Flash-1017`'s FP4-E2M1 routed experts, FP8-E4M3FN dense weights, `UE8M0` scales, and POSIX `mmap` Engram tables packed, all **20 / 20** canonical operator SHA-256 digests (Gate 1), all **40 / 40** layer hidden-state 16-hex-character SHA-256 prefixes, and full-vocabulary FP32 logits and log-probabilities by full SHA-256 digest (Gate 2) matched across `4× H20-3e` and `8× Ascend 950DT`, with **0** prefill-vs-decode mismatches on both clusters.
- **Strict train-inference zero mismatch across live LoRA updates (Gate 4, `B = 32`, `max_new_tokens = 2,048`).** Across two synchronous GSM8K GRPO steps (**8,415 verified response tokens**, observed lengths 44–261 tokens), the Ascend 950DT PyTorch NPU trainer's differentiable forward matched H20-3e `vLLM` rollout on **8,415 / 8,415 tokens with 0 mismatched FP32 log-probabilities** (`logp_max_abs_diff = 0.0`, `rollout_probs_diff_max = 0.0`, `train_pre_update_ratio_max_abs_err = 0.0`, Schulman `ppo_kl = 0.0`), including **5,090 tokens** in Step 1 after synchronizing updated LoRA weights (`943da167… → b237210a… → b0d60555…`).
- **Measured cost and open optimization targets.** Summed measured phase runtimes were `51.16 min` (Step 0, 3,325 tokens) and `73.61 min` (Step 1, 5,090 tokens). Full 5-layer Ascend 950DT GRPO training (canonical forward + native-BF16 backward + gradient clipping + FP32 AdamW update + adapter export) took `4.22 min` and `6.07 min` (~8% of step time), while the frozen 40-layer eager-PyTorch Ascend pass accounted for `28.41 min` and `38.62 min`.

---

## 1. Why Heterogeneous Silicon Breaks Zero-Mismatch RL

Heterogeneous post-training deployments—pairing high-HBM NVIDIA H20-3e GPUs for autoregressive rollout with Huawei Ascend 950DT NPUs for RL training—introduce cross-ISA numerical drift even in synchronous RL with zero weight lag.

Within one vendor, achieving `logp diff = 0` already requires eliminating batch-size variance, prefill-vs-decode kernel splits, and non-deterministic parallel reductions. Crossing between CUDA / PTX / Hopper Tensor Cores (BF16/FP8/INT8) and CANN / BiSheng / Da Vinci Cube & Vector Cores introduces five additional divergence mechanisms:

1. **Matrix-multiply accumulation order and internal rounding.** Hopper Tensor Cores and Da Vinci Cube units tile `K`-reductions differently and do not share intermediate floating-point accumulator order.
2. **Vendor transcendental and reciprocal implementations.** Hardware or library implementations of `exp`, `log`, `rsqrt`, `sqrt`, `div`, and `sigmoid` are not bit-identical across CUDA and CANN; small per-layer differences can amplify across deep quantized MoE and 20-step Sinkhorn stacks.
3. **Implicit FMA contraction.** Compiler-emitted fused multiply-add versus separate rounded multiply-then-add can diverge bit-for-bit across toolchains.
4. **Prefill/decode and ragged-batching splits.** Attention, sparse indexing, and MoE dispatch kernels typically alter reduction order as sequence length or batch size changes.
5. **Hardware-specific quantized weight repacking.** Serving stacks repack FP8 and FP4 weights into vendor-specific layouts and apply backend-dependent online activation quantization.

`DeepSeek-V4.1-Flash-1017` exercises all five simultaneously: 40 backbone layers (`hidden_size = 5,120`), 384 FP4-E2M1 routed experts per layer (`top-6`, `sqrtsoftplus` gating, `swiglu_limit = 10.0`), FP8-E4M3FN dense attention and shared experts with `UE8M0` scales, Hyper-Connections (`hc_mult = 4`, 20 Sinkhorn iterations), a multi-ratio KV compressor (`compress_ratios` of `0 / 2 / 1`), two-level sparse attention indexing (`index_topk = 512`, `candidate_source_layer_id = 20`, with `index_source_layer_ids` including Layer 36 inside our trainable top-5 layers), and off-HBM Engram N-gram embedding tables at Layers 1 and 14.

---

## 2. Shared Numerical Contract and Heterogeneous RL Loop

To eliminate cross-vendor mismatch between H20-3e rollout and the Ascend 950DT **differentiable GRPO training forward pass**, both sides execute the exact same canonical operator contract while keeping backward propagation fast and bounded in memory on Ascend 950DT.

![Cross-vendor DeepSeek-V4.1-Flash RL loop](/assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/architecture.svg)

*Figure 1: Heterogeneous DeepSeek-V4.1-Flash RL loop. Bitwise FP32 identity (`0` mismatched log-probabilities) is enforced directly between H20-3e `vLLM` rollout (`rollout_lp`) and the Ascend 950DT PyTorch NPU GRPO trainer's differentiable forward (`train_new_lp`) as an explicit gate before `optimizer.step()`, guaranteeing exact pre-update raw-policy ratio `ratio == 1.0`. Frozen layers `0..34` share the same 8-NPU Scheme-1 weights (co-hosted in `vLLM-Ascend`, which also provides an auxiliary engine-level cross-check).*

Four building blocks define this contract:

1. **Three-Slice Ozaki-I GEMM via Exact INT8 × INT8 → INT32.** Floating-point matrix engines disagree across vendors, whereas exact integer matrix multiplication (`INT8 × INT8 → INT32`, within INT32 accumulator bounds) is associative and bit-identical between NVIDIA `torch._int_mm` and Huawei Ascend `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)`. Each operand is aligned to a row- or column-specific maximum exponent and split into three signed 7-bit magnitude slices (`[-127, 127]`, representing 21 aligned magnitude bits). Selected triangular INT8 partial products accumulate in INT32 and are reconstructed in a fixed FP32 addition order on both devices.
   - *Numerical caveat:* This provides a reproducible cross-architecture contract, not an exact reproduction of an ideal FP32 dot product. The three-slice representation has finite dynamic range—large within-row exponent spreads can truncate low-order bits—and fixed-order FP32 reconstruction still introduces rounding. Per-row scaling removes one major source of batch dependence, and we verify batch invariance separately on the target operators and end-to-end execution paths.
2. **Explicitly Ordered Nonlinear Primitives and Fixed Reduction Trees.** Nonlinear primitives (`rcp`, `rsqrt`, `sqrt`, `exp2`, `exp`, `log`, `sigmoid`, `silu`, `softplus`, `rmsnorm_xarch`, `log_softmax_xarch`, and 20-step Hyper-Connections Sinkhorn) are implemented with explicitly ordered IEEE-754 arithmetic and bit operations, avoiding reliance on vendor-specific transcendental libraries. Fixed pairwise reduction trees (`tree_sum`, `tree_max`) and `+0.0` zero canonicalization eliminate reduction-order variance across architectures and batch shapes.
3. **Canonical-Forward / Native-BF16-Backward Differentiable Training.** To make the PyTorch NPU trainer's actual GRPO forward pass (`train_new_lp`) bit-identical to H20-3e rollout without writing custom integer backward kernels for Ozaki-I, we wrap trainable layers (`35..39`) and the language-model head in two custom PyTorch `torch.autograd.Function` primitives:
   - `_CanonicalLayerAutograd`: In `forward`, casts live FP32 LoRA parameters to BF16 via CPU (matching the safetensors export bit-for-bit) and executes the exact ragged-batched `XArchLayer.forward_batch` kernel over micro-batches of 8 trajectories. In `backward`, recomputes the differentiable native-BF16 Jacobian one trajectory at a time (using frozen packed FP4/FP8 linear functions that avoid retaining full dequantized BF16 weights for backward) and accumulates gradients into the upstream activations and live LoRA parameters.
   - `_CanonicalHeadLogprobAutograd`: In `forward`, runs canonical HC pre-mix, `rmsnorm_xarch`, pre-packed Ozaki-I `lm_head`, and `log_softmax_xarch`. In `backward`, computes chunked (`128`-token) analytical softmax and `lm_head` gradients to keep logits memory bounded before backpropagating through final RMSNorm and HC pre-mix.
4. **Unified Parity Metrics.** We compare raw model log-probabilities (under stochastic sampling `temperature = 0.7`, `top_p = 0.95`) and report the exact count of unequal FP32 bit patterns (`bit_diffs`), `logp_max_abs_diff`, `rollout_probs_diff_max`, nonnegative Schulman `ppo_kl` (`mean(exp(Δ) - Δ - 1)`), pre-update ratio max error (`max |exp(train_new_lp - rollout_lp) - 1.0|`), and pre-update clip fraction.

---

## 3. Scheme-1 Native Quantized Execution and Engine Integration

### Experimental Setup

| Component | Configuration |
|---|---|
| **Model & checkpoint** | `DeepSeek-V4.1-Flash-1017`, Scheme-1 native quantized format (FP4 routed experts + FP8 dense + `UE8M0` scales + `mmap` Engram); both clusters matched sampled base-weight fingerprint `8a5fbdd58c580455…` |
| **Rollout cluster** | `4× NVIDIA H20-3e` (`141 GiB HBM3e/GPU`), `vLLM 0.31.0`, load time `72.49 s` |
| **Training cluster** | `8× Huawei Ascend 950DT` (`950DT_9582`, `96 GiB HBM/NPU`), **PyTorch NPU (`torch_npu`) GRPO LoRA Trainer** (`layers 35..39`, `train_micro_batch = 8`, rank `4`, `alpha = 16`, `20` LoRA pairs = `616,960` trainable params, FP32 AdamW, exported adapter `1,237,472 bytes` / `1.24 MB`) |
| **Shared weight host (Ascend)** | Co-located `vLLM 0.30.0` + `vLLM-Ascend` (`V2 ModelRunner`, metadata recorded as `unknown`, load time `211.75 s`) hosting the 8-NPU frozen Scheme-1 weights for layers `0..34` and performing an auxiliary engine-level cross-check |
| **Dataset & sampling** | GSM8K `train.jsonl`, stochastic sampling (`temperature = 0.7`, `top_p = 0.95`), raw model log-probabilities compared |
| **Transport** | Atomic file-based SHA-256 relay across separate cluster networks (no reverse SSH tunnels) |

### 3.1 Keeping FP4 and FP8 Weights Packed

Decompressing all 384 FP4 routed experts per layer across 40 layers into BF16 would inflate memory far beyond a single 4-GPU H20 node. Instead, both rollout and training forward run **Scheme 1 (Native Quantized Path)** directly on packed `uint8` FP4/FP8 weights and `uint8` `UE8M0` scales:

- **Significand-preserving decoding.** For finite FP4-E2M1 (1 mantissa bit) and FP8-E4M3FN (3 mantissa bits) values, multiplying by a power-of-two `UE8M0` scale (`2^(e - 127)`) shifts only the exponent and preserves the significand. Whenever the scaled value lies within the exactly representable BF16 range (excluding overflow, underflow, or exceptional encodings), dequantization introduces no additional rounding. This property applies strictly to decoding the stored quantized weights; it does not remove model quantization error or subsequent Ozaki-I GEMM approximation error.
- **Off-HBM `mmap` Engram tables.** The FP8+UE8M0 Engram tables at Layers 1 and 14 are mapped via POSIX `mmap` directly from the checkpoint shards rather than loaded into device HBM. Deterministic CPU `int64` N-gram hashing (`NgramHashState`) gathers only the active token rows per batch bit-identically on x86_64 and aarch64 before transferring them to the accelerator.
- **Complete Layer-34 shared-state handoff.** Because Layer 35 consumes Layer 32's sparse `topk_idxs_raw` and Layer 36 is itself an `index_source` layer reading Layer 20's `index_k` and `candidates`, the frozen `0..34` forward dumps all six Layer-34 state tensors (`h`, `pre_mix`, `compress_kv`, `topk_idxs_raw`, `index_k`, `candidates`) per trajectory. This handoff reproduced canonical forward values bit-for-bit across all tested trajectories (up to 379 total prompt-plus-response tokens in Gate 4), with a configured maximum model length of 4,096 tokens.

### 3.2 Non-Invasive Integration and Parity-Preserving Optimizations

On H20-3e, `vLLM` loads `XArchDeepseekV41ForCausalLM` non-invasively through `ModelRegistry.register_model("DeepseekV41ForCausalLM", ...)` and routes log-probability computation through canonical `log_softmax_xarch` (patching `Sampler.compute_logprobs`). The same plugin runs on Ascend 950DT (also patching V2 `compute_token_logprobs`) so the PyTorch NPU trainer can share the 8-NPU weights zero-copy while cross-checking engine-level parity. No core `vllm/` or `vllm_ascend/` source files are modified.

Four optimizations preserved `0` cross-vendor mismatches across our parity gates while making `B = 32` rollouts and canonical-forward training tractable:

1. **Pre-packed dense and `lm_head` Ozaki-I weights.** Dense projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, shared experts, gate, compressor, indexer, `engram.wkv`) and the `129,280 × 5,120` `lm_head` are Ozaki-packed into `int8` slices once at model load time.
2. **Zero-FMA CUDA Triton Ozaki-I and fused `FP4-to-Ozaki` kernels on H20-3e.** Inline PTX `add.rn.f32` / `mul.rn.f32` disables FMA contraction so Triton matches PyTorch/Ascend rounding bit-for-bit, while `_fp4_to_ozaki3_bcat_t_kernel` fuses packed FP4+UE8M0 decoding directly into contiguous Ozaki-I slices without materializing intermediate BF16 weight matrices.
3. **Ragged batching across rollout and training forward.** Active requests in a scheduler step (`B = 32` decode on H20-3e; `micro_batch = 8` prefill in Ascend 950DT training) are packed into a single `[1, T, ...]` token stream for dense, Hyper-Connections, Engram, MoE, and `lm_head` passes, while isolating per-request KV, compressor, indexer, and Engram hash state by each request's first physical KV block ID.
4. **Vectorized sparse attention (`sparse_attn_xarch`).** Replaces per-token Python loops with batched Ozaki-I `Q @ K^T` GEMMs over chunks of four query positions (`chunk_t = 4`), reusing pre-packed KV weights across chunks, plus deterministic tie-free left-packing of valid window and compressed indices. Because pairwise `tree_sum` over `+0.0`-canonicalized values is invariant to trailing `+0.0` padding under our fixed tree layout, chunked vectorized `tree_sum(probs * V)` preserved prefill-versus-decode parity in our tested configurations.

Low-level integration details (`ModelRegistry` pinning on Ascend, V2 logprob hooks, single-NPU LoRA backward with frozen packed weights, and contiguous cross-NPU transfers) are documented in Appendix C.

---

## 4. Progressive Verification Gates and Gate 4 GRPO Results

We validated cross-vendor bitwise identity progressively across four gates (all 18 local run artifacts SHA-256 audited in `manifest.json`):

- **Gate 1 (20 / 20 Scheme-1 Operators):** All 20 canonical operator SHA-256 digests (`dequant_fp8`, `act_quant_fp8`, `linear_fp8`, `dequant_fp4`, `linear_fp4`, `fp4_act_e8m0`, `fp4_act_e4m3`, `rmsnorm_1e20`, `softplus`, `sqrtsoftplus`, `silu`, `sigmoid`, `log_softmax`, `hc_mixes`, `hc_pre`, `hc_post`, `hc_comb`, `rope_fwd`, `rope_inv`, `sparse_attn`) matched across H20-3e and Ascend 950DT, with `0` sparse-attention prefill-vs-decode diff at the final tested position.
- **Gate 2 (Full 40-Layer Parity):** All 40 layer hidden-state 16-hex-character SHA-256 prefixes matched across `4× H20-3e` and `8× Ascend 950DT`; full-vocabulary FP32 logits (`91e657d1…`) and log-probabilities (`08465fa2…`) matched by full SHA-256 digest, with `0` prefill-vs-decode mismatches on both clusters.
  - *Native-fidelity caveat:* On an 8-token greedy GSM8K smoke test (`' Natalia sold 48/2 ='`), the canonical forward reproduced all `8 / 8` native H20 `vLLM` token IDs, while the underlying log-probabilities differed (for example, on token 6: `−0.380581` canonical vs. `−0.081684` native `vLLM`, `|Δ| = 0.298897`). This smoke test establishes greedy-token agreement only, not native log-probability fidelity.
- **Gate 3 (`B = 4` smoke loop):** Across two GRPO steps (`2 prompts × 2`, `16`-token cap, `64` tokens/step), both pre-update Step 0 and post-LoRA-update Step 1 achieved `0` cross-vendor log-probability mismatches (details in Appendix B).

**Gate 4 (`B = 32`, `max_new_tokens = 2,048`, `max_model_len = 4,096`)** exercised two full synchronous GRPO steps on GSM8K (`8 prompts × 4 completions = 32` stochastic trajectories per step) with our **Canonical-Forward / Native-BF16-Backward PyTorch NPU GRPO Trainer**. H20-3e `vLLM` generated trajectories in `B = 32` ragged decode, while the Ascend 950DT trainer computed `train_new_lp` in `micro_batch = 8` prefill—demonstrating cross-vendor train-inference parity, batch invariance, prefill-vs-decode parity, and live LoRA weight synchronization under the tested batch shapes and observed sequence lengths. All 64 completions terminated naturally with finish reason `stop` well below the configured 2,048-token ceiling (44–261 response tokens; up to 379 total prompt-plus-response tokens; aggregate mean ~131.5 response tokens).

### Table 1: Gate 4 Train-Inference Bitwise Parity (`Ascend 950DT Trainer Fwd == H20-3e vLLM Rollout`)

<style>
.xarch-table-wrap { overflow-x: auto; margin: 1rem 0; }
.xarch-table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.xarch-table th, .xarch-table td { padding: 0.5rem 0.7rem; vertical-align: middle; }
.xarch-table th.num, .xarch-table td.num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.xarch-table th.nowrap, .xarch-table td.nowrap { white-space: nowrap; }
</style>

<div class="xarch-table-wrap">
<table class="xarch-table">
<thead>
  <tr>
    <th class="nowrap">RL Step</th>
    <th class="num">Tokens</th>
    <th class="num">Length (min / mean / max)</th>
    <th class="num">Train-Fwd vs. Rollout Mismatches</th>
    <th class="num">Pre-Update Ratio Err</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="nowrap"><strong>Step 0</strong> (LoRA contrib = 0)</td>
    <td class="num">3,325</td>
    <td class="num">44 / 103.9 / 171</td>
    <td class="num"><strong>0</strong></td>
    <td class="num"><strong>0.0</strong></td>
  </tr>
  <tr>
    <td class="nowrap"><strong>Step 1</strong> (post-LoRA sync)</td>
    <td class="num">5,090</td>
    <td class="num">77 / 159.1 / 261</td>
    <td class="num"><strong>0</strong></td>
    <td class="num"><strong>0.0</strong></td>
  </tr>
  <tr>
    <td class="nowrap"><strong>Total</strong> (64 responses)</td>
    <td class="num"><strong>8,415</strong></td>
    <td class="num">44 – 261</td>
    <td class="num"><strong>0 / 8,415</strong></td>
    <td class="num"><strong>0.0</strong></td>
  </tr>
</tbody>
</table>
</div>

*Batch configuration: `B = 32` (`8 prompts × 4 completions`) per step, configured `max_new_tokens = 2,048` ceiling. On both steps, `logp_max_abs_diff = 0.0`, `rollout_probs_diff_max = 0.0`, Schulman `ppo_kl = 0.0`, `train_pre_update_clip_frac = 0.0`, and the auxiliary co-located `vLLM-Ascend` engine check also recorded `0 / 8,415` mismatches (`train_vs_verify_bit_diffs = 0`).*

### Table 2: Gate 4 Live LoRA Updates and Weight Synchronization

<div class="xarch-table-wrap">
<table class="xarch-table">
<thead>
  <tr>
    <th class="nowrap">RL Step</th>
    <th class="nowrap">Active Weights Fingerprint (before → after)</th>
    <th class="num">Ascend Grad Norm</th>
    <th class="num">Ascend LoRA B L2</th>
    <th class="num">Train-Batch Acc / Reward*</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="nowrap"><strong>Step 0</strong></td>
    <td class="nowrap"><code>943da167… → b237210a…</code></td>
    <td class="num">0.008615</td>
    <td class="num">0.056461</td>
    <td class="num">87.50% / 0.9563</td>
  </tr>
  <tr>
    <td class="nowrap"><strong>Step 1</strong></td>
    <td class="nowrap"><code>b237210a… → b0d60555…</code>†</td>
    <td class="num">0.007781</td>
    <td class="num">0.087811</td>
    <td class="num">90.62% / 0.9719</td>
  </tr>
</tbody>
</table>
</div>

*\*Steps 0 and 1 sample different GSM8K training prompts; these training-batch accuracies confirm valid trajectories rather than a statistically significant learning gain. †Step 1 trains on the updated policy `b237210a…` produced by Step 0 after relaying the `1.24 MB` LoRA adapter back to H20-3e `vLLM`; the post-Step-1 state `b0d60555…` has no subsequent rollout in this two-step run.*

---

## 5. Measured Runtime Cost and Open Limitations

### Where Step Time Goes on Gate 4 (`B = 32`)

Summed across the three measured compute phases, Step 0 took **`51.16 min`** (3,325 tokens) and Step 1 took **`73.61 min`** (5,090 tokens):

- **Ascend 950DT frozen 40-layer pass + Layer-34 capture** (`28.41 min` / `38.62 min`, `~53–56%` of summed phase time; `1.95–2.20 tok/s` aggregate) is the single largest bottleneck.
- **H20-3e `vLLM` canonical rollout** (`18.53 min` / `28.92 min`, `~36–39%` of summed phase time; `2.93–2.99 tok/s` aggregate) runs zero-FMA CUDA Triton Ozaki-I and fused `FP4-to-Ozaki` kernels.
- **Ascend 950DT 5-layer PyTorch NPU GRPO training (canonical forward + native-BF16 backward + gradient clipping + FP32 AdamW update + adapter export)** (`4.22 min` / `6.07 min`, `~8%` of summed phase time) adds only modest overhead while completely eliminating the train-forward log-probability mismatch.

### Current Limitations and Next Steps

1. **Straight-through native-BF16 backward Jacobian.** Our trainer achieves exact `0`-mismatch canonical forward values (`train_new_lp == rollout_lp`, `ratio == 1.0`), while the backward pass recomputes a native-BF16 Jacobian rather than differentiating through Ozaki-I integer slicing. Evaluating long-horizon RL gradient fidelity against fully differentiable canonical backward ops remains open work.
2. **Ascend kernel fusion and removing redundant layers `35..39`.** While H20-3e executes zero-FMA CUDA Triton kernels for Ozaki-I reconstruction and fused `FP4-to-Ozaki` weight slicing, Ascend 950DT currently executes FP4 dequantization and Ozaki slicing in eager PyTorch. Porting these kernels to Ascend Triton or AscendC—and stopping the frozen base pass at Layer 34 instead of also running layers `35..39` for the auxiliary engine check—are primary optimization hypotheses pending profiling.
3. **Standalone PyTorch NPU LoRA trainer vs. full-parameter distributed RL frameworks (`verl` + `MindSpeed` / `Megatron-LM`).** This experiment used a lightweight standalone PyTorch NPU trainer updating rank-4 LoRA adapters on layers `35..39` (`616,960` trainable params) while keeping the Scheme-1 FP4/FP8 base weights immutable. Integrating our canonical operator library into full-parameter distributed trainers (`MindSpeed` / `Megatron-LM` orchestrated by `verl`) with per-step quantized weight export remains open work.
4. **Synchronous 2-step horizon and cross-cluster relay.** Because our H20-3e and Ascend 950DT clusters sit on separate networks, trajectories and `1.24 MB` LoRA checkpoints traversed an atomic file-based SHA-256 relay without reverse SSH tunnels; colocated heterogeneous clusters could evaluate direct RDMA or collective bridges. Longer multi-step runs and asynchronous lag-`N` RL pipelines (as in REINFORCE Zero) remain to be evaluated.

---

## 6. Open Source, Personal-Fork Pull Requests, and Reproduction

All canonical operator libraries, non-invasive `vLLM` / `vLLM-Ascend` plugins, Canonical-Forward / Native-BF16-Backward PyTorch NPU GRPO trainer, CPU unit tests, and audited manifests for `DeepSeek-V4.1-Flash-1017` are published on **personal-fork pull requests** for review prior to any upstream submission:

| Repository | Personal-Fork PR (Pinned Head Commit) | Contents |
|---|---|---|
| **zero-mismatch-rl** | [Ronald1995/zero-mismatch-rl#1](https://github.com/Ronald1995/zero-mismatch-rl/pull/1) (`a645001f`) | DeepSeek-V4.1-Flash case study (`cases/deepseek-v4.1-flash-xarch-h20-ascend950/`), audited `manifest.json`, and H20-3e ↔ Ascend 950DT orchestrators (`xarch/deepseek_v41/`) |
| **vllm-ascend** | [Ronald1995/vllm-ascend#9](https://github.com/Ronald1995/vllm-ascend/pull/9) (`a683ab88`) | Ascend 950DT Scheme-1 canonical ops, Canonical-Forward PyTorch NPU GRPO trainer, co-located `vLLM-Ascend` V2 plugin/daemon (`examples/xarch_zero_mismatch/`), and 6 CPU unit tests (`tests/ut/ops/test_xarch_dsv41_ops.py`) |
| **vllm** | [Ronald1995/vllm#24](https://github.com/Ronald1995/vllm/pull/24) (`10836944`) | Out-of-tree `vLLM` plugin (`examples/offline_inference/xarch_zero_mismatch/`), zero-FMA CUDA Triton Ozaki-I & fused `FP4-to-Ozaki` kernels, and H20-3e rollout daemon |

### Quick Verification Commands

1. **CPU operator & autograd contract tests (in `Ronald1995/vllm-ascend#9`, commit `a683ab88`; no GPU/NPU required):**
   ```bash
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_xarch_dsv41_ops.py
   # Reported result in PR #9: 6 passed, 1 warning in 1.31s
   ```
   Verifies 0-SFU primitives, pre-packed Ozaki-I batch invariance (`B = 6` vs. `B = 1`), fused FP4 gate+up parity, vectorized `sparse_attn_xarch` prefill == decode parity, `_CanonicalHeadLogprobAutograd` exact bitwise forward & `cos_sim > 0.999` backward gradients, and a mock-layer contract test for `_CanonicalLayerAutograd` (exact forward parity and non-zero LoRA gradients on a synthetic layer).
2. **Locally audited artifact manifest (recorded in `Ronald1995/zero-mismatch-rl#1`, commit `a645001f`):**
   - `cases/deepseek-v4.1-flash-xarch-h20-ascend950/manifest.json`: all `18 / 18` recorded result and checkpoint artifact SHA-256 digests were verified against the local run outputs (including the Gate 4 `8,415`-token run).
   - *Reproducibility note:* PR #1 commits the manifest, case write-up, and core operator/orchestrator code; the raw binary/JSON rollout outputs and cluster-specific checkpoint paths remain local and must be supplied or configured to re-run end-to-end hardware verification or offline digest re-hashing from a fresh checkout.
3. **Cross-architecture operator & end-to-end scripts (in `Ronald1995/zero-mismatch-rl#1`, commit `a645001f`):**
   - Operator parity & `S = 700` sparse-attention check (checks prefill-vs-decode at positions `0`, `50`, and `699`, and runs 32 sequential single-token decode calls):
     ```bash
     python xarch/deepseek_v41/test_fast_ops_2k.py --backend <cuda|npu> --out <output.json>
     ```
   - End-to-end 2-step DeepSeek-V4.1-Flash GRPO (`B = 32`, `max_new_tokens = 2,048`):
     Run `xarch/deepseek_v41/orchestrate_dsv41_2steps_b32_2k.py` across a `4× H20-3e` (`vLLM 0.31.0`) rollout node and an `8× Ascend 950DT` (PyTorch NPU trainer + co-located `vLLM-Ascend` V2 weight host) training node. Before running, place DeepSeek-V4.1's reference `engram.py` at `xarch/deepseek_v41/ref_inference/engram.py` (providing `EngramLayout` and `NgramHashState`) and update the local `BASE` directory and cluster-specific path constants (`H20_CODE`, `H20_WORK`, `H20_CKPT`, `H20_GSM8K`, `N950_CODE`, `N950_WORK`, `N950_CKPT`) for your environment.

---

## Appendix

### A. Metric Definitions

- **`bit_diffs` (Mismatched FP32 Log-Probabilities):** Count of sampled-token raw model log-probability values whose IEEE-754 `uint32` bit patterns differ between two stages (not a count of individual differing bits).
- **`ppo_kl`:** Both the Gate 4 canonical-forward trainer (`dsv41_950_trainer.py`) and the auxiliary verification daemon (`dsv41_950_vllm_trainer_daemon.py`) use the nonnegative Schulman-style estimator $\operatorname{mean}(\exp(\Delta) - \Delta - 1)$ for $\Delta = \log p_{\text{target}} - \log p_{\text{rollout}}$. (The archived Gate 3 smoke run used signed $\operatorname{mean}(\Delta)$, which also evaluates to exact `0.0` at bitwise identity.)
- **`train_pre_update_ratio_max_abs_err` and `train_pre_update_clip_frac`:** Maximum over all sampled tokens of $|\exp(\log p_{\text{train}} - \log p_{\text{rollout}}) - 1.0|$ and the fraction of tokens exceeding `clip_eps = 0.2` immediately before `optimizer.step()`. Both equal exact `0.0` on Steps 0 and 1 of Gate 4.
- **Raw model log-probabilities vs. sampling distribution:** Ratios and parity metrics use raw model log-probabilities, before temperature scaling and top-p filtering. They measure numerical alignment of the model scores used by the GRPO objective rather than equality with the transformed stochastic sampling distribution.

### B. DeepSeek-V4.1-Flash Gate 3 (`B = 4`, `max_new_tokens = 16`) Summary

<div class="xarch-table-wrap">
<table class="xarch-table">
<thead>
  <tr>
    <th class="nowrap">Step</th>
    <th class="num">Responses</th>
    <th class="num">Tokens</th>
    <th class="nowrap">Active Weights Fingerprint (before → after)</th>
    <th class="num">Logprob Mismatches</th>
    <th class="num">Grad Norm</th>
    <th class="num">LoRA B L2</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="nowrap">Step 0</td>
    <td class="num">4 (2 × 2)</td>
    <td class="num">64</td>
    <td class="nowrap"><code>943da167… → 44e70638…</code></td>
    <td class="num"><strong>0</strong></td>
    <td class="num">0.122042</td>
    <td class="num">0.056212</td>
  </tr>
  <tr>
    <td class="nowrap">Step 1</td>
    <td class="num">4 (2 × 2)</td>
    <td class="num">64</td>
    <td class="nowrap"><code>44e70638… → e2ef2e15…</code></td>
    <td class="num"><strong>0</strong></td>
    <td class="num">0.081187</td>
    <td class="num">0.087927</td>
  </tr>
</tbody>
</table>
</div>

### C. Engine Integration Notes (`vLLM` and `vLLM-Ascend`)

Four practical integration details surfaced while running `DeepSeek-V4.1-Flash-1017` inside `vLLM` (H20-3e rollout) and the co-located `vLLM-Ascend` weight host + PyTorch NPU trainer on Ascend 950DT:

1. **Pinning `ModelRegistry` on Ascend:** `vllm_ascend` invokes a lazy `register_model()` during engine initialization that overwrites `ModelRegistry.models["DeepseekV41ForCausalLM"]`. Wrapping `ModelRegistry.register_model` kept `XArchDeepseekV41ForCausalLM` registered.
2. **V1 vs. V2 Logprob Hooks:** In our Ascend 950DT configuration (`VLLM_USE_V2_MODEL_RUNNER=1`), `prompt_logprobs` is computed in `vllm_ascend.worker.v2.sample.logprob.compute_token_logprobs` rather than V1's `Sampler.compute_logprobs`. Patching both paths ensured canonical `log_softmax_xarch` ran consistently in the auxiliary engine check.
3. **Single-NPU LoRA Backward with Frozen Packed Weights:** Keeping all 5 trainable layers (`35..39`), final RMSNorm, and `lm_head` on a single NPU (`npu:7`), using custom `_FrozenFP4Linear`/`_FrozenFP8Linear` autograd functions (storing compact packed `uint8` weights rather than BF16 copies for backward), cloning cached `inference_mode` Layer-34 activations before recomputation, and explicitly resetting `torch.npu.set_device` avoided cross-NPU autograd deadlocks and OOMs during backward passes.
4. **Contiguous Cross-NPU Transfers:** Enforcing `.contiguous()` on sliced boolean tensors (such as Layer-20 sparse-indexer `candidates`) prior to cross-NPU `.to(device)` transfers avoided a transfer failure observed in our Ascend 950DT software stack.

---

### References

- [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1 (vLLM Blog, Nov 2026)](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)
- [vllm-project/zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl)
- [vllm-project/vllm](https://github.com/vllm-project/vllm) & [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)
