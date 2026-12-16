---
layout: post
title: "Zero Mismatch Across NVIDIA H20 and Huawei Ascend 950DT on DeepSeek-V4.1-Flash"
author: "Rong Liu (Huawei Ascend), XiaoXin Wang (Huawei Ascend), YongQiang Ma (Huawei Ascend), and Ao Shen (Inferact)"
date: 2026-12-15 09:00:00 +0000
summary: "Bitwise-identical FP32 log-probabilities (logp diff = 0, ratio = 1.0) between NVIDIA H20-3e vLLM rollout and standalone pure-PyTorch Ascend 950DT 40-layer GRPO LoRA training on DeepSeek-V4.1-Flash-1017."
image: /assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/hero.png
social_image: /assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/hero.png
math: true
tags:
  - reinforcement-learning
  - deepseek
  - hardware
  - ascend
---

<p align="center">
<img src="/assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/hero.png" alt="Zero Mismatch RL on DeepSeek-V4.1-Flash across NVIDIA H20-3e and Huawei Ascend 950DT" width="100%">
</p>

In [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl), the REINFORCE Zero authors showed that the rollout-to-learner gap in reinforcement learning (RL) splits into two distinct phenomena: **weight lag** (smooth and well-behaved under plain importance sampling) and **kernel mismatch** (spiky numerical drift even at identical weights). Eliminating kernel mismatch—reaching exact bitwise identity between rollout and the learner's training forward—unlocked simple, stable RL on single-vendor NVIDIA GPU and AMD MI355X stacks.

What happens when RL rollout and RL training run on **different silicon vendors inside the same RL loop**?

In this post, we extend bitwise-identical train-inference alignment across hardware vendors on **`DeepSeek-V4.1-Flash-1017`**, running autoregressive rollout in **`vLLM 0.31.0` on `4× NVIDIA H20-3e` GPUs** and full-40-layer GRPO LoRA training in a **standalone pure PyTorch (`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`) trainer on `8× Huawei Ascend 950DT` NPUs**—with **zero `vLLM` or `vLLM-Ascend` runtime on the training cluster**.

> [!IMPORTANT]
> **What we measure (scope of the zero-mismatch guarantee).**
> We establish **strict bitwise FP32 identity** of sampled-token raw model log-probabilities directly between the **NVIDIA H20-3e `vLLM 0.31.0` rollout engine** and the **Huawei Ascend 950DT standalone pure-PyTorch GRPO trainer's 40-layer forward pass**. The training cluster executes no inference server (`vllm_used = False`, `vllm_ascend_used = False`). On every RL step before `optimizer.step()`, every sampled token satisfies `train_new_lp == rollout_lp` in exact IEEE-754 FP32 bits (`train_vs_rollout_bit_diffs = 0`, exact pre-update raw-policy ratio `ratio == 1.0`, `clip_frac = 0.0`). Backward gradients are computed across **all 40 transformer layers (`layers 0..39`, 160 LoRA pairs)** via explicit single-NPU sequential reverse-order recomputation of the native-BF16 Jacobian (`head → Layer 39 → … → Layer 0`).

**TL;DR**

- **Packed Scheme-1 canonical operators across NVIDIA and Ascend.** Keeping `DeepSeek-V4.1-Flash-1017`'s FP4-E2M1 routed experts, FP8-E4M3FN dense weights, `UE8M0` scales, and POSIX `mmap` Engram tables packed, all **20 / 20** canonical operator SHA-256 digests (Gate 1), all **40 / 40** layer hidden-state 16-hex-character SHA-256 prefixes, and full-vocabulary FP32 logits and log-probabilities by full SHA-256 digest (Gate 2) matched across `4× H20-3e` and `8× Ascend 950DT`, with **0** prefill-vs-decode mismatches on both clusters.
- **Standalone pure-PyTorch 40-layer GRPO alignment across live weight updates (Gate 3, `B = 16`, `max_new_tokens = 2,048`).** Across two synchronous GSM8K GRPO steps (**3,466 verified response tokens**, observed lengths 44–166 tokens), the standalone Ascend 950DT pure-PyTorch trainer's 40-layer forward matched H20-3e `vLLM` rollout on **3,466 / 3,466 tokens with 0 mismatched FP32 log-probabilities** (`logp_max_abs_diff = 0.0`, `rollout_probs_diff_max = 0.0`, `train_pre_update_ratio_max_abs_err = 0.0`, Schulman `ppo_kl = 0.0`), including **1,926 tokens** in Step 1 after synchronizing updated all-40-layer LoRA weights (`160` pairs, `9.90 MB`, `943da167… → 694b2b3d… → f0dea2df…`) with **40 / 40** layers receiving non-zero gradients in both steps.
- **Single-pass forward & explicit single-NPU reverse backward.** Removing `vLLM-Ascend` from training eliminated duplicate forward passes, and explicit single-NPU sequential backward (`torch.npu.set_device(layer.device)`) with host-CPU activation checkpointing avoided cross-NPU autograd deadlocks in our 8× Ascend 950DT run. Measured per-step compute totaled `31.65 min` (Step 0, 1,540 tokens) and `38.32 min` (Step 1, 1,926 tokens).

---

## 1. Why Heterogeneous Silicon Breaks Zero-Mismatch RL

Heterogeneous post-training deployments—pairing high-HBM NVIDIA H20-3e GPUs for autoregressive rollout with Huawei Ascend 950DT NPUs for RL training—introduce cross-ISA numerical drift even in synchronous RL with zero weight lag.

Within one vendor, achieving `logp diff = 0` already requires eliminating batch-size variance, prefill-vs-decode kernel splits, and non-deterministic parallel reductions. Crossing between CUDA / PTX / Hopper Tensor Cores (BF16/FP8/INT8) and CANN / BiSheng / Da Vinci Cube & Vector Cores introduces five additional divergence mechanisms:

1. **Matrix-multiply accumulation order and internal rounding.** Hopper Tensor Cores and Da Vinci Cube units tile `K`-reductions differently and do not share intermediate floating-point accumulator order.
2. **Vendor transcendental and reciprocal implementations.** Hardware or library implementations of `exp`, `log`, `rsqrt`, `sqrt`, `div`, and `sigmoid` are not bit-identical across CUDA and CANN; small per-layer differences can amplify across deep quantized MoE and 20-step Sinkhorn stacks.
3. **Implicit FMA contraction.** Compiler-emitted fused multiply-add versus separate rounded multiply-then-add can diverge bit-for-bit across toolchains.
4. **Prefill/decode and ragged-batching splits.** Attention, sparse indexing, and MoE dispatch kernels typically alter reduction order as sequence length or batch size changes.
5. **Hardware-specific quantized weight repacking.** Serving stacks repack FP8 and FP4 weights into vendor-specific layouts and apply backend-dependent online activation quantization.

`DeepSeek-V4.1-Flash-1017` exercises all five simultaneously across heterogeneous layer types: 40 backbone layers (`hidden_size = 5,120`), 384 FP4-E2M1 routed experts per layer (`top-6`, `sqrtsoftplus` gating, `swiglu_limit = 10.0`), FP8-E4M3FN dense attention and shared experts with `UE8M0` scales, Hyper-Connections (`hc_mult = 4`, 20 Sinkhorn iterations), three KV-compression regimes (`compress_ratio = 0` window-only on Layers 0–1, `compress_ratio = 2` on Layers 2–19, and `compress_ratio = 1` on Layers 20–39), two-level sparse attention indexing (`index_topk = 512`, `candidate_source_layer_id = 20`, eight `index_source_layer_ids`), and off-HBM Engram N-gram embedding tables at Layers 1 and 14.

---

## 2. Shared Numerical Contract and Heterogeneous RL Loop

To eliminate cross-vendor mismatch between H20-3e rollout (`vLLM 0.31.0`) and the Ascend 950DT **standalone pure-PyTorch 40-layer GRPO training forward pass**, both sides execute the exact same canonical operator contract while keeping full-40-layer backward propagation deadlock-free and bounded in HBM on 8× Ascend 950DT.

![Cross-vendor DeepSeek-V4.1-Flash RL loop](/assets/figures/2026-12-15-zero-mismatch-h20-ascend950-deepseek-v41/architecture.svg)

*Figure 1: Heterogeneous DeepSeek-V4.1-Flash RL loop. NVIDIA H20-3e runs `vLLM 0.31.0` rollout (`rollout_lp`), while Huawei Ascend 950DT runs a standalone pure-PyTorch (`torch` + `torch_npu`, zero `vLLM-Ascend`) 40-layer GRPO LoRA trainer (`train_new_lp`). Bitwise FP32 identity (`0 / 3,466` mismatches) is asserted directly between `train_new_lp` and `rollout_lp` before every `optimizer.step()`, guaranteeing exact pre-update raw-policy ratio `ratio == 1.0`, followed by explicit single-NPU reverse-order backward across all 40 layers (`L39 → L0`).*

Four building blocks define this contract:

1. **Three-Slice Ozaki-I GEMM via Exact INT8 × INT8 → INT32.** Floating-point matrix engines disagree across vendors, whereas exact integer matrix multiplication (`INT8 × INT8 → INT32`, within INT32 accumulator bounds) is associative and bit-identical between NVIDIA `torch._int_mm` and Huawei Ascend `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)`. Each operand is aligned to a row- or column-specific maximum exponent and split into three signed 7-bit magnitude slices (`[-127, 127]`, representing 21 aligned magnitude bits). Selected triangular INT8 partial products accumulate in INT32 and are reconstructed in a fixed FP32 addition order on both devices.
   - *Numerical caveat:* This provides a reproducible cross-architecture contract, not an exact reproduction of an ideal FP32 dot product. The three-slice representation has finite dynamic range—large within-row exponent spreads can truncate low-order bits—and fixed-order FP32 reconstruction still introduces rounding. Per-row scaling removes one major source of batch dependence, and we verify batch invariance separately on the target operators and end-to-end execution paths.
2. **Explicitly Ordered Nonlinear Primitives and Fixed Reduction Trees.** Nonlinear primitives (`rcp`, `rsqrt`, `sqrt`, `exp2`, `exp`, `log`, `sigmoid`, `silu`, `softplus`, `rmsnorm_xarch`, `log_softmax_xarch`, and 20-step Hyper-Connections Sinkhorn) are implemented with explicitly ordered IEEE-754 arithmetic and bit operations, avoiding reliance on vendor-specific transcendental libraries. Fixed pairwise reduction trees (`tree_sum`, `tree_max`) and `+0.0` zero canonicalization eliminate reduction-order variance across architectures and batch shapes.
3. **Single-Pass Canonical 40-Layer Forward + Explicit Single-NPU Reverse-Order Backward.** On Ascend 950DT, `DSV41Full40LayerGRPOTrainer` runs directly on PyTorch + `torch_npu` with zero `vLLM` / `vLLM-Ascend` dependency:
   - *Canonical 40-layer forward (`torch.no_grad()`, `micro_batch = 8`):* Syncs live FP32 LoRA parameters for all 40 layers (`layers 0..39`, 160 pairs) into each `XArchLayer` via CPU BF16 casting (matching the exported safetensors bit-for-bit) and runs the exact ragged-batched Scheme-1 canonical forward from embeddings through Layer 0 → Layer 39 → final RMSNorm → pre-packed Ozaki-I `lm_head` → `log_softmax_xarch`. Per-layer input activations `(h_in, pre_mix_in)` and deduplicated source-layer sparse context `(compress_kv, topk_idxs_raw)` are offloaded to host CPU RAM (~2 GB/micro-batch, with no persistent NPU HBM allocation for saved activations).
   - *Explicit reverse-order single-NPU backward (`head → Layer 39 → … → Layer 0`):* After computing the GRPO clipped surrogate gradient `dLoss/d(train_new_lp)` and running chunked (`128`-token) analytical softmax + `lm_head` backward on `npu:7`, the trainer walks layers `39` down to `0` sequentially. Before each layer, it sets `torch.npu.set_device(layer.device)` and recomputes that single layer's differentiable native-BF16 Jacobian one trajectory at a time—handling window-only attention (`compress_ratio = 0`), compressed sparse attention (`compress_ratio = 2` and `1`), differentiable Engram gating (`Layers 1` and `14`), and compact `_FrozenFP4Linear` / `_FrozenFP8Linear` weight references. Every `torch.autograd.grad` call executes strictly within one NPU, which avoided the multi-NPU autograd deadlocks we observed under cross-device checkpointing on our 8× Ascend 950DT setup.
   - *Per-device FP32 `AdamW`:* After computing global gradient norms across all 40 layers and clipping at `0.5`, each NPU runs its own `torch.optim.AdamW(..., foreach=False)` over the 5 layers it owns (mathematically identical to global AdamW with zero cross-NPU optimizer ops), then exports all 160 LoRA pairs (`9.90 MB` BF16 safetensors) for hot-reload on H20-3e.
4. **Unified Parity Metrics.** We compare raw model log-probabilities (under stochastic sampling `temperature = 0.7`, `top_p = 0.95`) and report the exact count of unequal FP32 bit patterns (`bit_diffs`), `logp_max_abs_diff`, `rollout_probs_diff_max`, nonnegative Schulman `ppo_kl` (`mean(exp(Δ) - Δ - 1)`), pre-update ratio max error (`max |exp(train_new_lp - rollout_lp) - 1.0|`), pre-update clip fraction, and per-layer gradient coverage across all 40 layers.

---

## 3. Scheme-1 Native Quantized Execution and Integration

### Experimental Setup

| Component | Configuration |
|---|---|
| **Model & checkpoint** | `DeepSeek-V4.1-Flash-1017`, Scheme-1 native quantized format (FP4 routed experts + FP8 dense + `UE8M0` scales + `mmap` Engram); both clusters matched sampled base-weight fingerprint `8a5fbdd58c580455…` |
| **Rollout cluster** | `4× NVIDIA H20-3e` (`141 GB HBM3e/GPU`), `vLLM 0.31.0`, load time `77.50 s`, `keep_raw_for_training=False` |
| **Training cluster** | `8× Huawei Ascend 950DT` (`950DT_9582`, `96 GB HBM/NPU`), **Standalone Pure PyTorch** (`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`, **`vllm_used = False`**, **`vllm_ascend_used = False`**), load time `333.96 s`, `keep_raw_for_training=True` |
| **LoRA configuration** | **All 40 transformer layers (`layers 0..39`)**, 4 targets/layer (`wq_a`, `wkv`, `wo_b`, `gate`), `rank = 4`, `alpha = 16`, `scale = 4.0`, **`160` LoRA pairs = `4,935,680` FP32 params**, `train_micro_batch = 8`, per-device FP32 AdamW, exported adapter `9,900,176 bytes` (`9.90 MB`) |
| **Dataset & sampling** | GSM8K `train.jsonl`, `B = 16` (`4 prompts × 4 completions`), `max_new_tokens = 2,048` ceiling, stochastic sampling (`temperature = 0.7`, `top_p = 0.95`), raw model log-probabilities compared |
| **Transport** | Atomic file-based SHA-256 relay across separate cluster networks (no reverse SSH tunnels) |

### 3.1 Keeping FP4 and FP8 Weights Packed

Decompressing all 384 FP4 routed experts per layer across 40 layers into BF16 would inflate memory far beyond a single 4-GPU H20 node. Instead, both rollout and training forward run **Scheme 1 (Native Quantized Path)** directly on packed `uint8` FP4/FP8 weights and `uint8` `UE8M0` scales:

- **Significand-preserving decoding.** For finite FP4-E2M1 (1 mantissa bit) and FP8-E4M3FN (3 mantissa bits) values, multiplying by a power-of-two `UE8M0` scale (`2^(e - 127)`) shifts only the exponent and preserves the significand. Whenever the scaled value lies within the exactly representable BF16 range (excluding overflow, underflow, or exceptional encodings), dequantization introduces no additional rounding. This property applies strictly to decoding the stored quantized weights; it does not remove model quantization error or subsequent Ozaki-I GEMM approximation error.
- **Off-HBM `mmap` Engram tables.** The FP8+UE8M0 Engram tables at Layers 1 and 14 are mapped via POSIX `mmap` directly from the checkpoint shards rather than loaded into device HBM. Deterministic CPU `int64` N-gram hashing (`NgramHashState`) gathers only the active token rows per batch bit-identically on x86_64 and aarch64 before transferring them to the accelerator. During backward at Layers 1 and 14, the token-only `engram.wkv` projection runs under `torch.no_grad()` while the signed-square-root gating residual differentiates cleanly w.r.t. the hidden state `h`.
- **Training-only compact raw FP8 retention.** On H20-3e rollout (`keep_raw_for_training=False`), only pre-packed Ozaki-I `int8` slices are kept for dense FP8 weights. On Ascend 950DT training (`keep_raw_for_training=True`), the trainer additionally retains the compact `uint8` FP8 weights and `UE8M0` scales (~2.0 GiB/NPU across 5 layers/NPU) plus `ffn.gate.weight` so `_FrozenFP8Linear` can recompute BF16 backward matmuls on demand without materializing full BF16 model copies.

### 3.2 Non-Invasive Rollout Plugin and Parity-Preserving Optimizations

On H20-3e, `vLLM 0.31.0` loads `XArchDeepseekV41ForCausalLM` non-invasively through `ModelRegistry.register_model("DeepseekV41ForCausalLM", ...)` and routes log-probability computation through canonical `log_softmax_xarch` (patching `Sampler.compute_logprobs`), with zero modifications to core `vllm/` source files. On Ascend 950DT, `dsv41_950_pytorch_trainer_daemon.py` imports only `torch`, `torch_npu`, `transformers.AutoTokenizer`, and `safetensors` (verified by an AST import guard in unit tests).

Four optimizations preserved `0` cross-vendor mismatches across our parity gates while making batched rollouts and full-40-layer canonical-forward training tractable:

1. **Pre-packed dense and `lm_head` Ozaki-I weights.** Dense projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, shared experts, gate, compressor, indexer, `engram.wkv`) and the `129,280 × 5,120` `lm_head` are Ozaki-packed into `int8` slices once at model load time.
2. **Zero-FMA CUDA Triton Ozaki-I and fused `FP4-to-Ozaki` kernels on H20-3e.** Inline PTX `add.rn.f32` / `mul.rn.f32` disables FMA contraction so Triton matches PyTorch/Ascend rounding bit-for-bit, while `_fp4_to_ozaki3_bcat_t_kernel` fuses packed FP4+UE8M0 decoding directly into contiguous Ozaki-I slices without materializing intermediate BF16 weight matrices.
3. **Ragged batching across rollout and training forward.** Active requests in a scheduler step (`B = 16` decode on H20-3e; `micro_batch = 8` prefill in Ascend 950DT pure-PyTorch training) are packed into a single `[1, T, ...]` token stream for dense, Hyper-Connections, Engram, MoE, and `lm_head` passes, while isolating per-request KV, compressor, indexer, and Engram hash state.
4. **Vectorized sparse attention (`sparse_attn_xarch`).** Replaces per-token Python loops with batched Ozaki-I `Q @ K^T` GEMMs over chunks of four query positions (`chunk_t = 4`), reusing pre-packed KV weights across chunks, plus deterministic tie-free left-packing of valid window and compressed indices. Because pairwise `tree_sum` over `+0.0`-canonicalized values is invariant to trailing `+0.0` padding under our fixed tree layout, chunked vectorized `tree_sum(probs * V)` preserved prefill-versus-decode parity in our tested configurations.

---

## 4. Progressive Verification Gates and 40-Layer Pure-PyTorch GRPO Results

We validated cross-vendor bitwise identity progressively across three gates (all 12 local run artifacts SHA-256 audited in `manifest.json`):

- **Gate 1 (20 / 20 Scheme-1 Operators):** All 20 canonical operator SHA-256 digests (`dequant_fp8`, `act_quant_fp8`, `linear_fp8`, `dequant_fp4`, `linear_fp4`, `fp4_act_e8m0`, `fp4_act_e4m3`, `rmsnorm_1e20`, `softplus`, `sqrtsoftplus`, `silu`, `sigmoid`, `log_softmax`, `hc_mixes`, `hc_pre`, `hc_post`, `hc_comb`, `rope_fwd`, `rope_inv`, `sparse_attn`) matched across H20-3e and Ascend 950DT, with `0` sparse-attention prefill-vs-decode diff at the final tested position.
- **Gate 2 (Full 40-Layer Parity):** All 40 layer hidden-state 16-hex-character SHA-256 prefixes matched across `4× H20-3e` and `8× Ascend 950DT`; full-vocabulary FP32 logits (`91e657d1…`) and log-probabilities (`08465fa2…`) matched by full SHA-256 digest, with `0` prefill-vs-decode mismatches on both clusters.
  - *Native-fidelity caveat:* On an 8-token greedy GSM8K smoke test (`' Natalia sold 48/2 ='`), the canonical forward reproduced all `8 / 8` native H20 `vLLM` token IDs, while the underlying log-probabilities differed (for example, on token 6: `−0.380581` canonical vs. `−0.081684` native `vLLM`, `|Δ| = 0.298897`). This smoke test establishes greedy-token agreement only, not native log-probability fidelity.
- **Gate 3 (End-to-End 2-Step Pure-PyTorch 40-Layer GRPO, `B = 16`, `max_new_tokens = 2,048`, `max_model_len = 4,096`):** Exercised two full synchronous GRPO steps on GSM8K (`4 prompts × 4 completions = 16` stochastic trajectories per step) between `4× H20-3e` (`vLLM 0.31.0`, `B = 16` ragged decode) and `8× Ascend 950DT` (standalone pure PyTorch `torch 2.10.0+cpu + torch_npu 2.10.0.post7`, `micro_batch = 8` prefill, all 40 layers LoRA). All 32 completions terminated naturally with finish reason `stop` below the 2,048-token ceiling (44–166 response tokens; aggregate mean ~108.3 response tokens).

### Table 1: Gate 3 Train-Inference Bitwise Parity (`Ascend 950DT Pure-PyTorch Trainer Fwd == H20-3e vLLM Rollout`)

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
    <td class="num">1,540</td>
    <td class="num">44 / 96.2 / 166</td>
    <td class="num"><strong>0</strong></td>
    <td class="num"><strong>0.0</strong></td>
  </tr>
  <tr>
    <td class="nowrap"><strong>Step 1</strong> (post 40L LoRA sync)</td>
    <td class="num">1,926</td>
    <td class="num">60 / 120.4 / 166</td>
    <td class="num"><strong>0</strong></td>
    <td class="num"><strong>0.0</strong></td>
  </tr>
  <tr>
    <td class="nowrap"><strong>Total</strong> (32 responses)</td>
    <td class="num"><strong>3,466</strong></td>
    <td class="num">44 – 166</td>
    <td class="num"><strong>0 / 3,466</strong></td>
    <td class="num"><strong>0.0</strong></td>
  </tr>
</tbody>
</table>
</div>

*Batch configuration: `B = 16` (`4 prompts × 4 completions`) per step, configured `max_new_tokens = 2,048` ceiling. On both steps, `logp_max_abs_diff = 0.0`, `rollout_probs_diff_max = 0.0`, Schulman `ppo_kl = 0.0`, `train_pre_update_clip_frac = 0.0`, and the training daemon ran pure PyTorch (`vllm_used = False`, `vllm_ascend_used = False`).*

### Table 2: Gate 3 Live All-40-Layer LoRA Updates and Weight Synchronization

<div class="xarch-table-wrap">
<table class="xarch-table">
<thead>
  <tr>
    <th class="nowrap">RL Step</th>
    <th class="nowrap">Active Weights Fingerprint (before → after)</th>
    <th class="num">Active LoRA Layers</th>
    <th class="num">Ascend Grad Norm</th>
    <th class="num">Ascend LoRA B L2</th>
    <th class="num">Train-Batch Acc / Reward*</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="nowrap"><strong>Step 0</strong></td>
    <td class="nowrap"><code>943da167… → 694b2b3d…</code></td>
    <td class="num"><strong>40 / 40</strong></td>
    <td class="num">0.032057</td>
    <td class="num">0.159532</td>
    <td class="num">75.00% / 0.8125</td>
  </tr>
  <tr>
    <td class="nowrap"><strong>Step 1</strong></td>
    <td class="nowrap"><code>694b2b3d… → f0dea2df…</code>†</td>
    <td class="num"><strong>40 / 40</strong></td>
    <td class="num">0.038114</td>
    <td class="num">0.246715</td>
    <td class="num">100.00% / 1.1000</td>
  </tr>
</tbody>
</table>
</div>

*\*Steps 0 and 1 sample different GSM8K training prompts; these training-batch accuracies confirm valid trajectories rather than a statistically significant learning gain. †Step 1 rolls out and trains on the updated 40-layer policy `694b2b3d…` produced by Step 0 after relaying the `9.90 MB` (`160`-pair) LoRA adapter back to H20-3e `vLLM`; the post-Step-1 state `f0dea2df…` has no subsequent rollout in this two-step run. All 40 layers (including window-only `layer_00`, Engram `layer_01` and `layer_14`, candidate-source `layer_20`, and `layer_39`) recorded non-zero gradient norms and updated `lora_B` weights in both steps (detailed in Appendix B).*

---

## 5. Measured Runtime Cost and Open Limitations

### Where Step Time Goes on Gate 3 (`B = 16`, All 40 Layers LoRA)

Summed across the measured compute phases, Step 0 took **`31.65 min`** (1,540 tokens) and Step 1 took **`38.32 min`** (1,926 tokens):

- **Ascend 950DT pure-PyTorch 40-layer canonical forward** (`12.00 min` / `15.72 min`; `720.14 s` / `943.14 s`, `~38–41%` of step time) computes `train_new_lp` directly in one pass without running a separate `vLLM-Ascend` server.
- **H20-3e `vLLM 0.31.0` canonical rollout** (`11.66 min` / `13.73 min`; `699.38 s` / `823.94 s`, `~36–37%` of step time) runs zero-FMA CUDA Triton Ozaki-I and fused `FP4-to-Ozaki` kernels with all 40 layers of active LoRA adapters on Step 1.
- **Ascend 950DT explicit single-NPU 40-layer reverse backward + per-device FP32 AdamW + export** (`7.99 min` / `8.87 min`; backward `478.53 s` / `531.51 s`, `~23–25%` of step time) updates all `4,935,680` LoRA parameters across all 40 layers without hitting cross-NPU autograd deadlocks in our tested 8-NPU run.

### Current Limitations and Next Steps

1. **Straight-through native-BF16 backward Jacobian.** Our trainer achieves exact `0`-mismatch canonical forward values (`train_new_lp == rollout_lp`, `ratio == 1.0`), while the backward pass recomputes a native-BF16 Jacobian rather than differentiating through Ozaki-I integer slicing. Evaluating long-horizon RL gradient fidelity against fully differentiable canonical backward ops remains open work.
2. **Ascend kernel fusion for Ozaki-I and FP4 dequantization.** While H20-3e executes zero-FMA CUDA Triton kernels for Ozaki-I reconstruction and fused `FP4-to-Ozaki` weight slicing, Ascend 950DT currently executes FP4 dequantization and Ozaki slicing in eager PyTorch. Porting these kernels to Ascend Triton or AscendC is the primary latency optimization target.
3. **Standalone pure-PyTorch LoRA trainer vs. full-parameter distributed RL frameworks (`verl` + `MindSpeed` / `Megatron-LM`).** This experiment trains rank-4 LoRA adapters across all 40 layers (`4,935,680` trainable params) while keeping the Scheme-1 FP4/FP8 base weights immutable. Integrating the same canonical operator library into full-parameter distributed trainers (`MindSpeed` / `Megatron-LM` orchestrated by `verl`) with per-step quantized weight export remains open work.
4. **Synchronous 2-step horizon and cross-cluster relay.** Because our H20-3e and Ascend 950DT clusters sit on separate networks, trajectories and `9.90 MB` 40-layer LoRA checkpoints traversed an atomic file-based SHA-256 relay without reverse SSH tunnels; colocated heterogeneous clusters could evaluate direct RDMA or collective bridges. Longer multi-step runs and asynchronous lag-`N` RL pipelines (as in REINFORCE Zero) remain to be evaluated.

---

## 6. Open Source, Personal-Fork Pull Requests, and Reproduction

All canonical operator libraries, non-invasive `vLLM` rollout plugin, standalone pure-PyTorch Ascend 950DT 40-layer GRPO LoRA trainer, CPU unit tests, and audited manifests for `DeepSeek-V4.1-Flash-1017` are published on **personal-fork pull requests** for review prior to any upstream submission:

| Repository | Personal-Fork PR (Pinned Head Commit) | Contents |
|---|---|---|
| **zero-mismatch-rl** | [Ronald1995/zero-mismatch-rl#1](https://github.com/Ronald1995/zero-mismatch-rl/pull/1) (`fc4f9674`) | DeepSeek-V4.1-Flash case study (`cases/deepseek-v4.1-flash-xarch-h20-ascend950/`), audited `manifest.json`, standalone pure-PyTorch 40-layer trainer, and `B = 16` H20-3e ↔ Ascend 950DT orchestrator (`xarch/deepseek_v41/`) |
| **vllm-ascend** | [Ronald1995/vllm-ascend#9](https://github.com/Ronald1995/vllm-ascend/pull/9) (`4a25f66f`) | Ascend 950DT Scheme-1 canonical ops, standalone pure-PyTorch 40-layer GRPO trainer & daemon (`examples/xarch_zero_mismatch/`), and 8 CPU unit tests (`tests/ut/ops/test_xarch_dsv41_ops.py`) |
| **vllm** | [Ronald1995/vllm#24](https://github.com/Ronald1995/vllm/pull/24) (`6464d7ec`) | Out-of-tree `vLLM` rollout plugin (`examples/offline_inference/xarch_zero_mismatch/`), 40-layer canonical LoRA hot-reload, zero-FMA CUDA Triton Ozaki-I & fused `FP4-to-Ozaki` kernels, and H20-3e rollout daemon |

### Quick Verification Commands

1. **CPU operator & pure-PyTorch trainer contract tests (in `Ronald1995/vllm-ascend#9`, commit `4a25f66f`; no GPU/NPU required):**
   ```bash
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_xarch_dsv41_ops.py
   # Reported result in PR #9: 8 passed, 4 warnings in 3.31s
   ```
   Verifies 0-SFU primitives, pre-packed Ozaki-I batch invariance (`B = 6` vs. `B = 1`), fused FP4 gate+up parity, vectorized `sparse_attn_xarch` prefill == decode parity, `_CanonicalHeadLogprobAutograd` exact bitwise forward & `cos_sim > 0.999` backward gradients, differentiable Engram forward/backward parity, a 2-step multi-layer (`compress_ratio = 0 / 2 / 1` + Engram) pure-PyTorch trainer test asserting `0` bit diffs and all-layer non-zero gradients, and an AST check confirming zero `vllm` / `vllm_ascend` imports in `dsv41_950_pytorch_trainer_daemon.py`.
2. **Locally audited artifact manifest (recorded in `Ronald1995/zero-mismatch-rl#1`, commit `fc4f9674`):**
   - `cases/deepseek-v4.1-flash-xarch-h20-ascend950/manifest.json`: all `12 / 12` recorded result and checkpoint artifact SHA-256 digests were verified against the local run outputs (including Gate 1, Gate 2, and the Gate 3 `3,466`-token pure-PyTorch 40-layer run).
   - *Reproducibility note:* PR #1 commits the manifest, case write-up, and core operator/orchestrator code; the raw binary/JSON rollout outputs and cluster-specific checkpoint paths remain local and must be supplied or configured to re-run end-to-end hardware verification or offline digest re-hashing from a fresh checkout.
3. **Cross-architecture operator & end-to-end scripts (in `Ronald1995/zero-mismatch-rl#1`, commit `fc4f9674`):**
   - Operator parity & `S = 700` sparse-attention check (checks prefill-vs-decode at positions `0`, `50`, and `699`, and runs 32 sequential single-token decode calls):
     ```bash
     python xarch/deepseek_v41/test_fast_ops_2k.py --backend <cuda|npu> --out <output.json>
     ```
   - End-to-end 2-step DeepSeek-V4.1-Flash GRPO (`B = 16`, `max_new_tokens = 2,048`, all 40 layers LoRA):
     Run `xarch/deepseek_v41/orchestrate_dsv41_2steps_b16_40l.py` across a `4× H20-3e` (`vLLM 0.31.0`) rollout node and an `8× Ascend 950DT` (standalone pure PyTorch + `torch_npu`) training node. Before running, place DeepSeek-V4.1's reference `engram.py` at `xarch/deepseek_v41/ref_inference/engram.py` (providing `EngramLayout` and `NgramHashState`) and update the local `BASE` directory and cluster-specific path constants (`H20_CODE`, `H20_WORK`, `H20_CKPT`, `H20_GSM8K`, `N950_CODE`, `N950_WORK`, `N950_CKPT`) for your environment.

---

## Appendix

### A. Metric Definitions

- **`bit_diffs` (Mismatched FP32 Log-Probabilities):** Count of sampled-token raw model log-probability values whose IEEE-754 `uint32` bit patterns differ between the Ascend 950DT pure-PyTorch trainer's forward pass and H20-3e `vLLM` rollout (not a count of individual differing bits).
- **`ppo_kl`:** Computed with the nonnegative Schulman-style estimator $\operatorname{mean}(\exp(\Delta) - \Delta - 1)$ for $\Delta = \log p_{\text{train}} - \log p_{\text{rollout}}$.
- **`train_pre_update_ratio_max_abs_err` and `train_pre_update_clip_frac`:** Maximum over all sampled tokens of $|\exp(\log p_{\text{train}} - \log p_{\text{rollout}}) - 1.0|$ and the fraction of tokens exceeding `clip_eps = 0.2` immediately before `optimizer.step()`. Both equal exact `0.0` on Steps 0 and 1.
- **Raw model log-probabilities vs. sampling distribution:** Ratios and parity metrics use raw model log-probabilities, before temperature scaling and top-p filtering. They measure numerical alignment of the model scores used by the GRPO objective rather than equality with the transformed stochastic sampling distribution.

### B. Depth-Wide 40-Layer Gradient Coverage (Gate 3)

Representative per-layer LoRA L2 gradient norms recorded before clipping across every distinct architectural layer type in `DeepSeek-V4.1-Flash-1017` (`40 / 40` layers non-zero in both steps):

<div class="xarch-table-wrap">
<table class="xarch-table">
<thead>
  <tr>
    <th class="nowrap">Layer</th>
    <th class="nowrap">Architectural Role</th>
    <th class="num">Step 0 Grad Norm</th>
    <th class="num">Step 1 Grad Norm</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="nowrap"><code>layer_00</code></td>
    <td class="nowrap">Window-only attention (<code>compress_ratio = 0</code>)</td>
    <td class="num">0.001726</td>
    <td class="num">0.001782</td>
  </tr>
  <tr>
    <td class="nowrap"><code>layer_01</code></td>
    <td class="nowrap">Window-only + Engram N-gram table</td>
    <td class="num">0.002355</td>
    <td class="num">0.002112</td>
  </tr>
  <tr>
    <td class="nowrap"><code>layer_14</code></td>
    <td class="nowrap">2:1 compressed KV + index source + Engram</td>
    <td class="num">0.006749</td>
    <td class="num">0.008987</td>
  </tr>
  <tr>
    <td class="nowrap"><code>layer_20</code></td>
    <td class="nowrap">1:1 compressed KV + candidate-block source</td>
    <td class="num">0.008092</td>
    <td class="num">0.009034</td>
  </tr>
  <tr>
    <td class="nowrap"><code>layer_39</code></td>
    <td class="nowrap">Final transformer block before RMSNorm + head</td>
    <td class="num">0.004920</td>
    <td class="num">0.006043</td>
  </tr>
</tbody>
</table>
</div>

### C. Engineering Notes (H20 `vLLM` Rollout & Pure-PyTorch Ascend 950DT Training)

Four practical engineering details surfaced while aligning `DeepSeek-V4.1-Flash-1017` across `4× H20-3e` (`vLLM 0.31.0`) and `8× Ascend 950DT` (standalone pure PyTorch + `torch_npu`):

1. **Why explicit single-NPU reverse-order backward unlocks all 40 layers on Ascend 950DT:** Standard multi-device PyTorch autograd across an 8-NPU pipeline can trigger cross-device stream deadlocks in `torch_npu`. Running the 40-layer canonical forward under `torch.no_grad()` with host-CPU activation checkpointing, then invoking `torch.npu.set_device(layer.device)` and `torch.autograd.grad` sequentially from Layer 39 down to Layer 0 keeps every autograd graph strictly single-device; in our 8× 96 GB Ascend 950DT configuration, this avoided the cross-NPU deadlocks and completed all 40 layers without OOM.
2. **Per-device `AdamW(foreach=False)` across 8 NPUs:** Grouping the 160 LoRA pairs into one `AdamW(foreach=False)` optimizer per NPU (stepping each under `torch.npu.set_device(dev)`) guarantees zero cross-NPU optimizer operations while remaining mathematically identical to a single global AdamW step after global gradient norm clipping.
3. **Matching sparse-attention masks across `compress_ratio = 0 / 2 / 1` during backward:** During forward, `DSV41Full40LayerGRPOTrainer` snapshots deduplicated `(compress_kv, topk_idxs_raw)` on CPU at KV- and index-source layers. During reverse backward, layers with `compress_ratio == 0` (Layers 0–1) apply sliding-window masks only, while layers with `compress_ratio > 0` (Layers 2–39) reconstruct the exact compressed visibility mask from the snapshotted `topk_idxs_raw` (falling back to `kj < (t + 1) // compress_ratio`).
4. **Contiguous cross-NPU transfers:** Enforcing `.contiguous()` on sliced tensors (such as Layer-20 sparse-indexer `candidates` and cross-device gradient tensors) prior to cross-NPU `.to(device)` transfers avoided a transfer failure observed in our Ascend 950DT software stack.

---

### References

- [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1 (vLLM Blog, Nov 2026)](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)
- [vllm-project/zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl)
- [vllm-project/vllm](https://github.com/vllm-project/vllm) & [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)
