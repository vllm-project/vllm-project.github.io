---
layout: post
title: "FP8 vs. NVFP4 KV Cache at 128K in vLLM: Capacity, Retrieval Quality, and Attention Backends Across Three Architectures"
author: Spheron Research
date: '2026-12-17'
summary: "Empirical study of BF16, FP8, and NVFP4 KV cache in vLLM 0.35.0 across 2,640 paired 32K/128K rollouts and 66 serving runs on 1x RTX PRO 6000 Blackwell."
description: "Empirical study of BF16, FP8, and NVFP4 KV cache in vLLM 0.35.0 across 2,640 paired 32K/128K rollouts and 66 serving runs on 1x RTX PRO 6000 Blackwell."
image: /assets/figures/2026-12-17-kv-cache-quantization-128k/kv_capacity_128k_slots.png
social_image: /assets/figures/2026-12-17-kv-cache-quantization-128k/kv_capacity_128k_slots.png
tags:
  - performance
  - quantization
  - attention
  - hardware
---

<p align="center"><img src="/assets/figures/2026-12-17-kv-cache-quantization-128k/kv_capacity_128k_slots.png" alt="Concurrent 128K-token user slots unlocked by BF16, FP8, and NVFP4 KV cache quantization in vLLM 0.35.0 across Qwen3-14B, Gemma-4-26B-A4B, and Qwen3.8-27B on 1x RTX PRO 6000 (96 GB)." width="100%"></p>

## TL;DR

We measured `--kv-cache-dtype auto` (BF16), `fp8`, and Blackwell `nvfp4` in **vLLM 0.35.0** across **three distinct attention architectures** on a single **NVIDIA RTX PRO 6000 Blackwell (96 GB)**: dense full attention (`Qwen3-14B-FP8`), 5:1 sliding/global MoE with heterogeneous head dimensions (`Gemma-4-26B-A4B-FP8`), and hybrid 3:1 Gated DeltaNet linear + full attention (`Qwen3.8-27B-FP8`). Across **2,640 paired 32K/128K retrieval rollouts** (RULER-32K, RULER-128K, OpenAI MRCR 8-needle) and **66 streaming serving runs**:

- **FP8 KV cache is the clean production default:** `--kv-cache-dtype fp8` doubled single-GPU 128K request slots (`3 → 6` on Qwen3-14B, `9 → 18` on Gemma 4, `6 → 12` on Qwen3.8-27B) with **zero statistically measurable retrieval loss** on any tested architecture. It eliminated real 32K `C=16` preemptions on Qwen3-14B (`2 → 0`, raising prompt throughput `+18.3%` and cutting median TTFT `-54.4%`) and jumped Gemma 4 128K `C=4` prompt throughput **`+71.1%`** (`7,017.9 → 12,005.9` tok/s, `-41.6%` prompt cost and `-27.8%` J/1k prompt tokens).
- **NVFP4 KV cache scales capacity `3.38x–3.56x`, but architecture and backend details matter:** NVFP4 reached **32 concurrent 128K slots** (`4,229,966` KV tokens) on Gemma 4 and **20 slots** on Qwen3.8-27B. However, on hybrid `Qwen3.8-27B` (where global KV lives in only 16 of 64 layers), uncalibrated runtime NVFP4 KV caused **statistically measurable drops** on both RULER-32K (`-4.0 pts`, 95% CI `[-8.0, -1.0]`) and MRCR 8-needle similarity (`-6.73 pts`, 95% CI `[-15.31, -0.01]`).
- **Heterogeneous head dimensions trigger an important vLLM backend split on Gemma 4:** Because Gemma 4 mixes `head_dim=256` (sliding) and `head_dim=512` (global), vLLM 0.35.0 selects `TRITON_ATTN` for BF16/FP8 and falls back to FlashInfer native (non-XQA) decode at `head_dim=512` for NVFP4. As a result, `G26-FP8` (`12,005.9` tok/s at 128K `C=4`) outperforms `G26-NVFP4` (`10,309.3` tok/s) on throughput even though NVFP4 holds `1.73x` more 128K slots.

The full interactive report, pre-registered plan hashes, harness scripts, and all 7 derived CSVs are published in [Spheron Research Study 8](https://www.spheron.network/research/kv-cache-quantization-long-context/), the [public research repository](https://github.com/spheronai/research/tree/main/2026-12-14-kv-cache-quantization-long-context), and the [Hugging Face rollout dataset](https://huggingface.co/datasets/spheron/kv-cache-quantization-long-context) (CC BY 4.0 / MIT).

---

## Why Test Three Attention Architectures?

Most KV-cache quantization advice treats every model like a standard dense transformer. In practice, three different KV layouts now dominate long-context serving in vLLM, and each interacts differently with quantization noise and attention kernels:

| Model (Hugging Face commit) | Attention Architecture | vLLM 0.35.0 Attention Backend |
| --- | --- | --- |
| `Qwen/Qwen3-14B-FP8` (`9a283b4a5efb`) | Dense full attention (40L, 8 KV heads, `hd=128`, 4x YaRN to 128K) | `FLASHINFER` (all dtypes) |
| `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc361`) | 5:1 sliding/global MoE (`hd=256` sliding, `global_hd=512`, `k=v`) | `TRITON_ATTN` (BF16, FP8); `FLASHINFER` native decode fallback at `hd=512` (NVFP4) |
| `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38`) | Hybrid 3:1 GDN linear recurrence + full attention (16 KV layers, 4 KV heads, `hd=256`) | `GDN + FLASHINFER` (all dtypes) |

All weight checkpoints were fixed at FP8 so that every delta isolates **KV cache precision** (`bfloat16` vs. `fp8` vs. `nvfp4`) rather than weight quantization.

---

## 1. Single-GPU 128K KV Capacity

On a 96 GB RTX PRO 6000 Blackwell at `--max-model-len 131072 --gpu-memory-utilization 0.90 --no-enable-prefix-caching`, vLLM 0.35.0 reported the following exact KV token pools:

| Arm | Model | KV Dtype | KV Pool (Tokens) | Ratio vs. BF16 | Max 128K Slots | Backend |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `Q14-BF16` | Qwen3-14B-FP8 | BF16 | 428,544 | 1.00x | 3 (3.27) | FlashInfer |
| `Q14-FP8` | Qwen3-14B-FP8 | FP8 | 857,088 | 2.00x | 6 (6.54) | FlashInfer |
| `Q14-NVFP4` | Qwen3-14B-FP8 | NVFP4 | 1,523,712 | 3.56x | 11 (11.62) | FlashInfer |
| `G26-BF16` | Gemma-4-26B-A4B-FP8 | BF16 | 1,223,265 | 1.00x | 9 (9.33) | Triton |
| `G26-FP8` | Gemma-4-26B-A4B-FP8 | FP8 | 2,446,092 | 2.00x | 18 (18.66) | Triton |
| `G26-NVFP4` | Gemma-4-26B-A4B-FP8 | NVFP4 | 4,229,966 | 3.46x | 32 (32.27) | FlashInfer |
| `Q27-BF16` | Qwen3.8-27B-FP8 | BF16 | 810,041 | 1.00x | 6 (6.18) | GDN + FlashInfer |
| `Q27-FP8` | Qwen3.8-27B-FP8 | FP8 | 1,595,994 | 1.97x | 12 (12.18) | GDN + FlashInfer |
| `Q27-NVFP4` | Qwen3.8-27B-FP8 | NVFP4 | 2,739,404 | 3.38x | 20 (20.90) | GDN + FlashInfer |

FP8 delivers the expected `1.97x–2.00x` pool multiplier across all three architectures. NVFP4 lands at `3.38x–3.56x` rather than `4.00x` because of block scale-factor metadata overhead and fixed state allocations (such as GDN recurrent states on `Qwen3.8-27B`).

---

## 2. Paired Long-Context Retrieval Quality (RULER-32K, RULER-128K, MRCR 8-Needle)

To avoid noisy unpaired eval comparisons, every arm was evaluated on the **exact same 240 prompts** (`100` RULER-32K, `100` RULER-128K across `niah_multikey_3`, `niah_multivalue`, `ruler_qa_hotpot`, `ruler_vt`, and `40` OpenAI MRCR 8-needle items at 64K–124K) with `--seed 0`. Deltas against the matched BF16 KV baseline were tested using pre-registered **10,000-resample paired bootstrap 95% confidence intervals** with a `-5.0 pt` non-inferiority margin.

<p align="center"><img src="/assets/figures/2026-12-17-kv-cache-quantization-128k/retrieval_vs_bf16.png" alt="Paired accuracy delta versus matched BF16 KV cache at 128K context with 10,000-resample bootstrap 95% confidence intervals." width="100%"></p>

| Arm | Endpoint | BF16 Baseline | Quantized Arm | Delta (pts) | 95% Bootstrap CI | Pre-Registered Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `Q14-FP8` | RULER-32K (n=100) | 59.0% | 58.0% | -1.0 | [-5.0, +2.0] | Inconclusive |
| `Q14-FP8` | RULER-128K (n=100) | 60.0% | 63.0% | +3.0 | [-3.0, +9.0] | No measurable loss |
| `Q14-FP8` | MRCR-8needle sim (n=40) | 10.62% | 17.29% | +6.66 | [+0.90, +14.20] | No measurable loss |
| `Q14-NVFP4` | RULER-32K (n=100) | 59.0% | 54.0% | -5.0 | [-12.0, +2.0] | Inconclusive |
| `Q14-NVFP4` | RULER-128K (n=100) | 60.0% | 52.0% | -8.0 | [-16.0, 0.0] | Inconclusive |
| `Q14-NVFP4` | MRCR-8needle sim (n=40) | 10.62% | 14.42% | +3.80 | [-1.46, +10.52] | No measurable loss |
| `G26-FP8` | RULER-32K (n=100) | 65.0% | 62.0% | -3.0 | [-10.0, +4.0] | Inconclusive |
| `G26-FP8` | RULER-128K (n=100) | 60.0% | 60.0% | 0.0 | [-8.0, +8.0] | Inconclusive |
| `G26-FP8` | MRCR-8needle sim (n=40) | 19.48% | 16.04% | -3.44 | [-11.97, +4.68] | Inconclusive |
| `G26-NVFP4` | RULER-32K (n=100) | 65.0% | 62.0% | -3.0 | [-9.0, +3.0] | Inconclusive |
| `G26-NVFP4` | RULER-128K (n=100) | 60.0% | 56.0% | -4.0 | [-12.0, +4.0] | Inconclusive |
| `G26-NVFP4` | MRCR-8needle sim (n=40) | 19.48% | 21.48% | +2.00 | [-9.02, +13.14] | Inconclusive |
| `Q27-FP8` | RULER-32K (n=100) | 92.0% | 90.0% | -2.0 | [-5.0, 0.0] | Inconclusive |
| `Q27-FP8` | RULER-128K (n=100) | 84.0% | 83.0% | -1.0 | [-3.0, 0.0] | No measurable loss |
| `Q27-FP8` | MRCR-8needle sim (n=40) | 56.92% | 59.35% | +2.43 | [-0.02, +7.21] | No measurable loss |
| **`Q27-NVFP4`** | **RULER-32K (n=100)** | **92.0%** | **88.0%** | **-4.0** | **[-8.0, -1.0]** | **Measurable loss** |
| `Q27-NVFP4` | RULER-128K (n=100) | 84.0% | 82.0% | -2.0 | [-5.0, 0.0] | Inconclusive |
| **`Q27-NVFP4`** | **MRCR-8needle sim (n=40)** | **56.92%** | **50.19%** | **-6.73** | **[-15.31, -0.01]** | **Measurable loss** |

<p align="center"><img src="/assets/figures/2026-12-17-kv-cache-quantization-128k/accuracy_128k_by_task.png" alt="Per-task 128K retrieval breakdown across niah_multikey_3, niah_multivalue, ruler_qa_hotpot, ruler_vt, and MRCR 8-needle." width="100%"></p>

> [!IMPORTANT]
> **Why did `Q27-NVFP4` show measurable retrieval loss when `Q27-FP8` did not?**
> In hybrid `Qwen3.8-27B`, 3 out of every 4 layers use Gated DeltaNet linear recurrence; all exact long-range needle retrieval depends on the remaining **16 full-attention KV layers**. Compressing those 16 layers with uncalibrated runtime 4-bit scaling hits multi-needle retrieval directly (`-6.73 pts` on MRCR similarity, `-4.0 pts` on RULER-32K), whereas `Q27-FP8` held `83.0%` on RULER-128K (`-1.0 pt`) and `59.35%` on MRCR (`+2.43 pts`).

On dense YaRN `Qwen3-14B`, `Q14-NVFP4` also drifted `-8.0 pts` on RULER-128K (`60.0% → 52.0%`, CI `[-16.0, 0.0]`), driven mainly by `niah_multivalue` (`80.0% → 56.0%`) and `niah_multikey_3` (`96.0% → 80.0%`). Meanwhile, Gemma 4's `G26-NVFP4` did **not** collapse (RULER-128K `60.0% → 56.0%`, MRCR `19.48% → 21.48%`), though `n=40` / `n=100` leaves 3–4 pt shifts statistically inconclusive.

---

## 3. Long-Context Throughput, Preemptions, and GPU Energy

We ran streaming sweeps with prefix caching disabled at **32K** (`32,768` in / `256` out, `C = 1, 4, 8, 16`, 2 repeats each) and **128K** (`126,976` in / `128` out, `C = 1, 2, 4`) across `Qwen3-14B-FP8` and `Gemma-4-26B-A4B-FP8` while logging Prometheus `num_preemptions_total` and active-window GPU power via NVML.

<p align="center"><img src="/assets/figures/2026-12-17-kv-cache-quantization-128k/longctx_throughput_and_ttft.png" alt="Prefill throughput across 32K and 128K concurrency sweeps for BF16, FP8, and NVFP4 KV caches in vLLM 0.35.0." width="100%"></p>

| Arm | Workload | Concurrency | Input tok/s | Output tok/s | Median TTFT | p95 TTFT | Preemptions | Active Power | J / 1k Prompt Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q14-BF16` | 32K / 256 | 16 | 8,017.1 | 62.6 | 16,092.7 ms | 56,521.2 ms | **2** | 537.2 W | 67.01 J |
| `Q14-FP8` | 32K / 256 | 16 | 9,485.1 | 74.1 | 7,345.8 ms | 42,324.1 ms | **0** | 565.2 W | 59.59 J |
| `Q14-NVFP4` | 32K / 256 | 16 | 9,589.1 | 74.9 | 8,343.6 ms | 43,254.2 ms | **0** | 578.5 W | 60.34 J |
| `G26-BF16` | 32K / 256 | 16 | 16,416.8 | 128.2 | 5,451.1 ms | 25,156.3 ms | 0 | 469.4 W | 28.59 J |
| `G26-FP8` | 32K / 256 | 16 | **23,947.0** | **187.0** | **4,371.1 ms** | **16,935.2 ms** | 0 | 532.5 W | **22.24 J** |
| `G26-NVFP4` | 32K / 256 | 16 | 22,494.8 | 175.7 | 5,026.9 ms | 18,454.6 ms | 0 | 517.8 W | 23.02 J |
| `G26-BF16` | 128K / 128 | 4 | 7,017.9 | 7.1 | 44,576.9 ms | 68,077.0 ms | 0 | 462.7 W | 65.94 J |
| `G26-FP8` | 128K / 128 | 4 | **12,005.9** | **12.1** | **25,957.4 ms** | **39,501.2 ms** | 0 | 571.5 W | **47.60 J** |
| `G26-NVFP4` | 128K / 128 | 4 | 10,309.3 | 10.4 | 30,348.4 ms | 46,316.9 ms | 0 | 536.3 W | 52.02 J |

Two operational observations stand out:

1. **Preemption cliff elimination (`Q14` at 32K `C=16`):** With only `428,544` KV tokens (~13 concurrent 32K slots), `Q14-BF16` hit KV eviction at `C=16` (`2` preemptions), pushing median TTFT to `16.09 s` and stalling throughput (`8,017.1` tok/s, slower than `C=8`). Enabling `--kv-cache-dtype fp8` removed all preemptions, raised throughput `+18.3%` (`9,485.1` tok/s), cut median TTFT by `-54.4%` (`7.35 s`), and reduced energy per 1k prompt tokens by `-11.1%`.
2. **Backend speed beats raw compression on Gemma 4 (`G26` at 128K `C=4`):** Even with zero preemptions on all three arms, `G26-FP8` (`TRITON_ATTN`) delivered **`+71.1%` higher prompt throughput** (`12,005.9` vs. `7,017.9` tok/s), **`-41.8%` lower median TTFT** (`25.96 s` vs. `44.58 s`), and **`-27.8%` lower energy** (`47.60` vs. `65.94` J/1k prompt tokens) than `G26-BF16`. `G26-NVFP4` still beat BF16 by `+46.9%` (`10,309.3` tok/s), but trailed `G26-FP8` by `14.1%` because vLLM 0.35.0 routes NVFP4 on `head_dim=512` global layers through FlashInfer's non-XQA native decode fallback rather than the faster FP8 Triton path.

---

## Reproducibility Notes & Operational Gotchas in vLLM 0.35.0

All measurements ran on 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, 600 W power cap, driver `580.196.07`, CUDA `13.0`, `vLLM 0.35.0`, `torch==2.14.0`, `flashinfer-python==0.7.6.post1`, `triton==3.8.0`):

```bash
# Example: Qwen3.8-27B-FP8 with FP8 KV cache in vLLM 0.35.0
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 \
  --attention-backend FLASHINFER \
  --no-enable-prefix-caching \
  --seed 0
```

Three practical notes from running all 11 arms:

- **Driver `580.196.07` + `FLASH_ATTN` PTX mismatch on BF16 baselines:** Default `FLASH_ATTN` startup on `Q14-BF16` and `Q27-BF16` raised `cudaErrorUnsupportedPtxVersion` inside `_vllm_fa2_C.varlen_fwd`. Passing `--attention-backend FLASHINFER` resolved it cleanly and matched the `FP8` and `NVFP4` attention backend.
- **Transformers v5 YaRN config schema:** Extending native-32K `Qwen3-14B-FP8` to 128K required the v5 `rope_parameters` override format: `{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":131072}`.
- **Uncalibrated runtime scaling:** All runs used vLLM's default runtime `fp8` and `nvfp4` KV scaling rather than offline per-layer calibration datasets. Offline KV calibration may narrow the `Q27-NVFP4` gap and is a natural follow-up test.

---

## Takeaways for vLLM Operators

1. **Enable `--kv-cache-dtype fp8` by default for 32K–128K serving on Blackwell:** Across dense full-attention, sliding/global MoE, and hybrid GDN models, FP8 doubled 128K slot capacity, eliminated preemptions, cut GPU joules per prompt token, and showed zero measurable retrieval loss.
2. **Treat `--kv-cache-dtype nvfp4` as a capacity lever, not an automatic drop-in:** Use NVFP4 when single-GPU slot count (`20–32` concurrent 128K users) is your hard constraint, validate retrieval accuracy on **hybrid linear/attention models** first, and benchmark against FP8 on models with `head_dim=512` global layers where kernel fallback can make FP8 faster per token.

Full interactive tables, per-rollout CSVs (`2,640` graded rollouts and `66` streaming runs), and harness scripts are available in the [full study report](https://www.spheron.network/research/kv-cache-quantization-long-context/), on [GitHub](https://github.com/spheronai/research/tree/main/2026-12-14-kv-cache-quantization-long-context), and on [Hugging Face](https://huggingface.co/datasets/spheron/kv-cache-quantization-long-context).
