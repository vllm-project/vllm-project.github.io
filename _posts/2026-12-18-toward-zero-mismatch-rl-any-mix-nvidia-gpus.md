---
layout: post
title: "Toward Zero-Mismatch RL on Any Mix of NVIDIA GPUs"
author: "Zhen Guo (NVIDIA), Qiaorui Chen (NVIDIA), Yan Bai (NVIDIA), and Ao Shen (Inferact)"
date: 2026-12-18 09:00:00 +0000
summary: "We map Tensor Core (8 GPUs, 7 SM archs) and SFU (8 SM archs) bitwise parity, evaluate GB200 ↔ H200 and H20-3e ↔ H200 on 552B DeepSeek-V4.1-Flash, and test 6.33× lossless delta payload compression."
description: "We map Tensor Core (8 GPUs, 7 SM archs) and SFU (8 SM archs) bitwise parity, evaluate GB200 ↔ H200 and H20-3e ↔ H200 on 552B DeepSeek-V4.1-Flash, and test 6.33× lossless delta payload compression."
image: /assets/figures/2026-12-18-toward-zero-mismatch-rl-any-mix-nvidia-gpus/hero.png
social_image: /assets/figures/2026-12-18-toward-zero-mismatch-rl-any-mix-nvidia-gpus/hero.png
redirect_from:
  - /2026/12/18/zero-mismatch-gb200-h200-deepseek-v41.html
  - /blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41
tags:
  - reinforcement-learning
  - deepseek
  - hardware
  - performance
---

Large-scale reinforcement learning (RL) is heavily bottlenecked by GPU capacity—especially rollout generation, which dominates wall-clock time. In real production clusters, teams rarely have an unlimited homogeneous pool of a single latest-generation GPU. The practical move is to **pool every available GPU you have**: run policy training on Blackwell (**GB200**) while putting abundant Hopper (**H200** / **H20-3e**) capacity to work on rollout.

Until now, teams have shied away from heterogeneous RL out of a valid fear of **numerical precision and train-inference mismatch**. In disaggregated RL, **weight lag** creates smooth drift that ordinary importance sampling handles easily, whereas **kernel mismatch** across GPUs or operator backends creates spiky divergence that destabilizes policy-gradient updates. Different GPU generations and SKUs vary in Tensor Core rounding and reduction order (and are widely suspected to differ in special function units as well)—so even identical weights can quietly produce different token probabilities.

Our goal is to remove that numerical barrier: **extend strict `0 bit diff` forward alignment across mixed NVIDIA GPU fleets so teams can safely pool heterogeneous hardware without sacrificing precision**, while solving cross-cluster weight transfer with lossless delta compression. Using the full **552B DeepSeek-V4.1-Flash** checkpoint, this post walks through our hardware ground-truth measurements (Tensor Core parity across 8 shipping GPUs spanning 7 SM architectures, plus SFU parity across 8 SM architectures), two cross-generation routes on GB200 ↔ H200, same-generation H20-3e ↔ H200 validation, and hardware-agnostic cross-cluster delta weight sync.

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig1-rl-loop.html" title="Decoupled Heterogeneous Zero-Mismatch RL Verification" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 750px; border: 0; overflow: hidden;"></iframe>

*Figure 1: Decoupled heterogeneous RL verification overview — forward bitwise parity (`0/240` positions, `0/480` full-vocab tensors) is verified on 8× H200 `DP8` ↔ 8× GB200 `PCP8`; hardware-agnostic `sparse_disk/2` (`6.33×` changed-tensor payload compression) is validated independently on a separate 552B 40-layer 2-step RL checkpoint ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig1-rl-loop.html)).*

---

## 1. Hardware Ground Truth: What Matches Natively and What Doesn't

Before trying to align two different GPUs bit-for-bit, you cannot guess—you have to probe the silicon directly and measure what every instruction actually outputs.

### 1.1 Why Two GPUs Disagree on the Same Matmul: The `(G, F)` Model

Why does the same matrix multiply often differ by 1 bit across GPU architectures? Because Tensor Core accumulation is not infinite-precision: hardware groups every `G` exact products together, aligns their exponents with accumulator `C`, **keeps only `F` fractional bits and truncates the rest toward zero**, sums them as integers, and writes back to `C`. Across **8 shipping data-center GPUs spanning 7 SM architectures** (**A100 `SM80` / A10 `SM86` / L40S `SM89` / H100 & H200 `SM90` / B200 `SM100` / B300 `SM103` / RTX PRO 6000 `SM120`**, ~15.15M bitwise output comparisons), every Tensor Core instruction fits this single `(G, F)` rule: instructions with the same `(G, F)` match bit-for-bit; if either differs, outputs can diverge.

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig2-tensor-core.html" title="Tensor Core Bitwise Equivalence Map and (G, F) Model" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 670px; border: 0; overflow: hidden;"></iframe>

*Figure 2: Tensor Core bitwise equivalence classes across 8 shipping GPUs / 7 SM architectures (`SM80–SM120`, with H100 and H200 sharing `SM90`) and the unified `(G, F)` block fixed-point model ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig2-tensor-core.html)).*

Two immediate hardware consequences follow:
- **Same-family Blackwell (`B200 / B300 / SM120`)**: Hardware shares the same equivalence classes—once K-tiling, reduction order, and instruction `kind` are locked, native FP8 / MXFP8 / MXFP4 matches bit-for-bit at full speed.
- **Cross-generation Hopper ↔ Blackwell (`H200 ↔ GB200`)**: Native FP8 lives in completely different precision tiers—Hopper keeps **13 fractional bits** (with 14-bit output truncation) while Blackwell keeps **25 fractional bits**, so native FP8 cannot align directly. While both generations share the same FP16/BF16 equivalence class (`F=25`), Section 2 shows that real end-to-end speedup still depends heavily on scale layout, conversion overhead, and non-GEMM time.

### 1.2 Myth-Busting SFU / MUFU: Identical Across 8 SM Architectures

Cross-GPU drift is often blamed on hardware Special Function Units (**SFU**, called **MUFU** in NVIDIA SASS) for `exp / rsqrt / sin / cos / tanh`. Exhaustively testing every single `2^32` FP32 and `2^16` FP16/BF16 bit pattern (including NaNs) across **8 public SM architectures (`SM75` Turing through `SM120` Blackwell)** for **41 PTX `.approx` hardware MUFU instructions, `rcp.f64`, and CUDA math library functions (`expf`/`logf`)** under a pinned CUDA/driver toolchain (`--fmad=false`, no `--use_fast_math`, fixed FTZ/rounding modes) shows:

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig3-sfu-parity.html" title="Exhaustive SFU / MUFU Bitwise Parity Across 8 Public SM Archs" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 620px; border: 0; overflow: hidden;"></iframe>

*Figure 3: Exhaustive parity matrix across 8 public SM architectures (`SM75–SM120`) for 41 PTX `.approx` and math ops, plus the NVIDIA cross-gen vs. cross-vendor boundary ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig3-sfu-parity.html)).*

- **Every tested op produces bitwise-identical outputs on all inputs wherever that instruction is supported** across the 8 SM architectures (note that `ex2/tanh.bf16x2` is unavailable on `SM75–SM89`, and B300 `SM103` packs `f16x2/bf16x2 ex2` into one instruction while staying bit-identical). Hardware MUFU `.approx` ops match at the silicon level; library functions (`expf`/`logf`) and `rcp.f64` also match bit-for-bit when the CUDA toolkit, driver, and floating-point flags are pinned.
- **SFU is not the culprit behind NVIDIA cross-gen drift**—non-deterministic reduction order (Stream-K / Split-K / atomics), Tensor Core accumulator precision, and backend dispatch are.
- **Engineering boundary**: Because PTX leaves both SFU approximation and Tensor Core rounding officially *unspecified*, **NVIDIA cross-gen** stacks can safely reuse native MUFU guarded by a few-second exhaustive CI sweep on every CUDA/driver/SKU update. Across different GPU vendors, hardware SFU lookup tables differ, so 0-SFU software polynomials are still needed.

---

## 2. Full 552B DeepSeek-V4.1-Flash: Two Routes for GB200 ↔ H200

On the full 552B DeepSeek-V4.1-Flash checkpoint (40 layers, 384 routed experts, vocab 129,280), we evaluated two cross-generation alignment strategies under pure-default `DP8/EP8` on 8× H200 and 8× GB200. *(Current scope covers forward bitwise parity and cross-arch serving cost—independent Megatron backward and GB200 ↔ H200 weight updates have not yet been run; full methodology and scope details are in [Appendix B](#appendix-b-methodology-attribution-details-and-full-tables).)*

### Route A: Symmetric Unified Protocol (Full 552B `0 bit diff` Achieved)

Because H200 and GB200 diverge when accumulating long FP8 reductions natively, Route A breaks matrix multiplication into **`K=32` blocks**: each block computes a shared-semantics FP32 dot product, then multiplies its block scale and accumulates across blocks in fixed order in standard FP32. Because the per-block arithmetic contract matches on both GPUs, outputs match bit-for-bit—**entirely on floating-point Tensor Cores, with zero INT8 required for NVIDIA cross-gen**:
- **Dense (`MXFP8 × MXFP8`)**: H200 promotes E4M3 to FP16 on-chip and runs two-pass `wgmma.f16`; GB200 runs `mma.sync.e4m3`, producing bit-identical `K=32` block results.
- **MoE (`MXFP4 × MXFP8`)**: H200 unpacks FP4 to FP8 on-chip and runs `mma.sync.e4m3`; GB200 runs 5th-gen `tcgen05` with hardware `block_scale`.
- **Non-GEMM**: Fixed `CHUNK_KV=256` deterministic Sparse MLA, fixed ascending-rank EP combine, and native MUFU.

**Parity result**: `101/101` operator SHA-256 digests match across SM90 and SM100; **8× H200 (`DP8`) ↔ 8× GB200 (`PCP8` teacher-forced prefill)** achieves **`0/240` position diffs, `0/480` full-vocab (129,280-dim FP32) tensor diffs**, and `0/12` CP8 reorder diffs. *(On the distinction between shared-path `0 bit diff` and infinite-precision exact rounding, see the 1-ULP witness in [Appendix A](#appendix-a-numerical-contract-and-1-ulp-witness).)*

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig4-xarch-tpot.html" title="Full 552B Pure-Default DP8/EP8 Cross-Arch TPOT Overhead" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 580px; border: 0; overflow: hidden;"></iframe>

*Figure 4: Full 552B pure-default `DP8/EP8` cross-arch TPOT relative to each cluster's `BI=0` baseline (`100%`). Toggle the table inside the figure (or see Appendix B) for measured output throughput drops ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig4-xarch-tpot.html)).*

- **Current cost**: Cross-arch TPOT increases by **`+50.7%` to `+147.9%`** over pure-default `BI=0` (pure decode `pr=8/32/64`: H200 `+55.4% / +59.0% / +84.7%`, GB200 `+74.8% / +111.7% / +147.9%`; measured output TPS drops `-35.9%` to `-71.6%`), **not yet meeting a `≤ 20%` target**.

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig5-sweepline-roofline.html" title="H200 Rank 7 and GB200 8-Rank Non-Overlapping Step Attribution" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 620px; border: 0; overflow: hidden;"></iframe>

*Figure 5: Same-trace 40-layer exclusive step attribution at `pr=64` (`agg=512`) — (A) H200 single-rank (`rank 7` of `DP8/EP8`) Sweep-Line; (B) GB200 8-rank mean full-step exclusive breakdown, where non-GEMM already takes `17.49 ms` ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig5-sweepline-roofline.html)).*

- **Where the time actually goes (two counterintuitive findings)**:
  - **H200 — apparent comm slowdown is really straggler skew** (`32.24 → 55.99 ms`, `+23.75 ms`): `MoE (+12.34 ms)` + `Dense (+5.79 ms)` + `EP (+3.84 ms)` account for **`92.5%`**. On the surface EP communication grew by 3.84 ms, but an 8-rank barrier control proves the fabric didn't slow down—slower MoE kernels widened rank-to-rank arrival skew (`+5.01 ms`), leaving faster ranks waiting on the slowest one.
  - **GB200 — speeding up GEMM alone cannot hit `≤ 20%`** (`14.079 → 35.404 ms`, `+21.325 ms`): GEMM accounts for only half of the step (`17.91 ms`), while **non-GEMM alone already consumes `17.49 ms`** (`Attention/KV/Indexer 5.44 ms`, `EP/DP Comm 4.44 ms`, `mHC/Norm/Q/Aux 4.37 ms`—of which `2.42 ms` is `mHC/Norm/Engram` and `1.95 ms` is `Quant/Aux`—plus `3.23 ms` `Other/Overlap/Idle`). Even if GEMM were free, the step still wouldn't clear `+20%`—and our 40-layer two-pass FP16 Dense microbenchmark actually ran slower due to scale/layout overhead (see Appendix B). Closing the gap requires co-optimizing both the unified GEMM layout and non-GEMM paths.

### Route B: Asymmetric Emulation (Keep H200 Fast, Make GB200 Imitate H200)

A tempting alternative is to **leave H200 untouched on full-speed production `humming 0.1.20`** (only disabling non-deterministic Stream-K, `+0.7%` prefill cost) and make the faster **GB200 reproduce Hopper's low-precision K32 truncation in software**. We pushed this approach to its limit on real 552B `layers.6` weights with synthetic Gaussian activations on a single EP shard (`48/384` experts):

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig6-route-b-humming.html" title="Asymmetric Emulation (GB200 Emulating H200 Humming) K256 Sprint and Layer-6 Single-Shard MoE" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 720px; border: 0; overflow: hidden;"></iframe>

*Figure 6: Route B results — (A) 5-generation K256 kernel sprint closing `76.7%` of the gap to native UTCMMA; (B) Layer-6 single-EP-shard replay vs. GB200's silicon truncation floor ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig6-route-b-humming.html)).*

- **Why we ruled out Route B for training**: Five generations of kernel optimization sped up emulation by `2.90×–3.48×` with strict `0 / 8,581,120` BF16 diffs, yet small-batch `bs8` still runs **`3.36×` slower** and large-batch `prefill` runs **`18.23×` slower (`36.37×` vs. UMMA)**. Because Blackwell's `tcgen05` has no hardware mode to mimic Hopper's coarser truncation, emulation falls back to CUDA Cores and already hits **`71.6%` of GB200's silicon truncation ceiling** (an absolute prefill floor of `~12.8 ms`). Since RL trainer forward passes are inherently large-batch prefills, software tuning cannot break through that hardware wall—**Route A is the only viable path forward for cross-generation alignment**.

---

## 3. Same-Generation Hopper Cross-SKU: 8× H20-3e ↔ 8× H200

Mixing **different SKUs from the same GPU generation** is much simpler. We validated full 552B parity between **141 GB HBM3e H20-3e** and **141 GB H200** *(note: standard **96 GB H20** native-batch validation remains in progress; H20-3e does not substitute for standard H20 sign-off)*:

- **Parity**: Under native batched `TP8/EP8` and `DP8 ↔ PCP8`, **as long as both SKUs run the same build, mode, and operator backend, outputs match bit-for-bit**—`101/101` operator digests match, all `3,072/3,072` selected positions match in each of the three tested modes, and all **`600/600` full-vocab (129,280-dim) capture files under `CROSS_ARCH=1` (`DP8 ↔ PCP8`)** match H200 by SHA-256. Mixing modes or backends immediately diverges on all `3,072` positions.
- **Serving cost**: On the current cross-arch build at `8K→1K (agg=64)`, measured E2E output throughput moves from `2,318.0` to `687.5 tok/s` (`-70.3%`) on H20-3e and from `3,849.2` to `1,215.5 tok/s` (`-68.4%`) on H200; see [Appendix B](#appendix-b-methodology-attribution-details-and-full-tables) for the full 3-arm breakdown and steady-window rates.

---

## 4. Cross-Cluster Delta Weight Sync: `sparse_disk/2`

Heterogeneous or cross-cluster RL cannot share on-GPU CUDA IPC, and transferring a full 552B checkpoint every step stalls training. Fortunately, **after one RL step, nearly half of all model tensors do not change at all, and changed weights typically flip only their lowest bits**. Inspired by Baseten's bitwise-XOR + Zstd delta weight sync design ([Optimizing Delta Weight Syncs for Managed Rollouts](https://www.baseten.co/blog/optimizing-delta-weight-syncs-for-managed-rollouts/), [The Fastest Delta Weight Syncs in the World](https://www.baseten.co/blog/the-fastest-delta-weight-syncs-in-the-world/)) and building directly on vLLM's upstream `sparse_disk` backend ([vllm#69112](https://github.com/vllm-project/vllm/pull/69112)), we implemented **`sparse_disk/2`** in [aoshen02/vllm#373](https://github.com/aoshen02/vllm/pull/373) as a **hardware-agnostic** byte-level delta format and validated its 4-stage pipeline independently in a **separate 8-GPU 552B 40-layer 2-step RL loop** (distinct from the GB200 ↔ H200 forward study above):

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig7-delta-weight-load.html" title="Cross-Cluster Delta Weight Sync sparse_disk/2 Pipeline and Compression" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 760px; border: 0; overflow: hidden;"></iframe>

*Figure 7: `sparse_disk/2` four-stage pipeline, aggregate changed-tensor payload compression across all 8 EP ranks on a decoupled 552B 40-layer 2-step RL loop (`48.81 → 7.71 GiB`, `6.33×` lossless payload reduction), and `8/8 EP` zero-SHA-mismatch gate ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig7-delta-weight-load.html)).*

1. **Block-level Bitwise-XOR + adaptive `dense_fallback`**: Frozen Engram embedding tables are excluded upfront via `frozen_prefixes` (outside the `15,590` release tensors). Among the `15,590` release tensors, **`7,328` (`47.0%`) are unchanged and skipped**—including most unrouted MXFP4 expert weights that dominate raw checkpoint bytes. For the remaining `8,262` changed tensors, XORing old and new weights turns nearly all high-order bytes to zero—sparse updates store 32B block coordinates, while dense updates fall back to whole-tensor XOR to avoid index bloat.
2. **Lossless `SDZ1` (Zstd) streaming compression**: Streaming Zstd compresses the **`48.81 GiB`** aggregate raw payload of all `8,262` changed tensors across all 8 EP ranks (exported as `320` per-layer EP shards across 40 layers × 8 ranks plus `1` rank-0 resident shard = **`321` `.sdz` shards total**) losslessly down to **`7.71 GiB`** (**`6.33×` changed-tensor payload compression**).
3. **Two-stage background staging (`stage_only` → `publish_diff`)**: Rollout workers decode incoming delta shards in the background and switch weights atomically at the step boundary.
4. **Fail-closed triple SHA-256 gate**: Every reload verifies `base`, `target`, and `gpu_post_reload` SHA-256 digests across all `8/8` EP ranks with **0 SHA mismatches**.

---

## 5. Choosing a Protocol & Three Key Engineering Lessons

<iframe class="vllm-embed" src="/assets/interactive_pages/gb200-h200-xarch-fig8-protocol-tree.html" title="Three-Tier Heterogeneous Zero-Mismatch Protocol Selection" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 570px; border: 0; overflow: hidden;"></iframe>

*Figure 8: Three-tier protocol selection by hardware proximity — same-gen (stay native), NVIDIA cross-gen (unified FP protocol + native MUFU), and cross-vendor (associative integer anchors + 0-SFU polynomials) ([open full-screen](/assets/interactive_pages/gb200-h200-xarch-fig8-protocol-tree.html)).*

Alongside the three-tier map in Figure 8, three practical pitfalls mattered most when scaling to 552B:

1. **Eliminate hidden non-determinism on a single GPU before aligning across GPUs**: Dynamic Stream-K, M-dependent Split-K (e.g. `deep_gemm.mega_mhc` switching at `M>=200`), and atomic scatter (`do_finalize=True`) break determinism even within one GPU. Lock tiling and reduction order across all batch sizes first.
2. **Lock compiler flags and signed-zero boundaries**: Enforce `--fmad=false` / `-ffp-contract=off`, forbid `--use_fast_math` and `--ftz=true`, use fixed ascending-rank collectives, and normalize `-0.0 → +0.0`.
3. **Turn unspecified hardware behavior into a few-second CI gate**: Because PTX leaves Tensor Core rounding and SFU approximations *unspecified*, run the Tensor Core probe and exhaustive SFU sweep automatically on every driver, CUDA, or SKU upgrade.

---

## Code & Reproducibility

- **vLLM cross-arch (`SM90 ↔ SM100`) + Hopper BI + `sparse_disk/2`**: [vllm-project/zero-mismatch-rl@`vllm/deepseek-v4.1-flash-xarch`](https://github.com/vllm-project/zero-mismatch-rl/tree/vllm/deepseek-v4.1-flash-xarch) (pinned on `vllm-project/vllm@203b1554d0` / `vLLM 0.35.0rc1`)
- **Route B standalone benchmark (K256 / Layer-6 replay)**: [vllm-project/zero-mismatch-rl@`perf/deepseek-v4.1-flash-humming-k256`](https://github.com/vllm-project/zero-mismatch-rl/tree/perf/deepseek-v4.1-flash-humming-k256)
- **Case notes**: [vllm-project/zero-mismatch-rl `xarch-gb200-h200.md`](https://github.com/vllm-project/zero-mismatch-rl/blob/main/cases/deepseek-v4.1-flash/xarch-gb200-h200.md)
- **Delta weight sync (`sparse_disk/2`) PR**: [aoshen02/vllm#373](https://github.com/aoshen02/vllm/pull/373) (extending upstream `sparse_disk` in [vllm#69112](https://github.com/vllm-project/vllm/pull/69112))

## Acknowledgements

We thank the **Baseten** team for pioneering and sharing the bitwise-XOR + Zstd delta weight sync architecture for managed RL rollouts ([Optimizing Delta Weight Syncs for Managed Rollouts](https://www.baseten.co/blog/optimizing-delta-weight-syncs-for-managed-rollouts/), [The Fastest Delta Weight Syncs in the World](https://www.baseten.co/blog/the-fastest-delta-weight-syncs-in-the-world/)), which directly inspired the `sparse_disk/2` XOR + Zstd format in Section 4. We also thank **Shuolei Wang** (`@ShuoleiWang`) and **Aravind Kurapati** (`@AravindKurapati`) for designing and upstreaming vLLM's `sparse_disk` weight-transfer engine ([vllm#69112](https://github.com/vllm-project/vllm/pull/69112), [#61083](https://github.com/vllm-project/vllm/pull/61083)).

---

## Appendix A: Numerical Contract and 1-ULP Witness

It is important to separate **cross-arch `0 bit diff`**, **agreement on the selected arithmetic path**, and **mathematical infinite-precision exact rounding (`0 ULP`)**. Route A guarantees bitwise agreement between both GPUs on the selected `K=32` floating-point arithmetic path, not infinite-precision exact dot products:

In a constructed witness on real layer-0 `wq_a` weights with synthetic BF16 activations where only the first `K=32` block is nonzero, all **32 activation byte encodings** in that nonzero block survive the production quantizer losslessly. Yet **after operand quantization**, the exact scaled integer dot is `−23.0625014...` (nearest BF16 **`−23.125`**, `0xc1b9`), while both H200 and GB200 return **`−23.0`** (`0xc1b8`, 1 ULP). The 1-ULP gap arises post-quantization, confirming both GPUs match each other bit-for-bit on the chosen hardware arithmetic semantics rather than an infinite-precision oracle.

---

## Appendix B: Methodology, Attribution Details, and Full Tables

### B.1 Methodology and Scope Disclosures
- **Pure-default baselines**: All `BI=0` baselines run 100% vLLM defaults (`FULL_AND_PIECEWISE` Breakable CUDA Graphs, `kv=auto`, zero CLI overrides); `BI=1` and cross-arch modes toggle only environment flags. All `DP8` decode runs verified per-rank saturation at `pr=8/32/64` (`agg=64/256/512`) via server scheduling logs.
- **GB200 ↔ H200 scope**: Validates forward parity only (`8× H200 DP8`, 51 default graphs/rank vs. `8× GB200 PCP8` teacher-forced prefill; `548` / `516` full-graph replays plus `0/12` CP8 reorder diffs). Independent Megatron backward and GB200 ↔ H200 weight sync have not yet been run.
- **Attribution and microbenchmark details**: H200 Sweep-Line comes from `rank 7` of the 8-rank `DP8/EP8` deployment in a same-trace window (`11` `BI=0` / `12` `BI=1` decode steps; Attention ran `0.21 ms` faster, `7.22 → 7.01 ms`; H200 lacked hardware performance counter access, so the split is an empirical trace breakdown rather than a proven silicon floor); GB200 attribution averages all 8 ranks over `14` `BI=0` / `12` `BI=1` decode steps. On GB200 40-layer expanded-scale Dense microbenchmarks (`pr=64`), a two-pass FP16 candidate (`D=0` then `D=1`) matching H200 took `14.73 / 16.13 ms` vs. `10.01 ms` for the current `K=32` path (while independent `D=0` halves diverged on `17,113/49,152` outputs). Route B's best kernel uses zero-spill streaming `f2i_stream` + off-diagonal `tcgen05` `HMNMX2` hybrid dispatch, reaching `71.6%` of GB200's `F2I.RZ` ceiling (`98B K32-slabs/s`).
- **H20-3e sub-scopes**: Within each SKU, same-engine autograd DAPO scoring verified `0 / 12,288` per mode (`0 / 36,864` total, `KL = 0.0`), validating scoring consistency rather than an external trainer. Earlier runtimes observed batched re-scoring drift on standard 96 GB H20; standard H20 native-batch validation remains in progress.

### B.2 Route A: Full 552B Pure-Default `DP8/EP8` Cross-Arch Overhead

| Workload (`per-rank` / `aggregate` concurrency) | 8× H200 (TPOT / Latency Δ / Measured Output TPS Δ) | 8× GB200 (TPOT / Latency Δ / Measured Output TPS Δ) |
|---|---|---|
| Pure Decode `pr=8 (agg=64)` | `14.64 → 22.76 ms` (**`+55.4%`** / **`-36.8%`**) | `9.49 → 16.59 ms` (**`+74.8%`** / **`-43.3%`**) |
| Pure Decode `pr=32 (agg=256)` | `22.47 → 35.73 ms` (**`+59.0%`** / **`-35.9%`**) | `11.86 → 25.10 ms` (**`+111.7%`** / **`-54.0%`**) |
| Pure Decode `pr=64 (agg=512)` | `28.54 → 52.71 ms` (**`+84.7%`** / **`-44.0%`**) | `13.77 → 34.14 ms` (**`+147.9%`** / **`-58.9%`**) |
| `1K/4K` (`pr=8 / 32`, `agg=64 / 256`) | `14.21→21.60` / `23.79→37.60` (**`+52.0% / +58.0%`**, TPS **`-36.3% / -39.6%`**) | `9.27→16.35` / `11.57→25.35` (**`+76.5% / +119.1%`**, TPS **`-46.4% / -57.5%`**) |
| `8K/1K` (`pr=1 / 4 / 8`, `agg=8 / 32 / 64`) | `11.03→16.62` / `12.68→22.34` / `15.02→35.16` (**`+50.7% / +76.2% / +134.1%`**, TPS **`-45.7% / -59.6% / -68.0%`**) | `7.89→13.78` / `8.60→17.67` / `9.42→22.05` (**`+74.7% / +105.5% / +134.0%`**, TPS **`-52.6% / -65.4% / -71.6%`**) |

### B.3 Route B: Layer-6 Single-EP-Shard Replay (Real Weights + Synthetic Gaussian Activations)

| Layer-6 Replay (`E_local=48 / 384` experts) | H200 `BI=0` / `BI=1` (Graph) | GB200 Native FP8-128 / UMMA | GB200 Exact Best (Graph) | GB200 vs Native (FP8-128 / UMMA) | Cross-Arch Bit Diffs |
|---|---:|---:|---:|---:|---|
| `bs8` (`M=34`, 18/48 E) | `148.6 / 173.5 µs` | `186.2 / 125.3 µs` | **`624.9 µs`** | **`3.36×`** / `4.99×` | `0 / 133,120` |
| `bs32` (`M=150`, 28/48 E) | `239.9 / 281.4 µs` | `280.4 / 173.4 µs` | **`2021.2 µs`** *(f2i_stream)* | **`7.21×`** / `11.66×` | `0 / 634,880` |
| `bs64` (`M=306`, 34/48 E) | `329.3 / 356.6 µs` | `369.7 / 204.9 µs` | **`3812.7 µs`** | **`10.31×`** / `18.61×` | `0 / 1,223,680` |
| `prefill` (`M=1608`, 39/48 E) | `826.6 / 832.6 µs` | `981.0 / 491.7 µs` | **`17881.0 µs`** | **`18.23×`** / `36.37×` | `0 / 6,589,440` |

### B.4 Hopper Cross-SKU: 8× H20-3e and 8× H200 Three-Arm Serving Cost (Pure-Default `DP8/EP8`)

*(On `vllm/deepseek-v4.1-flash-xarch`, SM90 MoE runs `Block32Mxfp4GroupedExperts` and Dense runs `wgmma.f16`; the earlier `HummingIndexedExperts` same-gen native-BI path was not included in this 3-arm table.)*

| Cluster (Full 552B `DP8/EP8`) | Metric & Scope | `BI=0` Default | `BI=1` Native (`CROSS_ARCH=0`) | `BI=1 + CROSS_ARCH=1` |
|---|---|---:|---:|---:|
| **8× H20-3e** (141 GB) | Steady decode window `pr=64 (agg=512)` *(client `perf_counter` ÷ 40; derived window rate)* | `51.28 ms` *(9,985 tok/s)* | `80.45 ms` *(6,364 tok/s)* | `87.61 ms` *(5,844 tok/s)* |
| **8× H20-3e** (141 GB) | **E2E `8K→1K (agg=64)` measured output throughput** | **`2,318.0 tok/s`** | **`750.3 tok/s`** (`-67.6%`) | **`687.5 tok/s`** (`-70.3%`) |
| **8× H200** (141 GB) | Steady decode window `pr=64 (agg=512)` *(client `perf_counter` ÷ 40; derived window rate)* | `30.55 ms` *(16,758 tok/s)* | `49.23 ms` *(10,400 tok/s)* | `54.44 ms` *(9,406 tok/s)* |
| **8× H200** (141 GB) | **E2E `8K→1K (agg=64)` measured output throughput** | **`3,849.2 tok/s`** | **`1,391.6 tok/s`** (`-63.8%`) | **`1,215.5 tok/s`** (`-68.4%`) |

<script>
(function () {
  // Resize embedded interactive figures to their content height (they post it when framed).
  window.addEventListener('message', function (event) {
    var d = event.data;
    if (!d || d.type !== 'vllm-embed-resize' || typeof d.height !== 'number') return;
    var frames = document.querySelectorAll('iframe.vllm-embed');
    for (var i = 0; i < frames.length; i++) {
      if (frames[i].contentWindow === event.source) {
        frames[i].style.height = Math.ceil(d.height) + 'px';
      }
    }
  });
})();
</script>
