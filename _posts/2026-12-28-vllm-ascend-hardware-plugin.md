---
layout: post
title: "From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution"
author: "The Ascend Team on vLLM"
summary: "Two years after vLLM's hardware plugin RFC, here is how vLLM Ascend evolved across multi-process hooks, CustomOp and PluggableLayer dispatch, customized KV cache, ACLGraph, and cross-repo CI."
image: /assets/figures/ascend-hardware-plugin/cover.jpg
social_image: /assets/figures/ascend-hardware-plugin/cover.jpg
tags:
  - hardware
  - ecosystem
  - kv-cache
  - vllm-ascend
---

<img src="/assets/figures/ascend-hardware-plugin/cover.jpg" alt="vLLM Ascend: From Vendor Forks to Native Plugins. A puzzle-shaped chip fits into a matching socket on a circuit board." width="100%">

Two years ago, when we co-authored [vLLM's original hardware plugin RFC](https://github.com/vllm-project/vllm/issues/11162) and launched [**vLLM Ascend**](https://github.com/vllm-project/vllm-ascend) (`vllm-ascend`), our goal was straightforward: run Ascend NPUs natively on vLLM without maintaining a lagging fork or scattering `if/else` device branches across `vllm` core. By the time we published [our May 2025 progress report](https://vllm.ai/blog/2025-05-12-hardware-plugin), `vllm-ascend` had proven that an out-of-tree Python package could boot cleanly by implementing `Platform`, `Worker`, `ModelRunner`, `AttentionBackend`, and `Communicator`. That same out-of-tree plugin model now underpins TPU, Gaudi, Spyre, and Tenstorrent backends across the community.

At the end of that May 2025 post, we listed four open challenges for `vllm-ascend`'s next phase:

1. Full V1 engine and multimodal (VLM) maturity;
2. Deeper plugin hooks for custom operators, schedulers, and graph mode;
3. Native hardware performance without sacrificing the standard vLLM experience;
4. Long-term stability across fast-moving upstream releases.

Running vLLM on 310P, Atlas A2, Atlas A3, and A5 taught us how much the placement of a hook matters. Well-placed operator, layer, and KV cache hooks let shared models pick up NPU fusions directly, while out-of-tree `ModelRegistry` hooks let recent frontier architectures ship Ascend-tailored model definitions on Day 0 without forking `vllm` core.

---

## 1. What the Plugin Model Delivers for Ascend Users

Upstream vLLM owns the API server, request scheduler, core KV cache coordinator, and shared model library, while Ascend-specific runtime management, out-of-tree frontier model implementations, customized KV cache layouts, fused kernels, static graph replay, and collective communication live in `vllm-ascend` and load dynamically at startup. In day-to-day serving, that split pays off in three ways.

### 1.1 The Standard vLLM Experience with Zero Extra Learning Curve

Start from a prebuilt `vllm-ascend` container image (which bundles validated CANN, TorchNPU, `vllm`, and `vllm-ascend` versions; see the [Quick Start](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) and [Installation Guide](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html) for matched versions and manual setup). Once installed, vLLM discovers the Ascend backend automatically via Python `entry_points`, so CLI flags, OpenAI-compatible endpoints, tensor parallelism (TP), expert parallelism (EP), prefix caching, chunked prefill, and structured outputs work just as they do on GPUs:

```bash
# Inside the prebuilt vLLM Ascend container (e.g. quay.io/ascend/vllm-ascend:v0.30.0.post2):
vllm serve Qwen/Qwen3.6-35B-A3B \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 32768
```

### 1.2 Day-0 Model Support with Native NPU Performance

Model bring-up on Ascend follows two complementary paths. For established architectures in upstream vLLM, `vllm-ascend` accelerates execution in place by plugging in CANN / `aclnn` fused kernels, Cube-friendly fractal weight layouts (such as `FRACTAL_NZ` for W8A8, W4A8, and W4A4 quantization), customized KV cache specs, and `ACLGraph` static graph replay. For recent frontier models and speculative drafters (such as DeepSeek-V4, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen4, Kimi K3.1, and MiniMax-M3, along with `MTP`, `DSpark`, and `DFlash`), `vllm-ascend` registers dedicated out-of-tree model definitions in [`vllm_ascend/models/`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/models/__init__.py#L24-L185) through `ModelRegistry.register_model`. Those out-of-tree models still compose the same Ascend operator and layer building blocks underneath, while letting us ship custom sparse attention pipelines, heterogeneous KV cache topologies, NPU-side multimodal preprocessing, and host-memory lookup tables (such as Engram) on Day 0 without waiting on upstream model refactors.

### 1.3 Predictable Upgrades Without Lagging Vendor Forks

Instead of stranding users on a fork months behind upstream, automated upstream interface analysis and dual-baseline (`main2main`) NPU CI keep `vllm-ascend` aligned with vLLM's release cadence. Each release ships with a verified compatibility matrix across `vllm`, `vllm-ascend`, CANN, and PyTorch.

---

## 2. Inside the Architecture: How vLLM Ascend Plugs In Across the Stack

Swapping whole subsystems like `Worker` or `AttentionBackend` got `vllm-ascend` out of tree in 2025, but production optimization quickly exposed a gap: while frontier Day-0 models often need dedicated out-of-tree model definitions, duplicating shared upstream model files or forking a runner just to accelerate one common operator brings maintenance debt right back.

Working with the vLLM community, `vllm-ascend` helped push extension points much deeper into the stack, covering multi-process lifecycle hooks, individual operators, composite model layers, standalone Triton kernels, customized KV cache planning, and static graph replay.

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-plugin-architecture.html" title="vLLM Ascend full-stack plugin architecture" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 780px; border: 0; overflow: hidden;"></iframe>

*Figure 1. Select a layer to see which parts of startup, model execution, KV cache planning, and graph replay the plugin takes over.*

The serving example uses the `v0.30.0.post2` image. For the implementation details below, we follow [vLLM Ascend at `cf929ec`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/worker/worker.py#L708-L716) and [its verified upstream vLLM revision, `a29e776`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/vllm-main-verified.commit#L1).

### 2.1 Platform & Multi-Process Runtime Layer

In vLLM's V1 engine architecture, the front-end API server, the `EngineCore` scheduler, and per-device workers run in **separate processes**. To handle that without leaking device state across processes, `vllm-ascend` coordinates two distinct `entry_points` groups in `setup.py`:

```python
# setup.py — Dual entry-point groups for multi-process plugin discovery
entry_points={
    "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
    "vllm.general_plugins": [
        "ascend_kv_connector = vllm_ascend:register_connector",
        "ascend_model_loader = vllm_ascend:register_model_loader",
        "ascend_service_profiling = vllm_ascend:register_service_profiling",
        "ascend_model = vllm_ascend:register_model",
    ],
}

# vllm_ascend/__init__.py — Returns class path without initializing an NPU context
def register():
    return "vllm_ascend.platform.NPUPlatform"
```

- **`vllm.platform_plugins` (Lazy platform discovery):** Returns the `"vllm_ascend.platform.NPUPlatform"` class path without eagerly creating an NPU device context inside the API server process. Because `NPUPlatform` subclasses `vllm.platforms.Platform` and Python evaluates decorators like `@current_platform.inference_mode()` at import time, vLLM defers platform resolution until first actual access and verifies import purity in isolated subprocess tests.
- **`vllm.general_plugins` (Subprocess-wide extensions):** Automatically invoked across every spawned `EngineCore` and worker subprocess before execution begins, registering Ascend's `KVConnector` and weight-transfer engines, high-throughput checkpoint loaders (`bigtensorloader`, `netloader`, and `rfork`), service-level profiling hooks, and lazy out-of-tree `ModelRegistry` entries for frontier models.

Once active, `NPUPlatform` hooks into configuration parsing and wires Ascend's runtime subsystems into vLLM while abstracting hardware differences internally:

- **CLI quantization, KV dtypes, and structured configuration:** Before argument parsing finishes, `NPUPlatform.pre_register_and_update()` dynamically injects Ascend quantization backends (such as `--quantization ascend` via ModelSlim) and custom KV-cache dtype handlers (covered in Section 2.3). Once parsed, `check_and_update_config()` validates structured `--additional-config` options into `AscendConfig` and binds the worker, KV cache config builder, scheduler (`--scheduler-cls` when needed), and static graph mode.
- **Worker, Model Runner V2, and `HardwareProfile`:** `NPUWorker` manages NPU memory pools and uses Ascend's `NPUModelRunner` for the **Model Runner V2** execution path. Inside the plugin, a semantic **`HardwareProfile`** layer replaces scattered chip-name checks with capability queries (`HardwareCapability`), allowing a single codebase to span Triton-free `310P` cards, `A2` and `A3` clusters, and `A5` hardware.
- **Scale-out parallelism and disaggregated serving:** An **HCCL**-backed device communicator supports TP, DP, PP, and EP (including 64-NPU Wide-EP deployments such as [DeepSeek-V4.1-Flash on Atlas 950 SuperPoD](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash)), alongside Prefill / Decode Context Parallelism (PCP / DCP) for long contexts, while `KVConnector` integrations with Mooncake and HIXL power cross-node Prefill-Decode (PD) disaggregation.

### 2.2 Model & Operator Layer: Scoped Hooks and Governed Day-0 Patches

When a frontier model launches on Day 0, upstream vLLM does not always have an extension hook at every new boundary yet. Rather than letting ad-hoc monkey-patches sprawl across the codebase, `vllm-ascend` pairs **scoped upstream compute hooks** with a **strictly governed transitional `patch/` lifecycle**.

We group temporary patches in `vllm_ascend/patch/` by when they load. Platform patches can wrap [`EngineCore` startup](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/patch/platform/patch_engine_core.py#L56-L65) and [replace the default scheduler](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/patch/platform/patch_balance_schedule.py#L1141-L1146) when no scheduler class is specified. Worker patches load during worker initialization. Our [review checklist](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/agent-review/L2/patch/checklist.md#L10-L38) asks authors to document the target, rationale and retirement plan, track removal in an issue and link any related upstream PR.

`NPUPlatform.get_attn_backend_cls()` selects an attention backend. For MoE, [`NPUPlatform.get_moe_backends()`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/platform.py#L218-L223) returns a map of backend names to candidate implementations. [vLLM's MoE oracle](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/layers/fused_moe/oracle/base.py#L113-L147) checks the configuration and selects a compatible backend. When backend selection alone is insufficient, we use three finer-grained hooks. Our rule is to **intercept at the narrowest boundary where all inputs required for hardware fusion are still available together.**

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-compute-hooks.html" title="vLLM Ascend scoped compute hooks" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 495px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Switch tabs to compare a layer replacement, a single-operator swap, and a Triton kernel override.*

#### 2.2.1 Operator Replacement (`@CustomOp.register_oot`)

Early `CustomOp` dispatch only let backends override `forward`. On Ascend, RoPE requires extra buffers during `__init__`, while quantized Linear and MoE layers need post-load weight hooks to repack tensors into Cube-friendly `FRACTAL_NZ` layouts bound to custom `csrc/` `torch.ops._C_ascend` (`aclnn`) kernels.

With `@CustomOp.register_oot`, vLLM swaps in the registered Ascend subclass **at construction time**. In `vllm-ascend`, a central `REGISTERED_ASCEND_OPS` table maps **over 30 core building blocks** (spanning single operators and `PluggableLayer` composite blocks) and routes to `_310p` compatibility implementations when `HardwareProfile` requires it:

```python
# vllm_ascend/utils.py — Construction-time op and PluggableLayer registration
REGISTERED_ASCEND_OPS = {
    "RMSNorm": AscendRMSNorm,
    "RotaryEmbedding": AscendRotaryEmbedding,
    "QKVParallelLinear": AscendQKVParallelLinear,
    "MMEncoderAttention": AscendMMEncoderAttention,
    "MultiHeadLatentAttentionWrapper": AscendMultiHeadLatentAttention,
    "MoERunner": AscendMoERunner,
    # ... 30+ single operators and PluggableLayer blocks
}

if get_current_hardware_profile().supports(
    HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS
):
    REGISTERED_ASCEND_OPS.update({
        "RMSNorm": AscendRMSNorm310,
        "MMEncoderAttention": AscendMMEncoderAttention310,
        "MoERunner": AscendMoERunner310,
        # ... Triton-free 310P compatibility subclasses
    })

for name, op_cls in REGISTERED_ASCEND_OPS.items():
    CustomOp.register_oot(_decorated_op_cls=op_cls, name=name)
```

Multimodal models show how much maintenance this eliminates. Earlier on, Qwen2.5-VL called vision RoPE via a plain function rather than a `CustomOp`, forcing a monkey-patch over all of `VisionAttention.forward` (`patch_qwen2_5_vl.py`). Once vLLM exposed `MMEncoderAttention` and vision RoPE as standard operators, we could remove that patch. Dozens of vision and audio model files use `MMEncoderAttention`, including [Qwen2.5-VL](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/models/qwen2_5_vl.py#L356), [InternViT](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/models/intern_vit.py#L188), and [FunASR](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/models/funasr.py#L509). One `AscendMMEncoderAttention` registration lets them share the same NPU implementation.

#### 2.2.2 Composite Layer Fusion (`PluggableLayer`)

Sometimes a single operator boundary is too narrow for multi-operator fusion. In DeepSeek's Multi-head Latent Attention (MLA), Ascend provides a fused `npu_kv_rmsnorm_rope_cache` kernel that normalizes compressed latent KV (`kv_c`), applies RoPE to the positional key slice (`k_pe`), and writes directly into slotted KV cache memory in one launch. In upstream vLLM's default MLA wrapper, however, the KV projection tensor is already split, normalized, and rotated before the inner attention backend is invoked (Figure 2).

To fuse across those steps without editing DeepSeek model files, we worked with upstream to introduce **`PluggableLayer`** for composite modules that own shared weights and state. Registered through the same `REGISTERED_ASCEND_OPS` table, `vllm-ascend` replaces outer composite blocks such as `MultiHeadLatentAttentionWrapper` (for DeepSeek and Kimi MLA), MoE execution blocks (`MoERunner` and `RoutedExperts`), and hybrid linear-attention modules (`GatedDeltaNetAttention`), feeding intact tensors straight into fused NPU kernels.

#### 2.2.3 Non-Module Kernel Dispatch (`Triton Dispatcher`)

Outside `nn.Module` trees, sampling (`gumbel_sample`) and structured-output grammar masking (`apply_grammar_bitmask`) invoke Triton kernels and launch wrappers directly from worker loops. Because Python's `from module import func` binds a local reference in every importing file, replacing `gumbel_sample` used to require patching five different upstream modules, and a sixth import added upstream could silently bypass the NPU implementation.

vLLM's **Triton Dispatcher** (`NPUPlatform.register_triton_kernel_overrides`) solves this by matching kernel objects by identity across loaded modules and JIT warmup caches, rebinding all references from a single declarative table while also supporting in-place launch parameter overrides (such as `BLOCK_SIZE` tuning).

| Extension Hook | Interception Scope | Representative Ascend Workloads |
| :--- | :--- | :--- |
| **`get_attn_backend_cls`** / **`get_moe_backends`** | Attention backend selection and MoE backend registration | CANN FlashAttention, PagedAttention, paged MLA, and Ascend MoE backends |
| **`CustomOp.register_oot`** | Construction-time class swap, state init, and `FRACTAL_NZ` weight repacking | RoPE, RMSNorm, quantized Linear, `MMEncoderAttention` (shared by dozens of vision and audio model files) |
| **`PluggableLayer`** | Multi-operator composite fusion preserving unsplit tensors across submodules | DeepSeek / Kimi MLA wrappers (`npu_kv_rmsnorm_rope_cache`), `MoERunner`, `GatedDeltaNetAttention` |
| **`Triton Dispatcher`** | Identity-based override or launch tuning for Triton kernels and launch wrappers outside `nn.Module` | Sampling (`gumbel_sample`), structured-output bitmasking (`apply_grammar_bitmask`) |

### 2.3 Customized KV Cache: Pluggable Dtypes, Specs, and Placement

Standard GPU KV cache defaults assume uniform per-layer K/V tensors, or raw `uint8` storage for Cutlass `fp8` kernels. On Ascend, CANN attention and sparse-attention kernels require hardware-specific payload dtypes, Cube-aligned `FRACTAL_NZ` (`PA_NZ`) block formats, co-located quantization scales, and multi-component page topologies across MLA, Sparse Flash Attention (SFA / DSA / QSA), hybrid linear-attention models, and speculative drafters. Rather than patching vLLM's core allocator, `vllm-ascend` customizes KV cache management through three upstream plugin seams:

- **Pluggable KV-cache dtype handlers (`@register_kv_cache_dtype`):** During platform pre-registration, [`kv_cache_dtype_handlers.py`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/core/kv_cache_dtype_handlers.py#L21-L100) registers Ascend handlers for `fp8`, `int8`, `mxfp8`, `mxfp4` (two-value packed `uint8` E2M1 storage for QSA), and `hif8`. Re-registering `"fp8"` maps storage to native `torch.float8_e4m3fn` rather than `torch.uint8` and returns `KVQuantMode.CUSTOM`, letting Ascend backends manage quantized payload and scale kernels directly while `--kv-cache-dtype` CLI validation works natively.
- **Heterogeneous `KVCacheSpec` descriptors and physical views:** In [`kv_cache_interface.py`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/core/kv_cache_interface.py#L226-L495), `vllm-ascend` extends `MLAAttentionSpec` and `FullAttentionSpec` to describe multi-component pages accurately. `AscendMLAAttentionSpec` tracks component-major (`[NoPE][RoPE]`) versus token-interleaved MLA pages, embedded scale dimensions, and block-stride addressing; `AscendSFAIndexerCacheSpec` models TP-replicated sparse indexer key and scale caches that share logical block IDs with MLA while owning a separate physical region; and `AscendPackedAttentionSpec` packs multi-tensor K, V, and `fp32` scale components into a single kernel page (such as MiniMax-M3 INT8). At runtime, attention backends expose strided tensor views over unified backing allocations or opt into `PA_NZ` fractal cache layouts (`enable_kv_nz`) for Cube-engine reads.
- **Platform-specific grouping and placement (`AscendKVCacheConfigBuilder`):** Cross-worker block budgeting stays in `vllm.v1.core.kv_cache_planning`, which delegates grouping and physical tensor placement to [`NPUPlatform.get_kv_cache_config_builder_cls()`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/platform.py#L148-L149) ([`KVCacheConfigBuilder`](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/kv_cache_config_builder.py#L21-L102)). [`AscendKVCacheConfigBuilder`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/core/kv_cache_config_builder.py#L240-L354) partitions heterogeneous layers into coordinated `KVCacheGroup`s: pairing MLA and SFA indexer groups, co-locating DCP-sharded long-context pages with replicated sliding-window or Mamba/GDN recurrent state pools, aliasing `DSpark` draft windows onto target backing pages when page sizes match, and sizing host-resident memory pools for hierarchical sparse attention (`HiSparse`) and layerwise `AscendStore` offloading.

Because page geometry, TP/DCP sharding rules, and host/device residency are captured in the cache plan, `KVConnector` integrations (Mooncake, HIXL, and `AscendStore`) can plan per-layer TP slicing, raw component-major page pulls, and sparse or layerwise offloading directly from `KVCacheConfig` metadata without hardcoding model shapes in the scheduler.

### 2.4 Static Graph Layer: Compilation-Free `ACLGraph` Replay

In May 2025, graph mode support for hardware plugins was still on the wish list, and early Ascend integrations relied on separate external graph toolchains (such as legacy TorchAir adapters) outside vLLM's runner lifecycle. Today, `vllm-ascend` converges on **compilation-free static graph capture and in-place task updates**:

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-aclgraph.html" title="vLLM Ascend BreakableACLGraphWrapper and UpdatableGraph replay" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 495px; border: 0; overflow: hidden;"></iframe>

*Figure 3. Compilation-free `BreakableACLGraphWrapper` captures NPU graph segments at runtime while `UpdatableGraph` refreshes attention parameters in place.*

- **Compilation-free `BreakableACLGraphWrapper`:** Subclassing upstream vLLM's [`BreakableCUDAGraphWrapper`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/compilation/breakable_aclgraph.py#L35-L97) inside [`ModelAclGraphManager`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/worker/v2/aclgraph_utils.py#L71-L94), `BreakableACLGraphWrapper` splits and captures static NPU execution segments dynamically at runtime around eager callbacks, avoiding model-compilation startup latency and trace fragility while optionally running CANN `super_kernel_optimize()` across captured segments. Recent frontier models (such as DeepSeek-V4, DeepSeek-V4.1-Flash, and GLM-5.3-Flash) run directly on `BreakableACLGraphWrapper` by default.
- **`ACLGraphWrapper` and in-place `UpdatableGraph` refresh:** Wiring [`ACLGraphWrapper`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/compilation/acl_graph.py#L65-L90) into `NPUPlatform.get_static_graph_wrapper_cls()` captures and replays static execution via `torch.npu.NPUGraph`, using [`UpdatableGraph`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/compilation/updatable_graph.py#L72-L84) (`torch.npu.graph_task_update_begin/end` on a dedicated update stream) to refresh full-graph attention task parameters in place without recapturing.

Alongside static graph replay, dynamic [asynchronous Expert Parallelism Load Balancer (EPLB)](https://vllm.ai/blog/2026-12-18-vllm-ascend-eplb) reuses upstream vLLM's `EPLBController` control plane and plugs in HIXL one-sided expert transfers plus in-place routing table updates with zero host synchronization stalls.

---

## 3. How vLLM Ascend Stays Lockstep with Upstream and What Comes Next

Building a fast-moving NPU plugin outside `vllm` core comes down to balancing **Day-0 delivery speed** with **long-term upstream convergence**. Three engineering practices define how `vllm-ascend` manages that balance today and where we are taking the architecture next.

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-ci-and-ecosystem.html" title="vLLM Ascend co-design lifecycle and dual-baseline CI" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 635px; border: 0; overflow: hidden;"></iframe>

*Figure 4. Select a stage to follow a temporary patch from Day 0 to retirement once the upstream hook reaches supported releases.*

### 3.1 Dual-Track Day-0 Bring-Up and Upstream Hook Co-Design

When frontier models introduce novel sparse attention mechanisms, host-memory lookup tables (such as Engram), or specialized speculative drafters (`MTP`, `DSpark`, or `DFlash`) before generic upstream hooks exist, `vllm-ascend` does not wait to ship. Instead, we run a deliberate two-stage loop:

- **Fast out-of-tree incubation:** `vllm-ascend` delivers Day-0 NPU optimizations immediately by registering lazy architecture overrides via `ModelRegistry.register_model` (`ascend_model`) and isolating any transitional runtime shims inside `vllm_ascend/patch/` with tracked upstream PR plans.
- **Graduating shared hooks into upstream vLLM:** Once an execution pattern stabilizes, `vllm-ascend` maintainers work with `#sig-extensible-hardware` to upstream a clean contract and retire the local shim. Hooks such as `register_oot`, `PluggableLayer`, `register_kv_cache_dtype`, and `KVCacheConfigBuilder` let backends reuse the same extension points for custom kernels, layers, and KV cache layouts. The `Triton Dispatcher` supports both Ascend sampling kernels and CPU launch-parameter tuning for `apply_grammar_bitmask`. At the scheduler level, `--scheduler-cls` lets users choose a custom scheduler explicitly. Two of the three committers listed for [vLLM's Plugin Interface](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/docs/governance/committers.md#L198-L200) are also [vLLM Ascend committers](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/docs/source/community/contributors.md#L3-L8).

### 3.2 Cross-Repository CI Guardrails

Keeping `vllm-ascend` reliable against daily upstream commits requires automated checks in both repositories:

- **Static interface analysis on upstream PRs:** On relevant vLLM pull requests, we use an `Ascend NPU Test` compatibility analyzer maintained in `vllm-ascend` (`tests/e2e/vllm_interface`). Rather than compiling custom C++ kernels or running full NPU model inference on every upstream PR, it performs fast static AST signature and override diffs against `vllm-ascend` to surface interface breaks during code review.
- **Dual-baseline CI:** In [`main2main` mode](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/workflows/pr_test.yaml#L22-L28), CI runs the full suite against both a pinned vLLM release and a verified upstream `main` commit. Separate PR checks can use [coverage data](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/workflows/scripts/selection_mode.py#L96-L112) to select affected tests.

Why test both baselines? When vLLM [packed new-request KV block IDs into `int32` arrays](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/sched/output.py#L101-L110), callers could still read `block_ids` through a compatibility property. [Ascend schedulers that construct requests](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/patch/platform/patch_balance_schedule.py#L971-L978) had to account for the new storage format.

### 3.3 Next Up: Data-Readiness Contracts in Model Runner V2

The **Model Runner** is one of the most heavily customized parts of `vllm-ascend`. As we deepen our **Model Runner V2 (MRV2)** integration, we are working to move past choosing between brittle positional callbacks (which drift whenever upstream reorders internal steps) and completely separate runner forks (which force manual feature porting).

On Ascend, we are pushing for **behavioral contracts defined around data readiness and synchronization timing**. During speculative decoding (such as MTP or DSpark), for instance, the NPU may reject draft tokens. Host code that only needs an optimistic sequence-length *upper bound* can continue immediately on the CPU without stalling the pipeline, while consumers that require *exact* post-rejection lengths read them in the updated batch order once NPU synchronization completes. Encoding those value and timing invariants in shared unit tests lets upstream evolve internal runner control flow without breaking `vllm-ascend`.

---

## 4. Getting Started and Joining the Community

Looking back at the four challenges from May 2025, we can now load the plugin across V1 processes, ship Day-0 frontier models out of tree via `ModelRegistry`, and reuse a single attention implementation across dozens of shared vision and audio model files. Operator, KV cache, and graph hooks let Ascend use fused CANN kernels, heterogeneous KV cache pools, and `ACLGraph` replay behind the familiar `vllm serve` command. Across releases, interface checks on upstream PRs and NPU tests against both a pinned vLLM release and a verified `main` commit help us catch regressions.

In Model Runner V2, we’re still working out how to express when each piece of data is ready. If your backend faces similar synchronization choices, we’d like to hear about them.

To try `vllm-ascend` or help shape vLLM's hardware plugin interfaces:

- **Installation, feature guides, and version matrix:** Visit the [vLLM Ascend documentation](https://docs.vllm.ai/projects/ascend/en/latest/)
- **Source code and issue tracker:** Check out [`vllm-project/vllm-ascend` on GitHub](https://github.com/vllm-project/vllm-ascend)
- **Plugin design and community channels:** Read the [vLLM Plugin System design docs](https://docs.vllm.ai/en/latest/design/plugin_system.html), and join us in `#sig-ascend` and `#sig-extensible-hardware` on the [vLLM Developer Slack](https://slack.vllm.ai).

## Acknowledgements

Thank you to the vLLM maintainers, the Plugin Interface subsystem committers, and contributors across `#sig-ascend` and `#sig-extensible-hardware`, including hardware backend collaborators across TPU, Gaudi, Spyre, Tenstorrent, ROCm, and CPU, for co-designing and hardening the plugin interfaces covered in this post.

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
