---
layout: post
title: "From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution"
author: "The Ascend Team on vLLM"
summary: "Two years after vLLM's hardware plugin RFC, here is how vLLM Ascend evolved across multi-process hooks, CustomOp and PluggableLayer dispatch, FX graph fusion, ACLGraph, and cross-repo CI."
image: /assets/figures/ascend-hardware-plugin/hero.png
social_image: /assets/figures/ascend-hardware-plugin/hero.png
tags:
  - hardware
  - ecosystem
  - vllm-ascend
---

Two years ago, when we co-authored [vLLM's original hardware plugin RFC](https://github.com/vllm-project/vllm/issues/11162) and launched [**vLLM Ascend**](https://github.com/vllm-project/vllm-ascend) (`vllm-ascend`), our goal was straightforward: run Ascend NPUs natively on vLLM without maintaining a lagging fork or scattering `if/else` device branches across `vllm` core. By the time we published [our May 2025 progress report](https://vllm.ai/blog/2025-05-12-hardware-plugin), `vllm-ascend` had proven that an out-of-tree Python package could boot cleanly by implementing `Platform`, `Worker`, `ModelRunner`, `AttentionBackend`, and `Communicator`—the same out-of-tree plugin model that now underpins TPU, Gaudi, Spyre, and Tenstorrent backends across the community.

At the end of that May 2025 post, we listed four open challenges for `vllm-ascend`'s next phase:

1. Full V1 engine and multimodal (VLM) maturity;
2. Deeper plugin hooks for custom operators, schedulers, and graph mode;
3. Native hardware performance without sacrificing the standard vLLM experience;
4. Long-term stability across fast-moving upstream releases.

Running vLLM on 310P, Atlas A2, Atlas A3, and A5 taught us how much the placement of a hook matters. A well-placed hook lets the NPU backend fuse operations while the model definition stays in upstream vLLM.

---

## 1. What the Plugin Model Delivers for Ascend Users

Upstream vLLM owns the API server, request scheduler, KV cache manager, and standard model definitions, while Ascend-specific runtime management, fused kernels, compiler passes, and collective communication live in `vllm-ascend` and load dynamically at startup. In day-to-day serving, that split pays off in three ways.

### 1.1 The Standard vLLM Experience with Zero Extra Learning Curve

Start from a prebuilt `vllm-ascend` container image (which bundles validated CANN, TorchNPU, `vllm`, and `vllm-ascend` versions—see the [Quick Start](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) and [Installation Guide](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html) for matched versions and manual setup). Once installed, vLLM discovers the Ascend backend automatically via Python `entry_points`, so CLI flags, OpenAI-compatible endpoints, tensor parallelism (TP), expert parallelism (EP), prefix caching, chunked prefill, and structured outputs work just as they do on GPUs:

```bash
# Inside the prebuilt vLLM Ascend container (e.g. quay.io/ascend/vllm-ascend:v0.30.0.post2):
vllm serve Qwen/Qwen3.6-35B-A3B \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 32768
```

### 1.2 Day-0 Model Support with Native NPU Performance

We can optimize execution on Ascend while keeping model definitions upstream. Through vLLM's hooks, `vllm-ascend` plugs in CANN / `aclnn` fused kernels, Cube-friendly fractal weight layouts (such as `FRACTAL_NZ` for W8A8, W4A8, and W4A4 quantization), FX graph fusion passes, and `ACLGraph` static graph replay. A new sparse attention mechanism, memory table, or speculative draft architecture may also need a targeted model or operator extension.

### 1.3 Predictable Upgrades Without Lagging Vendor Forks

Instead of stranding users on a fork months behind upstream, automated upstream interface analysis and dual-baseline (`main2main`) NPU CI keep `vllm-ascend` aligned with vLLM's release cadence. Each release ships with a verified compatibility matrix across `vllm`, `vllm-ascend`, CANN, and PyTorch.

---

## 2. Inside the Architecture: How vLLM Ascend Plugs In Across Three Layers

Swapping whole subsystems like `Worker` or `AttentionBackend` got `vllm-ascend` out of tree in 2025, but production optimization quickly exposed a gap: if accelerating one operator forces a plugin to copy an entire model file or fork a runner, maintenance debt comes right back.

Working with the vLLM community, `vllm-ascend` helped push extension points much deeper into the stack—covering multi-process lifecycle hooks, individual operators, composite model layers, standalone Triton kernels, and compiler graph passes.

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-plugin-architecture.html" title="vLLM Ascend full-stack plugin architecture" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 780px; border: 0; overflow: hidden;"></iframe>

*Figure 1. Select a layer to see which parts of startup, model execution, and graph replay the plugin takes over.*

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

- **CLI quantization, KV dtypes, and structured configuration:** Before argument parsing finishes, `NPUPlatform.pre_register_and_update()` dynamically injects Ascend quantization backends (such as `--quantization ascend` via ModelSlim) and low-bit KV-cache dtype handlers (`int8` and `mxfp8`). Once parsed, `check_and_update_config()` validates structured `--additional-config` options into `AscendConfig` and binds the worker, scheduler (`--scheduler-cls` when needed), and compiler backend.
- **Worker, Model Runner V2, and `HardwareProfile`:** `NPUWorker` manages NPU memory pools and uses Ascend's `NPUModelRunner` for the **Model Runner V2** execution path. Inside the plugin, a semantic **`HardwareProfile`** layer replaces scattered chip-name checks with capability queries (`HardwareCapability`), allowing a single codebase to span Triton-free `310P` cards, `A2` and `A3` clusters, and `A5` hardware.
- **Scale-out parallelism and disaggregated serving:** An **HCCL**-backed device communicator supports TP, DP, PP, EP—including 64-NPU Wide-EP deployments such as [DeepSeek-V4.1-Flash on Atlas 950 SuperPoD](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash)—as well as Prefill / Decode Context Parallelism (PCP / DCP) for long contexts, while `KVConnector` integrations with Mooncake and HIXL power cross-node Prefill-Decode (PD) disaggregation.

### 2.2 Model & Operator Layer: Scoped Hooks and Governed Day-0 Patches

When a frontier model launches on Day 0, upstream vLLM does not always have an extension hook at every new boundary yet. Rather than letting ad-hoc monkey-patches sprawl across the codebase, `vllm-ascend` pairs **scoped upstream compute hooks** with a **strictly governed transitional `patch/` lifecycle**.

We group temporary patches in `vllm_ascend/patch/` by when they load. Platform patches can wrap [`EngineCore` startup](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/patch/platform/patch_engine_core.py#L56-L65) and [replace the default scheduler](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/patch/platform/patch_balance_schedule.py#L1141-L1146) when no scheduler class is specified. Worker patches load during worker initialization. Our [review checklist](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/.github/agent-review/L2/patch/checklist.md#L10-L38) asks authors to document the target, rationale and retirement plan, track removal in an issue and link any related upstream PR.

`NPUPlatform.get_attn_backend_cls()` selects an attention backend. For MoE, [`NPUPlatform.get_moe_backends()`](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/vllm_ascend/platform.py#L218-L223) returns a map of backend names to candidate implementations. [vLLM's MoE oracle](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/layers/fused_moe/oracle/base.py#L113-L147) checks the configuration and selects a compatible backend. When backend selection alone is insufficient, we use three finer-grained hooks. Our rule is to **intercept at the narrowest boundary where all inputs required for hardware fusion are still available together.**

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-compute-hooks.html" title="vLLM Ascend scoped compute hooks" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 495px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Switch tabs to compare a layer replacement, a single-operator swap, and a Triton kernel override.*

#### 2.2.1 Operator Replacement (`@CustomOp.register_oot`)

Early `CustomOp` dispatch only let backends override `forward`. On Ascend, RoPE requires extra buffers during `__init__`, while quantized Linear and MoE layers need post-load weight hooks to repack tensors into Cube-friendly `FRACTAL_NZ` layouts bound to custom `csrc/` `torch.ops._C_ascend` (`aclnn`) kernels.

With `@CustomOp.register_oot`, vLLM swaps in the registered Ascend subclass **at construction time**. In `vllm-ascend`, a central `REGISTERED_ASCEND_OPS` table maps **over 30 core building blocks**—covering both single operators and `PluggableLayer` composite blocks—and routes to `_310p` compatibility implementations when `HardwareProfile` requires it:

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

Outside `nn.Module` trees, sampling (`gumbel_sample`) and structured-output grammar masking (`apply_grammar_bitmask`) call `@triton.jit` kernels directly from worker loops. Because Python's `from module import func` binds a local reference in every importing file, replacing `gumbel_sample` used to require patching five different upstream modules—and a sixth import added upstream could silently bypass the NPU implementation.

vLLM's **Triton Dispatcher** (`NPUPlatform.register_triton_kernel_overrides`) solves this by matching kernel objects by identity across loaded modules and JIT warmup caches, rebinding all references from a single declarative table while also supporting in-place launch parameter overrides (such as `BLOCK_SIZE` tuning).

| Extension Hook | Interception Scope | Representative Ascend Workloads |
| :--- | :--- | :--- |
| **`get_attn_backend_cls`** / **`get_moe_backends`** | Attention backend selection and MoE backend registration | CANN FlashAttention, PagedAttention, paged MLA, and Ascend MoE backends |
| **`CustomOp.register_oot`** | Construction-time single-op swap, state init, and `FRACTAL_NZ` weight repacking | RoPE, RMSNorm, quantized Linear, `MMEncoderAttention` (shared by dozens of vision and audio model files) |
| **`PluggableLayer`** | Multi-operator composite fusion preserving unsplit tensors across submodules | DeepSeek / Kimi MLA wrappers (`npu_kv_rmsnorm_rope_cache`), `MoERunner`, `GatedDeltaNetAttention` |
| **`Triton Dispatcher`** | Identity-based override or launch tuning for `@triton.jit` kernels outside `nn.Module` | Sampling (`gumbel_sample`), structured-output bitmasking (`apply_grammar_bitmask`) |

### 2.3 Compilation & Static Graph Layer: FX Graph Fusion and `ACLGraph`

In May 2025, graph mode support for hardware plugins was still on the wish list, and early Ascend integrations relied on separate external graph toolchains (such as legacy TorchAir adapters) outside vLLM's graph pipeline. Today, `vllm-ascend` integrates across **compile-time FX optimization** and **compilation-free static graph replay**:

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-compile-aclgraph.html" title="vLLM Ascend FX graph fusion and ACLGraph" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 495px; border: 0; overflow: hidden;"></iframe>

*Figure 3. FX passes fuse adjacent operators at compile time. ACLGraph replay reduces CPU launches at runtime.*

- **Compile-time FX fusion passes (`GraphFusionPassManager` + `npugraph_ex`):** With `use_inductor=False`, `NPUPlatform.get_pass_manager_cls()` runs capability-gated FX pattern passes (`VllmInductorPass` subclasses such as `AddRMSNormQuantFusionPass` and `QKNormRopeFusionPass`) via Ascend's custom compiler interface to fuse adjacent residual, norm, RoPE, and quantization ops ahead of graph capture.
- **Runtime `ACLGraph`, `BreakableACLGraphWrapper`, and `UpdatableGraph`:** Wiring `ACLGraphWrapper` into `NPUPlatform.get_static_graph_wrapper_cls()` captures and replays static execution via `torch.npu.NPUGraph`, using `UpdatableGraph` (`torch.npu.graph_task_update_begin/end` on a dedicated update stream) to refresh attention task parameters in place without recapturing full graphs. As `vllm-ascend` phases out the `torch.compile` model-compilation path, newer frontier models (such as `DeepSeek-V4`, `DeepSeek-V4.1-Flash`, and `GLM-5.3-Flash`) already run directly on compilation-free **`BreakableACLGraphWrapper`** by default.

All custom C++ / `aclnn` operators register PyTorch meta functions for zero-break tracing, while dynamic [asynchronous Expert Parallelism Load Balancer (EPLB)](https://vllm.ai/blog/2026-12-18-vllm-ascend-eplb) reuses upstream vLLM's `EPLBController` control plane and plugs in HIXL one-sided expert transfers plus in-place routing table updates with zero host synchronization stalls.

---

## 3. How vLLM Ascend Stays Lockstep with Upstream—and What Comes Next

Building a fast-moving NPU plugin outside `vllm` core comes down to balancing **Day-0 delivery speed** with **long-term upstream convergence**. Three engineering practices define how `vllm-ascend` manages that balance today and where we are taking the architecture next.

<iframe class="vllm-embed" src="/assets/interactive_pages/ascend-ci-and-ecosystem.html" title="vLLM Ascend co-design lifecycle and dual-baseline CI" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 635px; border: 0; overflow: hidden;"></iframe>

*Figure 4. Select a stage to follow a temporary patch from Day 0 to retirement once the upstream hook reaches supported releases.*

### 3.1 Dual-Track Day-0 Bring-Up and Upstream Hook Co-Design

When frontier models introduce novel sparse attention mechanisms, host-memory lookup tables (such as Engram), or specialized speculative drafters (`MTP`, `DSpark`, or `DFlash`) before generic upstream hooks exist, `vllm-ascend` does not wait to ship. Instead, we run a deliberate two-stage loop:

- **Fast out-of-tree incubation:** `vllm-ascend` delivers Day-0 NPU optimizations immediately by registering lazy architecture overrides via `ModelRegistry.register_model` (`ascend_model`) and isolating any transitional runtime shims inside `vllm_ascend/patch/` with tracked upstream PR plans.
- **Graduating shared hooks into upstream vLLM:** Once an execution pattern stabilizes, `vllm-ascend` maintainers work with `#sig-extensible-hardware` to upstream a clean contract and retire the local shim. Hooks such as `register_oot` and `PluggableLayer` let backends reuse the same extension points for different kernels and layers. The `Triton Dispatcher` supports both Ascend sampling kernels and CPU launch-parameter tuning for `apply_grammar_bitmask`. At the scheduler level, `--scheduler-cls` lets users choose a custom scheduler explicitly. Two of the three committers listed for [vLLM's Plugin Interface](https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/docs/governance/committers.md#L198-L200) are also [vLLM Ascend committers](https://github.com/vllm-project/vllm-ascend/blob/cf929ec9bcb1c03ea591e1459c8c8ad00d8cb26a/docs/source/community/contributors.md#L3-L8).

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

Looking back at the four challenges from May 2025, we can now load the plugin across V1 processes and reuse a single attention implementation across dozens of vision and audio model files. Operator and graph hooks let Ascend use fused CANN kernels and `ACLGraph` replay behind the familiar `vllm serve` command. Across releases, interface checks on upstream PRs and NPU tests against both a pinned vLLM release and a verified `main` commit help us catch regressions.

In Model Runner V2, we’re still working out how to express when each piece of data is ready. If your backend faces similar synchronization choices, we’d like to hear about them.

To try `vllm-ascend` or help shape vLLM's hardware plugin interfaces:

- **Installation, feature guides, and version matrix:** Visit the [vLLM Ascend documentation](https://docs.vllm.ai/projects/ascend/en/latest/)
- **Source code and issue tracker:** Check out [`vllm-project/vllm-ascend` on GitHub](https://github.com/vllm-project/vllm-ascend)
- **Plugin design and community channels:** Read the [vLLM Plugin System design docs](https://docs.vllm.ai/en/latest/design/plugin_system.html), and join us in `#sig-ascend` and `#sig-extensible-hardware` on the [vLLM Developer Slack](https://slack.vllm.ai).

## Acknowledgements

Thank you to the vLLM maintainers, the Plugin Interface subsystem committers, and contributors across `#sig-ascend` and `#sig-extensible-hardware`—including hardware backend collaborators across TPU, Gaudi, Spyre, Tenstorrent, ROCm, and CPU—for co-designing and hardening the plugin interfaces covered in this post.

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
