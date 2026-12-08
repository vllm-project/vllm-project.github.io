---
layout: post
date: 2026-12-07
title: "Refactoring MoE in vLLM: Making Kernels Easier to Integrate"
author: "Bill Nell"
summary: "How vLLM separates MoE routing, expert weights, communication, compute, and backend selection—and what that means for adding kernels, dispatchers, and quantization methods."
image: /assets/figures/2026-12-07-moe-refactoring/hero.png
tags:
  - engineering
---

A fast Mixture-of-Experts kernel is only one part of a working MoE
implementation. Before it can serve a model, tokens need to reach the right
experts, checkpoint weights need to match the kernel's layout, and the results
need to return to the right requests. Quantization, expert parallelism, shared
experts, and different routing algorithms all affect those steps.

The earlier `FusedMoE` layer was largely monolithic. One class managed expert
placement and weight loading, selected the quantization method, and ran
routing, dispatch, expert computation, and output reduction. To add or modify
a kernel, contributors had to trace its requirements through that shared
loading and forward code, including the branches for different quantization
schemes and parallel configurations. The [MoERunner extraction][runner-extraction]
moved forward execution into its own component.

The MoE refactor separates these implementations from layer execution, making
individual components easier to test, maintain and extend. Shared interfaces let
dispatchers and expert kernels work together when their contracts match. They
also let vLLM select a kernel automatically for a given model and deployment.

## Why MoE needs more than a kernel interface

At a high level, a routed MoE layer selects a small number of experts for each
token, runs their feed-forward networks, and combines their weighted outputs.
The number of experts selected per token is called *top-k*.
Under expert parallelism, those experts can live on different devices, so
dispatch and combine also move data between ranks.

![A token's activation reaches both routing and prepare. The router selects Expert A and Expert B, and finalization returns 0.75 times A's output plus 0.25 times B's output.](/assets/figures/2026-12-07-moe-refactoring/modular-flow.svg)

*Figure 1. The routed path for one token with two selected experts. The experts
run on separate GPUs, and finalization applies the routing weights.*

Each stage has multiple implementations. One communication backend might
produce a token-major tensor; another might group tokens into fixed-capacity
batches for each local expert. A compute kernel might expect quantized inputs,
or it might fuse input quantization into its own implementation. Different
kernels can require different weight packing even when they support the same
checkpoint quantization format.

## Separate the layer from the implementation

The model-facing entry point is `FusedMoEFactory()`. It assembles the MoE
components and returns a `MoERunner`, the module called by the model's forward
pass.

The runner coordinates the forward pass, including optional input and output
transforms, shared expert scheduling, and the required reductions.

- `FusedMoERouter` supplies expert IDs and routing weights for the modular
  path. A new routing policy can reuse the existing expert computation.
- `RoutedExperts` owns the expert parameters and their loading machinery,
  including sharding and expert placement. Its quantization method connects
  those parameters to the selected execution backend.
- `SharedExperts` wraps the shared-expert module supplied by the model and
  coordinates when it runs, including supported overlap with routed work.

During model initialization and loading, vLLM selects an implementation,
prepares its weights and quantization configuration, and constructs the
kernel. During inference, the runner executes with that prepared state.
See the [companion layer architecture document][layer-design].

## Make communication and compute separate components

`FusedMoEKernel` pairs an experts implementation with a prepare/finalize
adapter. Figure 1 shows the three stages of the modular path.

Preparation handles dispatch and, when appropriate, input quantization. It
also supplies any updated routing IDs, weights, and valid-token metadata for
the received layout. The experts run the feed-forward computation and produce
the layout that finalization needs to combine the results back into token
outputs.

The experts can apply output weights and sum top-k contributions, or delegate
that work to finalization. For models that request input-side weighting,
prepare applies the weights by default. An experts implementation can instead
apply them in its first matrix multiplication before the activation. Later
stages perform the remaining reduction with the weights already applied.

One prepare/finalize adapter can serve several compatible experts kernels,
and one experts kernel can work with multiple adapters. Local execution also
uses a prepare/finalize adapter.

With the opt-in expanded DeepEP v2 layout, dispatch groups and aligns rows
by expert within a two-dimensional `PaddedStandard` buffer. Supported
DeepGEMM kernels for FP8 or FP4 weights can read that buffer directly,
skipping separate input permutation and output unpermutation steps.
[Expanded DeepEP v2 support][expanded-layout]

### Kernels that route internally

vLLM calls these *monolithic* kernels. They typically receive router logits
(scores for the candidate experts) and select experts inside the kernel.
The refactored framework supports this path through `FusedMoEKernel`, which
pairs monolithic experts with a monolithic prepare/finalize adapter. This lets
these kernels use the same backend selection, weight loading, and layer
execution machinery.

## How oracles select and assemble kernels

Fused MoE uses separate *oracles* for weight and activation quantization
families such as FP8, NVFP4, and MXFP8. Unquantized execution has its own
oracle. Some integrations use their own helpers for selection and assembly.
For automatic selection, an oracle considers candidates in priority order.
Explicit choices go through the family's compatibility and fallback rules.

Oracles defer to the experts and dispatcher classes to determine whether a
pairing supports the device, the quantization scheme for weights and
activations, the activation function, the routing method, and the parallel
configuration. An individual kernel can also require an activation dtype
such as BF16 or restrict the hidden size. The experts' `is_supported_config()`
check returns a reason when it rejects a candidate.

The experts must accept the layout produced by the prepare/finalize adapter.

- `Standard` stores activations in token-major order.
- `PaddedStandard` uses token-major order with padding rows that experts ignore.
- `BatchedExperts` stores a separate batch per expert and tracks its valid row count.

The pairing also determines which component quantizes the inputs. The adapter
reports whether combine already reduced the routed outputs across ranks.
If communication runs asynchronously, the adapter provides callbacks that
tell the runner when the results are ready to use.

The quantization method connects the backend choice to the layer's
initialization and weight loading through four oracle operations.

1. Select a supported backend and experts class.
2. Convert loaded weights and scales into the backend's required format.
3. Construct the runtime quantization configuration where needed.
4. Assemble compatible prepare/finalize and experts components into a kernel.

The proposed `MoEKernelOracle` interface gives the oracle families a common
set of operations. vLLM is adopting it incrementally, with class-based
implementations and module-level entry points coexisting during the transition.
[Oracle unification RFC][oracle-rfc]

For implementation details and example pairings, see the
[modular kernel design][kernel-design] and
[capability tables][kernel-features].

## What adding a new implementation looks like

Suppose you are adding an FP8 experts kernel that uses an existing
quantization scheme and `Standard` token-major inputs.

The integration starts with an adapter under `fused_moe/experts/` implementing
`FusedMoEExpertsModular`. It declares its scratch-buffer requirements, writes
its computation into the supplied output buffer, and identifies who applies
routing weights and reduces the expert contributions. Its capability methods
describe the devices, quantization details, activations, layouts, and parallel
configurations it actually supports.

Next, connect it to the existing FP8 oracle. Add the class to the appropriate
backend's candidate mapping and make it reachable through automatic selection
or the applicable explicit choice. If it needs to repack weights or scales,
implement `prepare_fp8_weights()` on the experts class. The FP8 oracle calls
the hook on the selected class. Build the runtime quantization configuration
from the prepared tensors and pass any additional constructor arguments
through kernel assembly.

For a concrete reference, see how the FP8 oracle maps backend choices to
candidate experts classes and how DeepGEMM prepares its FP8 weights and scales.
[FP8 candidate mapping][fp8-candidate-mapping] ·
[`DeepGemmExperts.prepare_fp8_weights()`][deepgemm-prepare-fp8]

| Contribution | Main work | Integration that must accompany it |
| --- | --- | --- |
| New experts kernel | Compute adapter and capability declarations | Oracle selection, weight conversion, and kernel construction |
| New dispatch/combine backend | Communication manager and adapter under `fused_moe/prepare_finalize/` | Backend configuration, communicator construction, activation-format prediction, and the adapter factory |
| New quantization method | Parameter creation, loading metadata, post-load processing, and execution | Quantization-config selection for `RoutedExperts` and calls to the family's assembly path |
| New oracle or selection policy | Candidate mapping, priorities, conversion, and construction policy | Calls from the quantization method during initialization and loading |

Kernel selection consults the dispatcher's predicted activation format before
constructing the prepare/finalize adapter. The prediction must match what the
adapter produces.

The quantization method implements each execution mode it supports and
forwards the prepared weights and routing inputs to `moe_kernel`.

The [contribution guide][contributing] follows each of these paths through the
relevant factories, configuration, and loading hooks.

## A clearer path from kernel to serving

For a new kernel or communication backend, start with the closest existing
adapter. Declare the layouts and quantization schemes your implementation
supports and connect it to production selection.

[runner-extraction]: https://github.com/vllm-project/vllm/pull/32344
[layer-design]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/design/fused_moe_design.md
[kernel-design]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/design/fused_moe_modular_kernel.md
[kernel-features]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/design/moe_kernel_features.md
[contributing]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/contributing/fused_moe.md
[fp8-candidate-mapping]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/vllm/model_executor/layers/fused_moe/oracle/fp8.py#L154
[deepgemm-prepare-fp8]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py#L149
[expanded-layout]: https://github.com/vllm-project/vllm/pull/68224
[oracle-rfc]: https://github.com/vllm-project/vllm/issues/37753
