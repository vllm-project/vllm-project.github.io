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

For a contributor adding a kernel, the challenge is knowing how much of that
machinery needs to change. For a maintainer, it is knowing which combinations
are valid—and why.

The MoE refactor keeps these implementations separate from layer execution.
Shared interfaces let dispatchers and expert kernels work together when
their contracts match. They also let vLLM select a kernel automatically for
a given model and deployment.

## Why MoE needs more than a kernel interface

At a high level, a routed MoE layer selects a small number of experts for each
token, runs their feed-forward networks, and combines their weighted outputs.
Under expert parallelism, those experts can live on different devices, so
dispatch and combine also move data between ranks.

Each stage has multiple implementations. One communication backend might
produce a token-major tensor; another might group tokens into fixed-capacity
batches for each local expert. A compute kernel might expect quantized inputs,
or it might fuse input quantization into its own implementation. Different
kernels can require different weight packing even when they support the same
checkpoint quantization format.

Treating each combination as a separate end-to-end implementation duplicates
integration work. Treating all implementations as interchangeable hides
important correctness constraints. The useful boundary is between components
that can be developed separately, with explicit rules governing how they fit
together.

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
adapter. The modular path has three stages.

![Modular MoE execution: the router supplies expert IDs and weights, then prepare, experts, and finalize cooperate inside FusedMoEKernel.](/assets/figures/2026-12-07-moe-refactoring/modular-flow.svg)

*Figure 1. The modular execution path. Each box shows which component owns the
work. A component can fuse several operations into one GPU kernel.*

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

With the opt-in expanded DeepEP v2 layout, supported DeepGEMM kernels for FP8
or FP4 weights can consume rows that dispatch already grouped and aligned by
expert. That path skips separate input permutation and output unpermutation
steps. [Expanded DeepEP v2 support][expanded-layout]

### Leave room for monolithic implementations

Monolithic experts usually receive router logits and select experts
internally. `FusedMoEKernel` pairs them with a monolithic prepare/finalize
adapter. If both components support precomputed routing, the runner can route
externally in supported data-parallel padding cases so padding rows reach no
expert.

## Compatibility means more than matching tensor shapes

`Standard` and `PaddedStandard` both use token-major tensors. A
`PaddedStandard` adapter can return a buffer sized to an upper bound, with
`-1` in every top-k ID slot of each inactive row. The activations in those
rows may be uninitialized, so experts must ignore the rows completely.
An experts kernel that declares `PaddedStandard` can also process
`Standard` input.

`BatchedExperts` groups tokens into a buffer with capacity for each expert.
The experts implementation uses the accompanying valid-token counts to
identify the active rows.

Quantization has an ownership contract too. An experts implementation can
request unquantized inputs because it performs input quantization itself.
The prepare/finalize adapter must support deferring that work.

- **Cross-rank reduction.** The adapter's `output_is_reduced()` contract
  tells the runner whether combine has already done the reduction it would
  otherwise perform with a tensor-parallel all-reduce. The runner uses that
  information when reducing routed and shared expert outputs. It manages
  prefill context-parallel all-gather and reduce-scatter separately when the
  deployment uses runner-owned collectives.
- **Asynchronous completion.** Async prepare and finalize return a receiver
  and, where needed, a separate completion hook. The runner and kernel can
  schedule that work to overlap communication and computation, including with
  Dual Batch Overlap where supported.

Experts declare support for device capabilities, quantization schemes,
activation formats, routing, and parallel configurations. The shared
`is_supported_config()` checker combines these constraints and returns a
rejection reason when a candidate does not fit. For implementation details
and example pairings, see the [modular kernel design][kernel-design] and
[capability tables][kernel-features].

## Oracles connect selection to usable weights

Many quantization integrations use an *oracle* to select and assemble kernels
for a quantization family. Some integrations carry out those steps in their
own helpers.

Automatic selection uses declared capabilities to choose among prioritized
candidates for the model, hardware, and deployment configuration. Explicit
backend choices also go through compatibility checks under the family's
mapping and fallback rules.

The selected experts need weights in their expected representation and a
matching runtime quantization configuration. The oracle interface connects
four tasks.

1. Select a supported backend and experts class.
2. Convert loaded weights and scales into the backend's required format.
3. Construct the runtime quantization configuration where needed.
4. Assemble compatible prepare/finalize and experts components into a kernel.

The quantization method connects these tasks to the layer's loading lifecycle
and execution entry points. It calls weight conversion before constructing the
kernel.

vLLM is adopting the shared `MoEKernelOracle` class incrementally. Class-based
helpers and module-level entry points coexist during the migration.
[Oracle unification RFC][oracle-rfc]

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

Check backend selection, numerical correctness, and execution with weights
loaded through the real layer path. Register the class separately in the
modular-kernel test harness to exercise its supported combinations.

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
relevant factories, configuration, loading hooks, and tests.

## Test the boundaries as well as the kernel

Selection tests check priorities, explicit choices, and rejection reasons.
Numerical tests compare experts and dispatchers against a reference. Layer
and model tests exercise real checkpoint loading, conversion, routing, and
execution.

Check which combinations actually run. The modular test harness filters by
the registered layout and quantization metadata. For example, registering a
padding-aware kernel as `Standard` filters out `PaddedStandard` pairs. Use
targeted tests for combinations the harness cannot cover. In distributed
tests, include empty ranks, uneven expert assignments, padding, capacity
limits, and nontrivial expert mappings.

Exercise optional features when the integration claims support for them.
For Expert Parallel Load Balancing (EPLB), check that weights and scales
remain valid after expert redistribution. Cover LoRA, Transformers-backed
models, shared-expert overlap, and CUDA graphs with the corresponding tests.

Before changing automatic backend priorities, measure performance on
representative hardware, shapes, quantization schemes, and communication
topologies.

## A clearer path from kernel to serving

For a new kernel or communication backend, start with the closest existing
adapter. Identify the layout and quantization contracts your implementation
needs, connect its production selection path, and validate it with the
dispatcher, weights, and deployment it will use.

[layer-design]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/design/fused_moe_design.md
[kernel-design]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/design/fused_moe_modular_kernel.md
[kernel-features]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/design/moe_kernel_features.md
[contributing]: https://github.com/vllm-project/vllm/blob/16a7c9deaa3eb3d664122d08bf786ec8eae64c9f/docs/contributing/fused_moe.md
[expanded-layout]: https://github.com/vllm-project/vllm/pull/68224
[oracle-rfc]: https://github.com/vllm-project/vllm/issues/37753
