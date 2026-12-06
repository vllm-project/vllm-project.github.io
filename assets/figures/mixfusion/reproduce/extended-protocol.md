# Additional experiment protocol, fixed before execution (2026-12-07)

Source f56cd71, the same checkpoint and isolated runtime as earlier experiments.
All results are supplemental; do not replace failed cases or select the fastest run.

1. Quality: 8 prompts, two seed bases (6821, 7901), two four-image layouts
   (mixed grids and four 768-square images): 32 images per execution mode.
   Compare dense grouped batching, dense singletons, and MixFusion from cloned
   encoded states for 20 steps, CFG=4, eager BF16, FlashAttention, TP1.
   Retain the historical 25 dB PSNR gate. Report distribution and paired
   failures, not a new pass threshold. Gaussian-window SSIM (11 pixels,
   sigma=1.5, K1=.01, K2=.03, valid windows, RGB channel mean) is descriptive.
2. Numerical localization: original four homogeneous inputs, same first-step
   latents. Compare all 60 block inputs/outputs and first-block submodules.
   Repeat with joint QK/RoPE fusion disabled in both paths. A teacher-forced
   packed forward replaces each block's image/text inputs with that dense
   block's inputs, preserving packed metadata. This isolates local differences
   from accumulation; it is not a supported runtime mode or quality fix.
   Follow-up specified after localization, before replay: capture first-block
   post-normalization/RoPE Q/K/V; compare valid-token tensors in both paths.
   Feed identical canonical Q/K/V to dense and varlen FlashAttention and an
   FP32 math-SDPA reference. This diagnoses that boundary, not final image
   quality, and does not select a replacement image acceptance gate.
3. Compilation: use the production regional-compilation helper with dynamic
   shapes and Inductor. Record warmup/setup, graph/recompile counters, output
   error, and synchronized steady-state samples separately from eager. Verify
   actual compiler activity and report graph breaks or failure. CUDA graphs
   require pipeline support; test the configured path without claiming a
   generic graph-capture surrogate is the production implementation.
4. Changing batches: measure actual plan builds/hits and host time while
   replacing same-shape requests, changing real text lengths, adding/removing
   requests, and returning to prior layouts. Separate synchronized plan CPU
   cost from unsynchronized waiting. These controlled probes do not establish
   a production cache-hit rate.
5. Serving: inspect the actual HTTP path and run matched-cap controlled
   requests if this pinned runtime supports it. Record per-request resolution,
   steps, queue/stage timing and failures. Report finite-workload tails as
   such; do not use a tiny P99 sample to establish a general latency claim.
   Fixed replay: 32 requests (5 at 512²/20 steps, 10 at 768²/20, 14 at
   1024²/25, 3 at 1536²/35), shuffled with seed 42; request seeds 6711+i.
   One GPU, cap=4 and client concurrency=4 in both modes. Two rounds reverse
   mode order, restarting the server before every leg; exclude four two-step
   warmups. Enable the same pipeline stage profiler on both legs and request
   detailed response metrics. E2E starts after the client semaphore is acquired;
   record the excluded client wait separately. This differs from the historical
   TP2/TP4 cap=8 A100 experiment and cannot establish its P99 cause.

   Supplemental trace, specified before its launch: 12 requests (three per
   resolution, the same steps), concurrency/cap 4, dense then MixFusion, each
   with a fresh server and four excluded warmups. An opt-in import observer
   records scheduler admissions/steps and plan identity. This instrumented
   run is separate from the throughput replay. HTTP IDs identify measured
   requests; exclude model initialization and warmup from trace summaries.

   Follow-up specified after inspecting profiler semantics, before execution:
   repeat the exact 32-request, two-round workload with the pipeline profiler
   disabled. Its wrappers synchronize the device at module boundaries, so
   equal instrumentation alone does not establish unprofiled performance.
   Report both datasets separately, including mode order and all failures.

No source or shared-runtime changes are part of these measurements. Any
experimental intervention must be scoped to the harness, reported explicitly,
and restored before subsequent default measurements.
