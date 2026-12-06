# MixFusion article validation

Source snapshot: `vllm-project/vllm-omni@f56cd7103dfbded4c39e1ffb5404b484fed376fa`.
Run from that checkout, with it first on `PYTHONPATH`. These scripts are
article experiments, not a substitute for the project's test suite.

## Layout and admission

```bash
PYTHONPATH=. python layout_probe.py --output layout-results.json
```

This imports the production execution-plan, chunked-adapter, admission and
packed-attention modules. A CPU float64 SDPA reference stands in for the
attention backend, so it does not validate FlashAttention or model quality.
It checks conditioned normalization, attention pack/restore on 20 seeds,
sample isolation under perturbation, zero-filled text padding, structural
plan reuse, and admission against an independent divisor-search oracle.
Cross-sample attention and chunk-local attention are deliberately incorrect
negative controls, not performance baselines.

The operation-count table assumes 128 valid text tokens per image. Image
positions are `sum(n_i)` versus `B * max(n_i)`; joint query–key pairs are
`sum((n_i + 128)**2)` versus `B * (max(n_i) + 128)**2`. These are analytical
counts, not kernel FLOP measurements or speedup predictions.

## Paired pretrained model experiment

Run through the available GPU reservation system, with one exclusive GPU:

```bash
PYTHONPATH=. python model_probe.py \
  --model /path/to/local/Qwen-Image \
  --output model-output --steps 20 --repeats 6
```

Both modes use the same loaded weights, eager BF16, FlashAttention, TP=1,
sequential true CFG=4, prompts, and four-image cap. Prompt encoding and noise
initialization happen once; complete request states are cloned for paired
trajectories. Initial latent hashes are recorded. Each clone has its own
scheduler. The first noise-prediction comparison has identical inputs;
later comparisons include accumulated trajectory differences.

The dense control groups all compatible images by their original height and
width. The mixed case has four distinct grids: 512x512, 1024x768, 768x1024,
1024x1024. The homogeneous control has four 768x768 images in one dense batch.
There is no host request scheduler or HTTP server in this experiment, so it
measures denoise-step execution, not serving throughput or request latency.

After two warmup forwards per mode, six measurements alternate execution
order. Synchronized wall time includes `InputBatch` construction, driver
validation, and both CFG forwards. It excludes encoding, scheduler updates,
VAE decoding and queueing. The reported peak is PyTorch peak allocated GPU
memory, including resident model weights; it is not total device memory or
an isolated workspace requirement. A separate diagnostic forward collects
inclusive profiler ranges, which can nest and must not be added together.

Image PSNR uses float32 decoded RGB mapped to [0,1] and clamped, before PNG
quantization. The historical 25 dB gate is reported for comparison; four
prompts and one seed per prompt cannot establish general image-quality
acceptance. Paired PNGs and final latent tensors are saved for inspection.

## Upstream regression suite

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/diffusion/mixfusion \
  tests/diffusion/sched/test_mixfusion_shape_relaxation.py \
  tests/diffusion/test_diffusion_scheduler.py \
  tests/diffusion/hooks/test_mixfusion_hooks.py \
  tests/diffusion/models/qwen_image/test_mixfusion.py \
  tests/diffusion/attention/test_varlen_flat_attn.py \
  --run-level=core_model -m 'core_model and cpu'
```

Only completed runs with a captured exit status are evidence. The article
separately identifies PR-reported serving experiments at older snapshots.

## Completed runs, 2026-12-06

- The upstream command above passed 286 tests (37 warnings, no skips).
- [layout-results.json](layout-results.json): 12,288 admission oracle cases;
  20 attention seeds; maximum float64 attention error 6.67e-16.
- [model-results-v2.json](model-results-v2.json): complete default paired run,
  including raw timings, profiler ranges, latent hashes, and 20-step errors.
  Four mixed-resolution images met the historical 25 dB gate; only two of
  four homogeneous images did. Process exit 0 means the experiment completed,
  not that all image-quality gates passed.
- [chunk-results.json](chunk-results.json): forced 256/512/1024-token exact
  divisors with 40/20/10 rows. Identical outputs on the fixed synthetic input;
  median times 327.46/326.28/327.43 ms. This does not benchmark an optimized
  flat implementation or prove GCD is a fastest-kernel policy.
- [precision-qk.json](precision-qk.json) and
  [precision-serial.json](precision-serial.json): controlled diagnostics for
  the homogeneous quality failures. Neither clears all four image gates.

The runtime was Python 3.12.13, PyTorch 2.14.0+cu130, vLLM 0.33.0,
Diffusers 0.40.0, Transformers 5.19.0, FlashInfer 0.7.2.post1 and cuDNN 9.24.
The CUDA runtime reports `NVIDIA L20X`, capability 9.0 and 150121283584 bytes
of memory. NVML reports driver 570.133.20. These are the observed identifiers;
the results are not relabeled as the PR's older H200 measurements.

An initial attempt with the existing vLLM 0.34 environment failed to import
the snapshot. vLLM 0.33, Diffusers 0.40 and matching FlashInfer were installed
in an isolated dependency directory, reusing PyTorch 2.14. A first model run
completed mixed denoising but failed VAE decode with
`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`. The complete v2 run put the matching
cuDNN library directory first on `LD_LIBRARY_PATH`; the failed attempt is not
used in the article's tables. The implementation source was unchanged.

The source ZIP SHA256 is
`cad93bef019488b65e5e8ab3fe9170e42e44535386b314da8c3d798c9dfb97e1`.

The 27 model-component files used for execution (weights, component configs,
tokenizer and scheduler) match the content-addressed files in
`Qwen/Qwen-Image@75e0b4be04f60ec59a75f475837eced720f823b6`.
See [checkpoint-provenance.json](checkpoint-provenance.json) and
[checkpoint-sha256.txt](checkpoint-sha256.txt). Verify a local copy by running
`sha256sum -c checkpoint-sha256.txt` from the model directory.

Reproduce the additional diagnostics with the same model and runtime:

```bash
PYTHONPATH=. python chunk_probe.py --model /path/to/Qwen-Image --output chunk-results.json
PYTHONPATH=. python model_probe.py --model /path/to/Qwen-Image --output precision-qk \
  --scenario homogeneous --disable-joint-qk-fusion --skip-profile --repeats 2
PYTHONPATH=. python model_probe.py --model /path/to/Qwen-Image --output precision-serial \
  --scenario homogeneous --dense-singletons --skip-profile --repeats 2
```

The QK/RoPE diagnostic forwards `qk_norm_rope_table=None` at each attention
module, choosing the existing per-stream route. It changes no weights or
sample boundaries. It is a test intervention, not a public runtime option.

## Review controls: batch sensitivity, attention, and plan reuse

```bash
PYTHONPATH=. python model_probe.py --model /path/to/Qwen-Image \
  --output review-controls --steps 20 --repeats 6 --review-controls
```

This supplemental experiment uses the same source, checkpoint and runtime.
Its timings and profiles are a separate run; they do not replace the original
performance table. After warmup, both workloads receive the same profiler
boundaries. `attention_boundary` wraps the outer `Attention.forward` only,
excluding recursive backend entry; it includes packing/restoration in the
packed mode. `joint_attention_module` wraps the full Qwen-Image attention
module in both modes, including projections and QK/RoPE work. All profiler
times are inclusive, potentially nested, and affected by instrumentation.
No sum of these ranges is an uninstrumented wall-time decomposition.

The plan audit compares the returned plan's identity with the cached plan,
and instruments `_build_plan` separately during profiling. Three paired
probes alternate ordinary execution and a diagnostic synchronization just
before `pack_inputs`. The latter reports the wait separately from the
subsequent host duration. It changes execution timing and is not an
optimization or a performance benchmark. The source computes
`mask.sum(dim=1).tolist()` before checking the key even on cache hits, so
that range can wait for queued GPU work rather than spend its duration
constructing layout metadata.

For four 768² images, five independent cloned state/scheduler sets run for
20 steps: dense batch-4, a second dense batch-4 trajectory, four dense
singletons, MixFusion, and a second MixFusion trajectory. Execution order
reverses on alternating steps. Repeats are within one loaded process, not
independent process restarts. All five arms share initial-latent hashes.
The JSON records each step's prediction/latent errors, final float RGB PSNR,
and plan hits. A null PSNR paired with `exactly_equal: true` means infinite
PSNR from zero MSE. The historical 25 dB gate is unchanged. First-step error
relative to the dense batch-size control is descriptive, not a new quality
threshold; no SSIM/LPIPS acceptance threshold is selected from these images.

The first supplemental attempt completed denoising but failed while writing
image metrics because a NumPy boolean was not JSON serializable. The harness
converts the gate to a Python boolean, and the complete rerun is the evidence
used here. Partial-attempt measurements are excluded.

Completed results: [review-controls.json](review-controls.json), process exit 0.
Dense singleton versus batch-4 PSNR was 32.47/36.61/31.27/29.00 dB (4/4).
Both same-configuration repeats were exactly equal at every step and in
decoded RGB. MixFusion versus dense batch-4 remained 2/4 at the unchanged
gate. The stable-layout plan audit hit on 12/12 calls per workload and all
80 homogeneous trajectory forwards. Profiler ranges observed no plan builds
after warmup. Moving synchronization before cache validation moved most of
the long second-branch host wait outside `pack_inputs`; it did not remove work.

## Extended experiments, 2026-12-07

The [protocol](extended-protocol.md) fixes prompts, seeds, comparisons and
interpretation before each experiment. Use the same pinned source, checkpoint
and runtime above. Put these harness files together; keep the source checkout
first on `PYTHONPATH`. Run one process per mode, inside a GPU reservation:

```bash
for mode in quality localize attention projection turnover compile compile_dense compile_mixfusion; do
  python /path/to/reproduce/model_probe.py --model /path/to/Qwen-Image \
    --output "results/$mode" --steps 20 --repeats 6 --extended "$mode"
done
```

Each process writes `model-results.json` under its output directory. The
published files are renamed for the mode: [quality](quality-results.json),
[localize](localize-results.json), [attention](attention-results.json),
[projection](projection-results.json), [turnover](turnover-results.json),
[compile](compile-results.json), [compile_dense](compile-dense-results.json),
and [compile_mixfusion](compile-mixfusion-results.json). All completed with
exit 0; this denotes complete data collection, not quality or compiler success.

The quality suite adds 32 images per mode: eight prompts, two seed bases and
two layouts. Each four-image group uses seed `base + sample_index`; prompt
groups are 0–3 and 4–7. Independent state/scheduler clones share encoded inputs
and latent hashes. The unchanged 25 dB gate passes 14/16 mixed and 13/16
homogeneous MixFusion comparisons. Dense singleton versus batch-4 passes
15/16 homogeneous cases. SSIM is descriptive, computed on float RGB with an
11×11 Gaussian window, sigma 1.5, K1=.01, K2=.03, and valid windows; no SSIM
acceptance gate is introduced.

Localization records both CFG branches of all 60 blocks at the first step.
The teacher-forced intervention substitutes dense image/text inputs at each
packed block. Its `image_input_error` is sampled **before** substitution;
use block-output errors for the same-input comparison. Attention replays
compare valid Q/K/V, identical-input dense/varlen FlashAttention, and FP32
math SDPA. Projection replays retain input strides or make both tensors
contiguous. Positive-branch matched-QK attention values agree exactly, but
original-stride projection outputs differ; contiguous replay makes those
local outputs equal. This is not an end-to-end correction.

The cache experiment covers nine transitions × three repetitions × two
synchronization settings. Same-layout value replacement hits both CFG plans;
changing only positive text lengths invalidates that branch. Removing,
restoring and reordering members may rebuild; returning to an earlier layout
does not retrieve a multi-layout cache. Presynchronized host medians are
0.125 ms/hit, 0.951 ms/miss and 0.852 ms/actual build.

Compilation uses the production regional helper and records actual counters.
All attempts reach the default per-code-object recompile limit; generated
kernels do not establish fully compiled execution. The exact guard and
unsupported-graph warnings are retained in [compile-diagnostics.txt](compile-diagnostics.txt).
`compile_dense` removes
MixFusion callbacks but leaves HookRegistry forward wrappers, so it is not a
pristine hook-free control. `environment.eager=true` describes initial model
construction; the compile helper and counters describe the later intervention.
Production graph configuration installs no Qwen-Image denoise graph runner.

## HTTP replay and independent scheduling trace

Use an exclusive GPU reservation and the same pinned runtime:

```bash
python /path/to/reproduce/serving_probe.py --model /path/to/Qwen-Image \
  --output serving-profiled
python /path/to/reproduce/serving_probe.py --model /path/to/Qwen-Image \
  --output serving-unprofiled --without-pipeline-profiler
python /path/to/reproduce/serving_probe.py --model /path/to/Qwen-Image \
  --output serving-trace --trace-only
```

The harness launches loopback-only child servers and terminates its own process
groups in `finally`. Both main datasets replay 32 requests per leg: dense then
MixFusion in round 1, reversed in round 2, restarting the server each time.
Each leg has four excluded two-step warmups. Both modes use TP1, cap 4,
concurrency 4, BF16/FlashAttention, eager step execution, true CFG4, seeds
6711+i, and shuffle 42. E2E starts after acquiring the client semaphore and
ends after reading/parsing the response; client wait is recorded separately.
Throughput is 32 divided by the whole measured replay window. Percentiles
use linear interpolation. This is a closed-loop replay: the next queued
request dispatches when a concurrency slot becomes available, not according
to a fixed external arrival process. These two replays do not establish
traffic SLOs. Profiling and unprofiled replays used separate single-GPU
reservations; each mode pair ran on the same reserved device, with the same
reported GPU type. Neither reservation provided exclusive use of the host CPU.

`image_metadata[].stage_durations` holds metrics (the response-root `metrics`
field is null). Module durations are **seconds**; `queue_wait_ms` and
`stage_0_gen_ms` are **milliseconds**. `queue_wait_ms` measures orchestrator
enqueue-to-handling time, not diffusion scheduler admission. Each batch's
denoise duration is credited to every member; summing requests double-counts
shared execution. These values are not an additive device-utilization profile.
`peak_memory_mb` is peak **reserved** memory in MiB; divide by 1024 for GiB.
It includes the caching allocator and is distinct from the earlier allocated
memory experiment. The pipeline profiler synchronizes around modules; use
the unprofiled dataset for the serving-throughput comparison.

The opt-in `observer/sitecustomize.py` is applied only to trace child servers.
It wraps scheduler and adapter entry points without editing engine files.
The trace has three requests per resolution, 12 per leg. Match measured HTTP
IDs to engine IDs, exclude startup/warmups, and associate plan calls with the
preceding schedule event in the same process. All 300 requested denoising
steps per mode are covered: 245 dense executions versus 93 packed; 77 packed
executions mix resolutions. Eleven of twelve packed requests join older
requests mid-flight. Plans hit 142/186 calls (76.3%), with 44 rebuilds; these
counts describe this finite trace, not a production hit-rate estimate.

Published data: [profiled replay](serving-results.json),
[unprofiled replay](serving-unprofiled-results.json),
[trace responses](serving-trace/serving-results.json),
[profiled/trace summary](serving-summary.json), and
[unprofiled summary](serving-unprofiled-summary.json). Raw scheduler/plan JSONL
files live under `serving-trace/*-trace/`. The initial HTTP attempt was stopped
after discovering that it omitted per-image metadata; partial attempts are
excluded. The corrected profiled replay and unprofiled replay retain all legs.

Recompute summaries and check the published evidence without a GPU:

```bash
python serving_summary.py --serving serving-results.json --trace serving-trace \
  --output serving-summary.json
python serving_summary.py --serving serving-unprofiled-results.json \
  --output serving-unprofiled-summary.json
python check_extended_results.py
```

With NumPy and Matplotlib installed, `python plot_extended_results.py` and
`python plot_serving_results.py` regenerate the two supplemental SVG/PNG
figures from these files, with no GPU or model required.
