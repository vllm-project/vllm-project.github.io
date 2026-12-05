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
