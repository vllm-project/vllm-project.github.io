---
layout: post
vllm_publication_header: true
title: 'Split, Share, Compress: How vLLM Attention Backends Read the KV Cache on AMD Radeon'
author: AMD and Embedded LLM
date: '2026-12-14'
summary: How vLLM attention backends split context, share KV loads and compress the cache on AMD Radeon GPUs, with benchmarks on RDNA 3, RDNA 3.5 and RDNA 4.
description: How vLLM attention backends split context, share KV loads and compress the cache on AMD Radeon GPUs, with benchmarks on RDNA 3, RDNA 3.5 and RDNA 4.
image: /assets/figures/2026-12-13-radeon-attention/figure-1-work-groups.png
social_image: /assets/figures/2026-12-13-radeon-attention/figure-1-work-groups.png
tags:
- performance
- rocm
- amd
- radeon
- attention
---

<style>
/* Inline because vllm.ai does not serve stylesheets linked from a post. */
/* Only this post's media and tables use the draft's light figure palette. */
/* Match vllm.ai's 48rem article column in this repository's Minima preview. */
.page-content > .wrapper:has(.radeon-attention-post) { max-width: 48rem; }
.radeon-publication-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin-bottom: 16px;
  color: var(--minima-brand-color, #828282);
  font-size: 14px;
  line-height: 1.5;
}
.radeon-author { margin-bottom: 0; font-size: 14px; }
.radeon-tags { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.radeon-tags a { color: var(--minima-brand-color, #828282); font-size: 12px; }
.radeon-tags a:hover { color: #329bff; }
.radeon-attention-post {
  --bg: #faf9f6;
  --card: #fff;
  --card-alt: #f4f2ed;
  --border: #dfdcd4;
  --ink: #181b1e;
  --ink-sub: #4a525b;
  --ink-muted: #6e7781;
  --teal: #0f766e;
  --slate: #334155;
  min-width: 0;
}
.radeon-attention-post h2,
.radeon-attention-post h3,
.radeon-attention-post h4 { scroll-margin-top: 24px; }
.radeon-attention-post .radeon-toc {
  padding: 1rem 1.25rem;
  margin: 1.5rem 0;
  border: 1px solid #b5c3d0;
  border-radius: 6px;
}
.radeon-attention-post summary { cursor: pointer; }
.radeon-attention-post .radeon-fold { margin-bottom: 1.5rem; }
.radeon-attention-post .radeon-fold > summary { font-weight: 600; }
.radeon-attention-post span[id] { scroll-margin-top: 6rem; }
.radeon-attention-post .radeon-toc > summary { font-weight: 600; }
.radeon-attention-post .radeon-toc[open] > summary { margin-bottom: 1rem; }
.radeon-attention-post .radeon-toc > summary:focus-visible {
  outline: 3px solid #0065b3;
  outline-offset: 4px;
}
.radeon-attention-post .radeon-toc ul {
  margin: 0 0 1rem;
  padding-left: 1.5rem;
  list-style: disc;
}
@media (max-width: 600px) {
  .radeon-attention-post .radeon-toc { padding: 0.75rem; }
}
.radeon-attention-post .table-wrap {
  margin: 24px 0;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--card);
  color: var(--ink);
}
.radeon-attention-post table {
  width: 100%;
  margin: 0;
  color: var(--ink);
  border-collapse: collapse;
  font-size: 0.85em;
  line-height: 1.5;
}
.radeon-attention-post th,
.radeon-attention-post td {
  padding: 10px 12px;
  border: 1px solid var(--border);
  vertical-align: top;
  text-align: left;
}
.radeon-attention-post th { background: var(--card-alt); }
.radeon-attention-post td { background: var(--card); }
.radeon-attention-post tr.row-hl td { background: #e6f0fb; font-weight: 600; }
.radeon-attention-post .table-note { font-size: 0.85em; }
.radeon-attention-post sup.cite { font-size: 0.7em; }
.radeon-attention-post .media-card {
  margin: 28px 0;
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  background: var(--card);
  color: var(--ink);
}
.radeon-attention-post .media-card *,
.radeon-attention-post .table-wrap * { box-sizing: border-box; }
.radeon-attention-post .media-toolbar,
.radeon-attention-post .media-kicker {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}
.radeon-attention-post .media-toolbar {
  justify-content: space-between;
  padding: 12px;
  background: var(--card-alt);
  border-bottom: 1px solid var(--border);
}
.radeon-attention-post .badge {
  padding: 3px 9px;
  border-radius: 20px;
  background: var(--slate);
  color: #fff;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
}
.radeon-attention-post .badge-teal { background: var(--teal); }
.radeon-attention-post .tab-group {
  display: inline-flex;
  gap: 3px;
  padding: 3px;
  border-radius: 8px;
  background: #e9e6de;
}
.radeon-attention-post .tab-btn {
  padding: 6px 10px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--ink-sub);
  font: inherit;
  font-size: 12px;
  cursor: pointer;
}
.radeon-attention-post .tab-btn.active { background: var(--card); color: var(--teal); }
.radeon-attention-post button:focus-visible,
.radeon-attention-post summary:focus-visible { outline: 2px solid #1d4ed8; outline-offset: 2px; }
.radeon-attention-post .tab-panel,
.radeon-attention-post .static-wrap { padding: 12px; background: var(--bg); }
.radeon-attention-post .tab-panel { display: none; }
.radeon-attention-post .tab-panel.active { display: block; }
/* vllm.ai wraps each image in a captioned figure and each iframe in a padded box. */
.radeon-attention-post .tab-panel > figure,
.radeon-attention-post .static-wrap > figure { margin: 0; }
.radeon-attention-post .tab-panel > figure > figcaption,
.radeon-attention-post .static-wrap > figure > figcaption { display: none; }
.radeon-attention-post .panel-interactive > div { margin: 0; padding: 0; background: none; }
.radeon-attention-post .tab-panel img,
.radeon-attention-post .static-wrap img { display: block; width: 100%; height: auto; }
.radeon-attention-post iframe.anim-frame {
  display: block;
  width: 100%;
  height: 600px;
  border: 0;
  background: var(--bg);
}
.radeon-attention-post .media-caption {
  padding: 12px 16px;
  border-top: 1px solid var(--border);
  color: var(--ink-sub);
  font-size: 13px;
  line-height: 1.5;
}
.radeon-attention-post .cap-note { display: block; margin-top: 4px; color: var(--ink-muted); }
.radeon-attention-post .media-card code,
.radeon-attention-post .table-wrap code {
  background: #efece5;
  color: #1f2937;
  border-color: var(--border);
  overflow-wrap: anywhere;
}
.radeon-attention-post .matrix-details { margin: 16px 0; }
@media (max-width: 680px) {
  .radeon-attention-post .media-toolbar { padding: 8px; }
  .radeon-attention-post .tab-panel,
  .radeon-attention-post .static-wrap { padding: 4px; }
}
@media (scripting: none) {
  .radeon-attention-post .tab-group,
  .radeon-attention-post .panel-interactive.active { display: none; }
  .radeon-attention-post .print-always { display: block; }
}
@media print {
  .radeon-attention-post .no-print { display: none !important; }
  .radeon-attention-post .print-always { display: block !important; }
  .radeon-attention-post .media-card { break-inside: avoid; }
}
</style>

<div class="radeon-attention-post" markdown="1">

<details class="radeon-toc" markdown="0">
<summary>In this article</summary>
<ul>
<li><a href="#count-parallelism-first">1. Count Parallelism First: How Many Work Groups Does One Request Get?</a></li>
<li><a href="#split-the-history">2. Split the History Across Work Groups: 32K TPOT 108.4 → 38.0 to 42.4 ms on R9700</a></li>
<li><a href="#share-kv-loads">3. Share KV Loads Across Query Heads: 1.01 to 1.11× at 8K Chunks, 1.37 to 3.14× at 16 Tokens</a></li>
<li><a href="#compress-the-kv-cache">4. Compress the KV Cache with Octave: 1.86 to 3.59 Times the KV Tokens in Equal Memory</a></li>
<li><a href="#backend-rules-at-a-glance">5. The Six Backends at a Glance</a></li>
<li><a href="#experiments">6. Experiments</a></li>
<li><a href="#summary-and-flags">7. Summary and How to Run It</a></li>
<li><a href="#acknowledgements">Acknowledgements</a></li>
<li><a href="#appendix-how-we-measured">Appendix: How We Measured</a></li>
<li><a href="#sources">Sources</a></li>
</ul>
</details>

You serve <code>Qwen3.8-27B-FP8</code> across two 32 GB AMD Radeon™ AI PRO R9700 GPUs. Short prompts respond right away. Then one coding agent reaches <strong>32,768 tokens</strong> of conversation history, and with <code>ROCM_ATTN</code> each new token takes <strong>108.4 ms</strong>. The GPUs have spare memory and bandwidth; the attention kernel gives them too little work to do at once.

This post explains three ways the vLLM attention backends for AMD Radeon™ Graphics read the KV cache faster:

<ol>
<li><strong>Split</strong> each request's history across many work groups, then combine the partial results.</li>
<li><strong>Share</strong> each KV load across all the query heads that use it.</li>
<li><strong>Compress</strong> the KV cache with Octave, so each token's keys and values take fewer bytes.</li>
</ol>

We measure them on three generations of AMD Radeon™ Graphics:

<ul>
<li>AMD Radeon™ AI PRO R9700 (RDNA™ 4 architecture, <code>gfx1201</code>), two GPUs</li>
<li>AMD Radeon™ RX 7900 XTX (RDNA™ 3 architecture, <code>gfx1100</code>), two GPUs</li>
<li>AMD Radeon™ 8060S Graphics in the AMD Ryzen™ AI Max+ 395, also known as Strix Halo (RDNA™ 3.5 architecture, <code>gfx1151</code>), one GPU</li>
</ul>

<p><strong>TL;DR:</strong></p>
<ul>
<li><strong>What to run:</strong> On <strong>R9700</strong> and <strong>RX 7900 XTX</strong>, keep the default (<code>TRITON_ATTN</code>) — it already cuts <code>32K</code> single-request decode from <strong>108.4 → 38.0 ms</strong> (<code>2.85×</code>) and <strong>93.2 → 18.6 ms</strong> (<code>5.01×</code>) over unsplit <code>ROCM_ATTN</code>. On <strong>Strix Halo</strong>, switch off the unsplit <code>ROCM_ATTN</code> default (137.1 ms / 182.9 s TTFT): <code>ROCM_RDNA_ATTN</code>, <code>ROCM_SEGMENTED_ATTN</code> and <code>ROCM_AITER_UNIFIED_ATTN</code> take 82.1–85.3 ms / 150.7–156.0 s, and <code>TRITON_ATTN</code>, which runs untuned settings on this GPU, 103.0 ms / 397.9 s. Add <code>ROCM_OCTAVE</code> (<code>octave_k3v4</code>) only if you run out of KV memory: it fits <strong>1.86×–3.59×</strong> as many tokens at similar single-request speed, at the cost of lossy 3/4-bit compression.</li>
<li><strong>What you’ll learn if you read on:</strong> Why <strong>splitting</strong> drives <strong>97%</strong> of the decode gain (leaving attention at 3–11% of R9700 token time), why the gain from <strong>sharing</strong> KV loads grows from <strong>1.01–1.11×</strong> on 8K prefill chunks to <strong>1.37–3.14×</strong> on 16-token chunks, and how vLLM’s six Radeon backends split the history, share KV loads and store the KV cache.</li>
</ul>

---

<span id="count-parallelism-first"></span>

## 1. Count Parallelism First: How Many Work Groups Does One Request Get?

Imagine a grocery store with <strong>64 checkout clerks</strong> who work in pairs, and one shopper with two very large carts. Each cart goes to one pair of clerks, so at most <strong>four clerks</strong> scan items one by one while at least <strong>60 clerks</strong> stand idle. Opening more lanes does not help. The only way to use the idle clerks is to split the carts across the empty counters.

On a GPU, the clerks are <strong>compute units (CUs)</strong> and the work a kernel hands out is a set of <strong>work groups</strong>: independent blocks of threads that the GPU schedules onto CUs. A work group can use at most 2 CUs <sup class="cite">[<a href="#src-13">13</a>]</sup>, so a kernel that launches few work groups leaves most CUs idle. Two work groups keep at most 4 of the R9700's 64 CUs busy.

<figure class="media-card paired-card" data-widget="anim1_cu_starvation" id="visual-anim1_cu_starvation">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-teal">Animation 1 + Figure 1</span>
</div>
<div aria-label="View mode for Animation 1" class="tab-group" role="tablist">
<button aria-controls="radeon-panel-1-interactive" aria-selected="true" class="tab-btn active" data-tab="interactive" id="radeon-tab-1-interactive" role="tab" tabindex="0" type="button">▶ Interactive</button>
<button aria-controls="radeon-panel-1-static" aria-selected="false" class="tab-btn" data-tab="static" id="radeon-tab-1-static" role="tab" tabindex="-1" type="button">◻ Static Figure 1</button>
</div>
</div>
<div aria-labelledby="radeon-tab-1-interactive" class="tab-panel active panel-interactive no-print" data-panel="interactive" id="radeon-panel-1-interactive" role="tabpanel">
<iframe class="anim-frame" loading="lazy" name="anim1_cu_starvation" sandbox="allow-scripts" scrolling="no" src="/assets/interactive_pages/radeon-attention/anim1-cu-starvation.html" title="Animation 1: 64-CU R9700 decode at 32,768 tokens: 2 work groups each read the whole history, against 64 work groups that each read a 1,024-token piece."></iframe>
</div>
<div aria-labelledby="radeon-tab-1-static" class="tab-panel panel-static print-always" data-panel="static" id="radeon-panel-1-static" role="tabpanel">
  <img alt="Figure 1: 64-CU R9700 at 32,768 tokens, one request: unsplit ROCM_ATTN with 2 work groups (4.37 ms per layer) against ROCM_SEGMENTED_ATTN with 32 pieces per KV head and 64 work groups (0.099 ms)." height="1338" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-1-work-groups.png" width="2000"/>
</div>
<figcaption class="media-caption"><strong>Figure 1 &amp; Animation 1:</strong> One request at <code>32K</code> on one 64-CU R9700 GPU, which holds two of the model's four KV heads: <code>ROCM_ATTN</code> launches two work groups (one per KV head), each reading all 32,768 tokens (4.37 ms per layer); <code>ROCM_SEGMENTED_ATTN</code> cuts each KV head's history into 32 pieces of 1,024 tokens, so it launches 2 × 32 = 64 work groups (0.099 ms including the merge). Times are from the kernel traces in Section 6; the race itself is slowed down to be visible. Use the concurrency buttons to see how the piece count drops as requests are added. The read-rate labels in the animation compare with the R9700’s theoretical 640 GB/s; against the measured 623.5 GB/s, the unsplit read is also 1.2% and the split read is 56%.</figcaption>
</figure>

Let us plug in the numbers for <code>Qwen3.8-27B</code>. Out of <strong>64</strong> transformer layers, <strong>48</strong> use constant-state Gated DeltaNet recurrence and <strong>16</strong> use full causal Grouped-Query Attention (GQA). Each full-attention layer has <strong>24</strong> query heads and <strong>4</strong> KV heads, so <code>G = 6</code> query heads share each KV head, with head dimension <strong><code>D = 256</code></strong>. With tensor parallelism across two GPUs (<code>TP = 2</code>), each GPU owns <strong>two KV heads</strong> per layer.

During decode, each request adds one token per step. If the backend does not split the history, its decode kernel creates one work group per <code>(request, KV head)</code> pair, so one request gives <code>1 × 2 = 2</code> work groups per GPU:

<div class="table-wrap"><table>
<thead><tr><th>Machine</th><th>GPU (architecture)</th><th>CUs per GPU</th><th>TP</th><th>KV heads per GPU</th><th>Unsplit work groups at concurrency 1</th></tr></thead>
<tbody>
<tr><td><code>2× Radeon AI PRO R9700</code></td><td><code>gfx1201</code> (RDNA 4)</td><td><code>64</code></td><td><code>2</code></td><td><code>2</code></td><td><code>2</code></td></tr>
<tr><td><code>2× Radeon RX 7900 XTX</code></td><td><code>gfx1100</code> (RDNA 3)</td><td><code>96</code></td><td><code>2</code></td><td><code>2</code></td><td><code>2</code></td></tr>
<tr><td>Ryzen AI Max+ 395 (Strix Halo)</td><td><code>gfx1151</code> (RDNA 3.5)</td><td><code>40</code></td><td><code>1</code></td><td><code>4</code></td><td><code>4</code></td></tr>
</tbody></table></div>

### How Slow is One Unsplit Layer?

To see what the idle CUs cost, we time the attention kernel with <code>rocprofv3</code>, AMD's profiler, which records how long each GPU kernel runs (the traces are described in Section 6). We use <code>ROCM_ATTN</code>, which does not split the history for this model (the next subsection explains why).

At <code>32,768</code> tokens, one KV head's keys and values take <code>32,768 × 256 × 2 × 1 B = 16.8 MB</code> in FP8, so each R9700 GPU (two KV heads) reads <strong>33.55 MB</strong> per full-attention layer per decode step. With a 16-bit cache, each RX 7900 XTX GPU (two KV heads) reads <strong>67.1 MB</strong>, and Strix Halo (one GPU, all four KV heads) reads <strong>134.2 MB</strong>. The <code>ROCM_ATTN</code> kernel takes <strong>4.37 ms</strong> per layer on R9700 and <strong>4.71 ms</strong> on RX 7900 XTX (decode at <code>32K</code>, concurrency 1), an effective read rate of <strong>7.7 GB/s</strong> and <strong>14.3 GB/s</strong>. On Strix Halo it takes <strong>5.16 ms</strong>, an effective read rate of <strong>26.0 GB/s</strong>. For scale, a 512 MiB sustained-read probe (larger than the on-chip AMD Infinity Cache™, independent of vLLM) measures <strong>623.5 GB/s</strong> on R9700, <strong>897.4 GB/s</strong> on RX 7900 XTX and <strong>241.1 GB/s</strong> on Strix Halo, 93.5%–97.4% of their 640 / 960 / 256 GB/s specifications <sup class="cite">[<a href="#src-12">12</a>]</sup>. The specification is the theoretical peak from the memory clock and bus width; the probe measures what the GPU sustains in practice. Percentages in this post use the measured rate. With two work groups per GPU, the <code>ROCM_ATTN</code> kernel reads at 1.2% of the R9700's measured rate and 1.6% of the RX 7900 XTX's. With four work groups on Strix Halo, it reads at 10.8% of that machine's measured rate.

### Which Backend Runs by Default

Whether a request runs into this limit depends on the attention backend. This post compares six of vLLM's attention backends on Radeon GPUs. <code>ROCM_ATTN</code>, used above, does not split the history for this model; the other five in this post do (Section 2). So the next question is which backend you get.

If you do not pass <code>--attention-backend</code>, vLLM picks a backend based on the GPU type and a few settings. In <code>vllm/platforms/rocm.py</code>:

<ul>
<li><strong>R9700 and RX 7900 XTX:</strong> <code>TRITON_ATTN</code>. <a href="https://github.com/vllm-project/vllm/pull/60418" rel="noopener noreferrer" target="_blank">PR #60418</a> moved it ahead of <code>ROCM_ATTN</code> on these two GPUs <sup class="cite">[<a href="#src-4">4</a>]</sup>.</li>
<li><strong>Strix Halo:</strong> <code>ROCM_ATTN</code>. <a href="https://github.com/vllm-project/vllm/pull/67445" rel="noopener noreferrer" target="_blank">PR #67445</a> would make <code>ROCM_RDNA_ATTN</code> the default here, but it is still open <sup class="cite">[<a href="#src-6">6</a>]</sup>. So on Strix Halo, a request runs unsplit unless you choose another backend.</li>
</ul>

The other four backends run only when you pass the flag. Two settings change the default: <code>VLLM_ROCM_USE_AITER=1</code> puts <code>ROCM_AITER_UNIFIED_ATTN</code> first on the R9700, and an <code>fp8_e5m2</code> KV cache keeps <code>ROCM_ATTN</code> first on the R9700 and RX 7900 XTX. Our R9700 runs use <code>fp8</code> (e4m3). With the settings in this post, the server picks <code>TRITON_ATTN</code> on R9700 and RX 7900 XTX, and <code>ROCM_ATTN</code> on Strix Halo.

<strong><code>ROCM_ATTN</code> splits only on its native kernel.</strong> <code>ROCM_ATTN</code> has a native decode kernel, and that kernel does split: it cuts the history into 256-token pieces and merges them. On RDNA, vLLM uses it only when the setup passes this check <sup class="cite">[<a href="#src-2">2</a>]</sup>:

```python
# vllm/platforms/rocm.py, lines 495-506, RDNA branch
return (
    _ON_GFX1X                                                # an RDNA GPU
    and (sliding_window == 0 or sliding_window == (-1, -1))  # no sliding window
    and (qtype == torch.half or qtype == torch.bfloat16)     # 16-bit query
    and head_size == 128                                     # Qwen3.8-27B has 256: fails
    and block_size == 16                                     # page of 16 tokens
    and (gqa_ratio >= 3 and gqa_ratio <= 16)                 # 3 to 16 query heads per KV head
    and max_seq_len <= 128 * 1024                            # context up to 131,072 tokens
    and alibi_slopes is None                                 # no ALiBi
    and kv_cache_dtype == "auto"                             # 16-bit KV cache; FP8 on R9700: fails
    and sinks is None                                        # no attention sinks
)
```

Qwen3.8-27B has a head size of 256 (the width of each attention head, which varies by model), so it fails this check on all three machines. The HIP kernel itself supports head sizes 64 and 128, and the CDNA branch of the same function enables both; only the RDNA branch limits it to 128. On the R9700, the FP8 KV cache fails it too. The caller adds one more check: the page size (the number of tokens stored together in the KV cache) must be a power of 2 (<code>chunked_prefill_paged_decode.py</code>, lines 420–421). Qwen3.8-27B mixes attention and linear-attention layers, and in our 16-bit runs vLLM gave it 784-token pages, which also fail.

When the check fails, <code>ROCM_ATTN</code> runs a Triton kernel instead. This kernel does not split. It gives each request and KV head one work group, which reads the whole history. On Strix Halo, <a href="https://github.com/vllm-project/vllm/pull/69521" rel="noopener noreferrer" target="_blank">PR #69521</a> gave this kernel 16-token tiles for wide heads <sup class="cite">[<a href="#src-5">5</a>]</sup>; it still does not split.

This post uses <code>ROCM_ATTN</code> as the reference on every machine. Section 2 shows how the other backends split the history to give the GPU more work groups.

---

<span id="split-the-history"></span>

## 2. Split the History Across Work Groups: 32K TPOT 108.4 → 38.0 to 42.4 ms on R9700

To use the idle compute units (CUs), <strong>split-KV</strong> decoding cuts each KV head's history into pieces and gives each piece its own work group, so one decode step launches more work groups. It is like asking a team to summarize a long report: instead of one person reading every page, each person reads one section and writes a short summary, and an editor combines the summaries.

In decode, a split takes four steps (Figure 2):

<ol>
<li><strong>Cut.</strong> The backend divides the history into pieces that do not overlap.</li>
<li><strong>Read.</strong> Each work group reads only its own piece, and the work groups run at the same time. With four equal pieces, each reads a quarter of the history.</li>
<li><strong>Hand back.</strong> A work group cannot return the final answer, because softmax (the step that turns the attention scores into weights that add up to 1) needs the scores of the whole history. It returns a partial answer for its piece and a score that says how much attention weight the piece holds.</li>
<li><strong>Merge.</strong> A merge step turns each score into a weight and takes the weighted average of the partial answers. The result equals what one work group reading the whole history would produce, up to floating-point rounding.</li>
</ol>

<figure class="media-card paired-card" data-widget="fig2_split_merge" id="visual-fig2_split_merge">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-teal">Figure 2</span>
</div>
<div aria-label="View mode for Figure 2" class="tab-group" role="tablist">
<button aria-controls="radeon-panel-2-interactive" aria-selected="true" class="tab-btn active" data-tab="interactive" id="radeon-tab-2-interactive" role="tab" tabindex="0" type="button">▶ Interactive</button>
<button aria-controls="radeon-panel-2-static" aria-selected="false" class="tab-btn" data-tab="static" id="radeon-tab-2-static" role="tab" tabindex="-1" type="button">◻ Static Figure 2</button>
</div>
</div>
<div aria-labelledby="radeon-tab-2-interactive" class="tab-panel active panel-interactive no-print" data-panel="interactive" id="radeon-panel-2-interactive" role="tabpanel">
<iframe class="anim-frame" loading="lazy" name="fig2_split_merge" sandbox="allow-scripts" scrolling="no" src="/assets/interactive_pages/radeon-attention/fig2-split-merge.html" title="Figure 2: four work groups share one 16-page history: cut, read in parallel, hand back a partial answer and a weight, then merge."></iframe>
</div>
<div aria-labelledby="radeon-tab-2-static" class="tab-panel panel-static print-always" data-panel="static" id="radeon-panel-2-static" role="tabpanel">
  <img alt="Figure 2: a 16-page history cut into four pieces of four pages; four work groups each read one piece and hand back a partial answer with weight 1, 0.25, 0.5 and 0.125; a weighted merge gives one output." height="1516" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-2-split-merge.png" width="2000"/>
</div>
<figcaption class="media-caption"><strong>Figure 2:</strong> The four steps of a split in decode: cut, read, hand back and merge. Four work groups share one 16-page history; each hands back a partial answer and a weight (1, 0.25, 0.5 and 0.125, the values in the worked example below), and the merge combines them into one output. This example uses powers of 2, as <code>ROCM_SEGMENTED_ATTN</code> does.</figcaption>
</figure>

### Where the Weights in Figure 2 Come From

While a work group reads its piece, it keeps three running values for each query head:

<ul>
<li><strong>Maximum score:</strong> the largest attention score in the piece so far.</li>
<li><strong>Weight sum:</strong> the sum of the token weights.</li>
<li><strong>Value sum:</strong> the sum of the tokens' value vectors, each multiplied by its token's weight.</li>
</ul>

The piece's partial answer is <code>value sum ÷ weight sum</code>. The score it hands back in Figure 2, the <strong>piece score</strong>, is <code>maximum score + log2(weight sum)</code>: the larger it is, the more attention weight the piece holds. (Kernel code calls the piece score the log-sum-exp, or LSE.)

Say the four pieces in Figure 2 hand back piece scores of 10, 8, 9 and 7. The merge:

<ol>
<li>Subtracts the largest piece score (10) and raises 2 to the result: <code>2^0, 2^−2, 2^−1, 2^−3</code> = weights 1, 0.25, 0.5 and 0.125. Subtracting the largest keeps every weight at 1 or below, so no number overflows.</li>
<li>Adds the weights: 1 + 0.25 + 0.5 + 0.125 = 1.875.</li>
<li>Divides each weight by 1.875 to get each piece's share of the attention: 53.3%, 13.3%, 26.7% and 6.7%. The output is the sum of each partial answer times its share.</li>
</ol>

The division makes the shares add up to 100%, so the output is a weighted average of the partial answers. Without it, the output would be 1.875 times the correct value.

### How Each Backend Splits and Merges

Every backend in this post that splits follows the four steps in Figure 2. The backends differ in four details: how the history is cut, what a work group hands back, where the merge runs, and whether the token weights are computed as powers of 2 or powers of <em>e</em>. The parts below explain three of these details, and the table after them lists all four for each backend <sup class="cite">[<a href="#src-2">2</a>]</sup><sup class="cite">[<a href="#src-3">3</a>]</sup><sup class="cite">[<a href="#src-7">7</a>]</sup>.

<strong>How the history is cut.</strong> Most backends cut it into consecutive pieces of equal length that start and end on the kernel's tile boundaries; the table below lists the tile sizes. <code>ROCM_OCTAVE</code> also uses consecutive pieces of equal length, not aligned to tiles: on R9700 a piece can start in the middle of a KV page. <code>ROCM_RDNA_ATTN</code> deals the history out like cards: with five pieces, each piece takes 16 consecutive tokens out of every 80, so piece 1 reads tokens 0–15, 80–95, 160–175 and so on.

<strong>What a work group hands back.</strong> There are two forms. Both give the same output up to rounding; they differ in when the division by the weight sum happens.

<ul>
<li><strong>Divided before the merge:</strong> the partial answer (<code>value sum ÷ weight sum</code>) and the piece score. The merge works as in the example above.</li>
<li><strong>Divided after the merge:</strong> the value sum, weight sum and maximum score as they are. The merge scales each piece's value sum and weight sum to the largest maximum score across the pieces, adds them up, and divides the total value sum by the total weight sum.</li>
</ul>

<strong>Powers of 2 or <em>e</em>.</strong> A token's weight can be computed as <code>2^(score − maximum)</code> or <code>e^(score − maximum)</code>. GPUs compute powers of 2 faster. A backend that uses powers of 2 first multiplies each score by <code>log2(e) ≈ 1.4427</code>; because <code>e^x = 2^(1.4427 × x)</code>, the weights come out the same.

The table below lists the four details for each backend in this post.

<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>How the history is cut</th><th>A work group hands back</th><th>Where the merge runs</th><th>Weights as powers of</th></tr></thead>
<tbody>
<tr><td><code>TRITON_ATTN</code></td><td>Consecutive pieces on 32-token (R9700) or 16-token tiles</td><td>Divided after the merge</td><td>A second kernel</td><td><em>e</em></td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>Consecutive pieces on 32-token tiles</td><td>Divided before the merge, in 32-bit floating point</td><td>A second kernel, not launched when the history is not split</td><td>2</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>Consecutive pieces on 64-token tiles</td><td>Divided after the merge</td><td>A second kernel</td><td>2</td></tr>
<tr><td><code>ROCM_RDNA_ATTN</code> (Strix Halo)</td><td>Dealt out in groups of 16 tokens</td><td>Divided after the merge</td><td>The same kernel: the last work group to finish merges</td><td>2</td></tr>
<tr><td><code>ROCM_OCTAVE</code> (RX 7900 XTX)</td><td>Consecutive pieces, a multiple of 16 tokens long</td><td>Divided after the merge</td><td>A second kernel, which also undoes the rotation of the values</td><td>2</td></tr>
<tr><td><code>ROCM_OCTAVE</code> (R9700)</td><td>Consecutive pieces, not aligned to tiles</td><td>Divided before the merge, with the rotation already undone</td><td>A second kernel</td><td><em>e</em></td></tr>
</tbody></table></div>

<strong>Details in addition to the table.</strong>

<ul>
<li><code>ROCM_RDNA_ATTN</code>: each work group saves its results and adds 1 to a shared counter. The work group that brings the counter to the number of pieces knows it finished last, so it does the merge. This saves one kernel launch per full-attention layer <sup class="cite">[<a href="#src-8">8</a>]</sup>.</li>
<li><code>ROCM_OCTAVE</code>: it stores keys and values in a rotated form (Section 4), so the output has to be rotated back. On RX 7900 XTX, the merge kernel rotates back once, after merging. On R9700, each work group rotates back its own partial answer before handing it back. The R9700 merge kernel also checks each partial answer for invalid numbers (infinity or NaN) and, if it finds one, recomputes that output without splitting.</li>
</ul>

### How Many Pieces Each Backend Chooses

Each backend picks the number of pieces with its own rule. Most rules aim for a target number of work groups on the GPU. The table below lists each backend's rule and the result for one request with a <code>32K</code> history.

<strong>Decode pieces per backend: the rule, and the result for one request with a <code>32K</code> history</strong>

<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>How it picks the number of pieces</th><th>R9700 (gfx1201)</th><th>RX 7900 XTX (gfx1100)</th><th>Strix Halo (gfx1151)</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code></td><td>No split for <code>D = 256</code> (see the check in Section 1)</td><td><code>2</code> work groups</td><td><code>2</code> work groups</td><td><code>4</code> work groups</td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>Targets <code>64</code> work groups: 64 ÷ (requests × KV heads) pieces, rounded up to a power of 2, at most 64; fewer pieces for short histories</td><td><code>32</code> pieces, <code>64</code> work groups</td><td><code>32</code> pieces, <code>64</code> work groups</td><td><code>16</code> pieces, <code>64</code> work groups</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>Targets 16 work groups per CU, at most <code>128</code> pieces. Does not split when the history is 512 tokens or less, or when the unsplit launch would already have more work groups than a limit (256 on R9700, 24 on RX 7900 XTX, 160 on Strix Halo)</td><td><code>128</code> pieces, <code>256</code> work groups</td><td><code>128</code> pieces, <code>256</code> work groups</td><td><code>128</code> pieces, <code>512</code> work groups</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td>16 pieces by default; tuned for RDNA 4 (grows to about 64 work groups with an FP8 query) and RDNA 3 (128 ÷ (requests × KV heads), rounded up to a power of 2, used when more than 16); 16 on Strix Halo</td><td><code>32</code> pieces, <code>64</code> work groups</td><td><code>64</code> pieces, <code>128</code> work groups</td><td><code>16</code> pieces, <code>64</code> work groups</td></tr>
<tr><td><code>ROCM_RDNA_ATTN</code></td><td>Fixed per-shape tables: one request uses 5 pieces with one work group per query head; two or more use 2 pieces per request and KV head. Built for 16- and 784-token KV pages only; other page sizes run <code>TRITON_ATTN</code></td><td colspan="2">Strix Halo only</td><td><code>5</code> pieces, <code>120</code> work groups</td></tr>
<tr><td><code>ROCM_OCTAVE</code></td><td>RX 7900 XTX: 32 pieces, several per work group. R9700: from concurrency and the length of the page table, which <code>--max-model-len</code> sets (256 pieces at one request with <code>--max-model-len 65536</code>)</td><td><code>256</code> pieces, <code>512</code> work groups</td><td><code>32</code> pieces, <code>16</code> work groups (4 pieces per work group)</td><td>—</td></tr>
</tbody></table></div>

The table shows one request. With more requests in a decode step, each request brings its own work groups, so fewer pieces per request reach the same target. <code>TRITON_ATTN</code> splits whenever a decode step has 16 requests or fewer, so it splits at every concurrency in this post (1 to 8). Figure 3 shows the pieces and work groups at concurrency 1, 2, 4 and 8 for the backends that split, on R9700, and for <code>ROCM_RDNA_ATTN</code> on Strix Halo.

<figure class="media-card static-card">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-slate">Figure 3</span>
</div>
</div>
<div class="static-wrap">
  <img alt="Figure 3: Decode pieces per request and work groups per full-attention layer at 32,768 tokens, C = 1 to 8. Work groups on R9700: TRITON_ATTN 64 to 256, ROCM_SEGMENTED_ATTN 64, ROCM_AITER_UNIFIED_ATTN 256 to 1,024, ROCM_OCTAVE 512 to 2,048. Strix Halo: ROCM_RDNA_ATTN 120 at C = 1, then 16 to 64." height="1843" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-3-split-counts.png" width="3000"/>
</div>
<figcaption class="media-caption"><strong>Figure 3:</strong> Top: how each backend that splits picks its number of pieces in decode. Bottom: the resulting pieces and work groups per GPU for one full-attention layer with a 32,768-token history, at concurrency 1, 2, 4 and 8; the first four backends on R9700 (gfx1201), <code>ROCM_RDNA_ATTN</code> on Strix Halo (gfx1151). <code>ROCM_SEGMENTED_ATTN</code> keeps 64 work groups at every concurrency. <code>TRITON_ATTN</code> and <code>ROCM_AITER_UNIFIED_ATTN</code> use more work groups as concurrency grows. <code>ROCM_OCTAVE</code> uses 512 to 2,048 work groups; its piece count follows the length of the page table, which <code>--max-model-len</code> sets, rather than the history length. <code>ROCM_RDNA_ATTN</code> uses 120 work groups at concurrency 1 and 16 at concurrency 2, where it switches to a different kernel. <code>ROCM_ATTN</code> runs unsplit, with one work group per request and KV head.</figcaption>
</figure>

Splitting adds one step: a merge, which reads one partial answer per piece. On R9700 at <code>32K</code>, concurrency 1, <code>ROCM_SEGMENTED_ATTN</code> takes 96 µs per layer to read the 32 pieces and 2.5 µs to merge them, 99 µs in total. With splitting turned off, the same kernel takes 2,590 µs, 26 times as long. <code>TRITON_ATTN</code> merges 32 pieces in 3.4 µs, and <code>ROCM_AITER_UNIFIED_ATTN</code> merges 128 pieces in 28.8 µs, about 10% of its 300 µs per layer. Section 6 compares these times across the backends.

### Does Prefill Split?

Before generating its first token, the GPU must <strong>prefill</strong> the prompt: compute attention for every prompt token, in chunks of up to <code>--max-num-batched-tokens</code> tokens. Each chunk is divided into blocks of query tokens, and each block gets its own work group, so an <code>8,192</code>-token chunk already launches hundreds of work groups without splitting the history. A short chunk over a long history has few query blocks, and each block must read the whole history. For that case, some backends also split the history during prefill and merge the pieces as in decode.

Each backend decides with its own rule. Here, <strong>total context</strong> means the history already in the KV cache plus the new chunk.

<ul>
<li><code>ROCM_ATTN</code>: reads the history in one piece in prefill.</li>
<li><code>TRITON_ATTN</code>: splits only chunks of up to 8 tokens.</li>
<li><code>ROCM_AITER_UNIFIED_ATTN</code>: the same check as in decode, counting every query token in the chunk instead of one per request.</li>
<li><code>ROCM_SEGMENTED_ATTN</code>: a separate work-group target for prefill, based on the chunk length, the total context and the size of its temporary buffer. On R9700 (FP8 cache), chunks shorter than 256 tokens aim for about 192 work groups, so a 128-token chunk (48 query blocks) gets four pieces. From 256 tokens, with a total context of <code>32,768</code> tokens or more, it uses wider tiles and aims for about 512 work groups, limited by its temporary buffer. A 512-token chunk then gets eight pieces, and even a <code>2,048</code>-token chunk splits.</li>
<li><code>ROCM_RDNA_ATTN</code> (Strix Halo): for one request, the prefill kernel aims for four work groups per pair of CUs (80 on Strix Halo's 40 CUs). When the chunk's query blocks give fewer work groups than that, it splits the history. Each prefill build sets a maximum number of pieces: four for chunks shorter than 64 tokens. For a batch of requests, it splits each query block that has more than an average share of work into up to 16 pieces; in a causal prompt, these are the last query blocks, which read the most history.</li>
<li><code>ROCM_OCTAVE</code>: chunks of up to 128 tokens run the decode kernel and split as in decode. On RX 7900 XTX, all query tokens of the chunk share the decode split buffer: 32 pieces for 16 tokens, 4 for 128 tokens. For longer chunks, the rule depends on the GPU. On RX 7900 XTX, the prefill kernel splits the cached history into pieces of at least 2,048 tokens, at most 16 pieces, aiming for about 1,024 work groups. On R9700, for one request, it first expands the cached history to 16-bit values in a scratch buffer and then reads it in one piece.</li>
</ul>

For example, take one request with <code>32,768</code> tokens already cached and no sliding window (Qwen3.8-27B, the setups in Section 1). The table below lists the number of pieces for chunk lengths from 16 tokens, the size of a short new message in a long conversation, up to 8,192 tokens, the chunk size in our runs.

<strong>Prefill pieces per chunk, one request with <code>32,768</code> tokens already cached.</strong> Each cell says how many pieces the cached history is cut into while the new chunk is prefilled; the new chunk itself stays whole. A 1 means the history is read in one piece.

<div class="table-wrap"><table>
<thead><tr><th rowspan="2">Backend</th><th rowspan="2">GPU</th><th colspan="5">When the new chunk has this many tokens, the 32,768-token history is read in:</th></tr>
<tr><th>16 tokens</th><th>128 tokens</th><th>512 tokens</th><th>2,048 tokens</th><th>8,192 tokens</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code>, <code>TRITON_ATTN</code></td><td>All three</td><td>1 piece</td><td>1 piece</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td rowspan="3"><code>ROCM_SEGMENTED_ATTN</code></td><td>R9700 (gfx1201)</td><td>16 pieces</td><td>4 pieces</td><td>8 pieces</td><td>2 pieces</td><td>1 piece</td></tr>
<tr><td>RX 7900 XTX (gfx1100)</td><td>16 pieces</td><td>2 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td>Strix Halo (gfx1151)</td><td>8 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td rowspan="3"><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>R9700 (gfx1201)</td><td>64 pieces</td><td>8 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td>RX 7900 XTX (gfx1100)</td><td>128 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td>Strix Halo (gfx1151)</td><td>32 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td><code>ROCM_RDNA_ATTN</code></td><td>Strix Halo (gfx1151)</td><td>4 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td rowspan="2"><code>ROCM_OCTAVE</code></td><td>R9700 (gfx1201)</td><td>64 pieces</td><td>64 pieces</td><td>1 piece</td><td>1 piece</td><td>1 piece</td></tr>
<tr><td>RX 7900 XTX (gfx1100)</td><td>32 pieces</td><td>4 pieces</td><td>16 pieces</td><td>6 pieces</td><td>2 pieces</td></tr>
</tbody></table></div>

---

<span id="share-kv-loads"></span>

## 3. Share KV Loads Across Query Heads: 1.01 to 1.11× at 8K Chunks, 1.37 to 3.14× at 16 Tokens

In <code>Qwen3.8-27B</code>, <strong>six query heads</strong> (<code>Q1..Q6</code>) attend to the <strong>same KV head</strong>. A backend can load that KV head's history once and use it for all six query heads, or load it once per query head. This section shows which backends share the load and how much time the sharing saves.

<figure class="media-card paired-card" data-widget="anim3_gqa_shared_reads" id="visual-anim3_gqa_shared_reads">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-teal">Animation 3 + Figure 4</span>
</div>
<div aria-label="View mode for Animation 3" class="tab-group" role="tablist">
<button aria-controls="radeon-panel-3-interactive" aria-selected="true" class="tab-btn active" data-tab="interactive" id="radeon-tab-3-interactive" role="tab" tabindex="0" type="button">▶ Interactive</button>
<button aria-controls="radeon-panel-3-static" aria-selected="false" class="tab-btn" data-tab="static" id="radeon-tab-3-static" role="tab" tabindex="-1" type="button">◻ Static Figure 4</button>
</div>
</div>
<div aria-labelledby="radeon-tab-3-interactive" class="tab-panel active panel-interactive no-print" data-panel="interactive" id="radeon-panel-3-interactive" role="tabpanel">
<iframe class="anim-frame" loading="lazy" name="anim3_gqa_shared_reads" sandbox="allow-scripts" scrolling="no" src="/assets/interactive_pages/radeon-attention/anim3-gqa-shared-reads.html" title="Animation 3: six query heads sharing one KV head's history in prefill."></iframe>
</div>
<div aria-labelledby="radeon-tab-3-static" class="tab-panel panel-static print-always" data-panel="static" id="radeon-panel-3-static" role="tabpanel">
  <img alt="Figure 4: Six query heads share one KV head; packing them into one tile loads the history once instead of six times." height="1304" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-4-shared-kv-loads.png" width="2200"/>
</div>
<figcaption class="media-caption"><strong>Figure 4 &amp; Animation 3:</strong> In prefill, <code>ROCM_ATTN</code> loads each KV head's history once per query head (six times for Qwen3.8-27B); backends that pack the six query heads into one tile load it once and share it. Use the buttons to compare group sizes G = 1, 4 and 6. In the measured kernels, sharing saves 1 to 10% of prefill kernel time with 8,192-token chunks; with 16-token chunks, the kernel without sharing takes 1.37 to 3.14 times as long.</figcaption>
</figure>

In decode, every backend in this post loads each KV head's history once for all six query heads; <code>ROCM_ATTN</code>'s decode kernel also uses one work group per KV head. The backends differ in prefill <sup class="cite">[<a href="#src-2">2</a>]</sup>:

<ul>
<li><strong>Loads six times:</strong> <code>ROCM_ATTN</code>. In its prefill kernel (<code>_fwd_kernel</code>), each work group handles one query head, so six work groups load the same keys and values.</li>
<li><strong>Loads once:</strong> <code>ROCM_SEGMENTED_ATTN</code>, <code>ROCM_AITER_UNIFIED_ATTN</code>, <code>TRITON_ATTN</code> and <code>ROCM_RDNA_ATTN</code> (Strix Halo only). They put the six query heads of one KV head into the same tile (the block of data one work group processes at a time): each row of the tile is one token paired with one of the six query heads. One work group loads each block of keys and values once for all six heads.</li>
<li><strong>Depends on the GPU:</strong> <code>ROCM_OCTAVE</code>. On R9700 it loads once, like the group above. On RX 7900 XTX, its prefill runs in two steps: the step that reads the cached history loads once for all six heads, and the step that reads the new chunk's own keys and values uses one work group per query head.</li>
</ul>

We measured the prefill attention kernel time with <code>rocprofv3</code> kernel tracing, with one <code>32,768</code>-token prompt at concurrency 1. The prompt is prefilled in four chunks of <code>8K</code> tokens; each cell is the time for one chunk in one attention layer, averaged over the four chunks.

<strong>Prefill attention time per layer, one <code>8K</code> chunk</strong>

<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>Shares KV loads in prefill</th><th>R9700 (gfx1201)</th><th>RX 7900 XTX (gfx1100)</th><th>Strix Halo (gfx1151)</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code></td><td>No</td><td>94.4 ms</td><td>60.1 ms</td><td>823.7 ms</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td>Yes</td><td>34.0 ms</td><td>37.6 ms</td><td>4,949.9 ms*</td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>Yes</td><td>28.5 ms</td><td>30.6 ms</td><td>313.3 ms</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>Yes</td><td>17.9 ms</td><td>48.0 ms</td><td>283.3 ms</td></tr>
<tr><td><code>ROCM_RDNA_ATTN</code></td><td>Yes</td><td>—</td><td>—</td><td>169.4 ms</td></tr>
<tr><td><code>ROCM_OCTAVE</code> (<code>octave_k3v4</code>)</td><td>R9700: yes. RX 7900 XTX: yes for the cached history, no for the new chunk</td><td>15.9 ms</td><td>32.6 ms</td><td>—</td></tr>
</tbody></table></div>

<p class="table-note">* On Strix Halo, <code>TRITON_ATTN</code> runs its default prefill tiles. The image has tuned prefill settings for R9700 and RX 7900 XTX: 128 query rows per tile for chunks of 4,096 tokens or more. The default is 16 rows, which with six query heads is two query tokens per work group. An <code>8,192</code>-token chunk then launches 4,097 work groups per KV head, and each one reads the history up to its own position. Its decode also uses the default settings, 16 history pieces and default tiles: 2.20 ms per layer, against 0.733 ms for <code>ROCM_SEGMENTED_ATTN</code> with the same 64 work groups. Its <code>32K</code> TTFT on Strix Halo is 397.9 s, and 150.7 to 182.9 s with the other backends. At <code>32K</code> and concurrency 2 to 8, its TPOT there is 989.6 to 8,932.1 ms, because decode steps share the GPU with the other requests' prefill chunks.</p>

The <code>ROCM_OCTAVE</code> cells add up all of its prefill attention kernels for one chunk and layer. On R9700 these are <code>expand_prefill</code> (which expands the cached history to 16-bit values), two <code>dense_prefill</code> launches and <code>finish_prefill</code>. On RX 7900 XTX they are <code>prefix_attn</code> (the cached history), <code>chunk_attn</code> (the new chunk) and four <code>rotate</code> launches (queries, keys, values and output).

<code>TRITON_ATTN</code>, <code>ROCM_SEGMENTED_ATTN</code> and <code>ROCM_AITER_UNIFIED_ATTN</code> differ from <code>ROCM_ATTN</code> in two ways at once:

<ol>
<li><strong>Sharing:</strong> they load each block of keys and values once for all six query heads.</li>
<li><strong>Tile settings:</strong> they use their own tile sizes, that is, how many query rows and how many history tokens one work group multiplies at a time, and their own number of waves (groups of 32 threads) per tile.</li>
</ol>

Both change the prefill time, so the table above shows their combined effect. The next part measures sharing alone.

### How Much Does Sharing Alone Save?

To separate the two, we ran an experiment that calls the <code>ROCM_SEGMENTED_ATTN</code> prefill kernel from the image twice with the same tile settings: once with the six query heads <strong>packed</strong> into one tile, and once <strong>unpacked</strong>, with one work group per query head. Only the packing changes, and the two outputs match. We test two KV layouts: one copy of the KV data shared by the six query heads, which fits in the Infinity Cache of R9700 (64 MB) and RX 7900 XTX (96 MB) and is close to the 32 MB of Strix Halo, and six separate copies, which do not fit, so repeated loads go to GPU memory. Times are medians of ten runs, with <code>32,768</code> tokens of history.

<strong>Kernel time, packed → unpacked</strong> (in brackets: unpacked time ÷ packed time)

<div class="table-wrap"><table>
<thead><tr><th>New chunk</th><th>KV layout</th><th>R9700 (gfx1201)</th><th>RX 7900 XTX (gfx1100)</th><th>Strix Halo (gfx1151)</th></tr></thead>
<tbody>
<tr><td rowspan="2">8,192 tokens</td><td>One shared copy</td><td>22.81 → 23.14 ms (1.01)</td><td>26.71 → 26.90 ms (1.01)</td><td>74.56 → 75.31 ms (1.01)</td></tr>
<tr><td>Six copies</td><td>47.20 → 49.58 ms (1.05)</td><td>55.87 → 57.09 ms (1.02)</td><td>86.65 → 95.78 ms (1.11)</td></tr>
<tr><td rowspan="2">16 tokens</td><td>One shared copy</td><td>0.160 → 0.220 ms (1.37)</td><td>0.251 → 0.442 ms (1.76)</td><td>0.444 → 0.617 ms (1.39)</td></tr>
<tr><td>Six copies</td><td>0.225 → 0.449 ms (1.99)</td><td>0.328 → 0.858 ms (2.62)</td><td>0.434 → 1.360 ms (3.14)</td></tr>
</tbody></table></div>

With 8,192-token chunks, the chunk size in our runs, sharing saves 1 to 10%. Each tile is already full of query tokens without packing, so matrix math, not loading, sets the time. Most of the prefill gain over <code>ROCM_ATTN</code> therefore comes from the tiling. With 16-token chunks, such as a short new message in a long conversation, a tile has few query rows, and sharing matters more: the unpacked kernel takes 1.37 to 3.14 times as long.

---

<span id="compress-the-kv-cache"></span>

## 4. Compress the KV Cache with Octave: 1.86 to 3.59 Times the KV Tokens in Equal Memory

Splitting and sharing change how the kernel reads the KV cache. <strong>Octave</strong> changes how many bytes it stores: <code>ROCM_OCTAVE</code> packs keys and values into 3-bit or 4-bit groups <sup class="cite">[<a href="#src-1">1</a>]</sup>. Native Octave kernels are merged for RDNA 3 (<code>gfx1100</code>, <a href="https://github.com/vllm-project/vllm/pull/59774" rel="noopener noreferrer" target="_blank">PR #59774</a>), RDNA 4 (<code>gfx1201</code>, <a href="https://github.com/vllm-project/vllm/pull/67844" rel="noopener noreferrer" target="_blank">PR #67844</a> and <a href="https://github.com/vllm-project/vllm/pull/70859" rel="noopener noreferrer" target="_blank">#70859</a>) and Strix Halo (<code>gfx1151</code>, <a href="https://github.com/vllm-project/vllm/pull/65696" rel="noopener noreferrer" target="_blank">PR #65696</a>, merged after the image used in this post, so Strix Halo is outside this post's Octave results) <sup class="cite">[<a href="#src-9">9</a>]</sup><sup class="cite">[<a href="#src-10">10</a>]</sup><sup class="cite">[<a href="#src-11">11</a>]</sup>.

For <code>D = 256</code>, the bytes stored per token per KV head (keys and values together) are:

<div class="table-wrap"><table>
<thead><tr><th><code>--kv-cache-dtype</code></th><th>Bytes per token per KV head</th><th>Relative to 16-bit</th><th>Used in this post</th></tr></thead>
<tbody>
<tr><td><code>auto</code> (16-bit)</td><td><code>1,024</code></td><td><code>1.00×</code></td><td>Reference on RX 7900 XTX and Strix Halo</td></tr>
<tr><td><code>fp8</code></td><td><code>512</code></td><td><code>0.50×</code></td><td>Reference on R9700</td></tr>
<tr><td><code>octave_k3v4</code></td><td><code>248</code></td><td><code>0.24×</code></td><td>Octave arm on R9700 and RX 7900 XTX</td></tr>
</tbody></table></div>

Qwen3.8-27B applies RoPE (rotary position encoding, which turns pairs of key values by an angle that depends on the token's position) to the first 64 of the 256 values in each key. <code>octave_k3v4</code> stores each key as four blocks of 64 values. Each block is mixed with fixed random sign flips and a Walsh-Hadamard transform (a rotation that spreads the block's values evenly), then stored as 3-bit codes with one scale per block; the RoPE block gets 4-bit codes. Values are rotated the same way and stored as 4-bit codes. Attention scores are computed in the rotated space, with the query rotated like the keys, and the output is rotated back once per query head <sup class="cite">[<a href="#src-2">2</a>]</sup>.

<strong>Output quality.</strong> This post measures the speed and capacity of <code>octave_k3v4</code>. The ROCm™ Octave article measures its output quality on 4× RX 7900 XTX with <code>Qwen3.8-27B</code> W4A16: GSM8K 91.4 against 91.8 with the 16-bit cache (run-to-run noise about ±1.2 points), and next-token NLL 0.00086 nats above the 16-bit cache over one 380K-token document <sup class="cite">[<a href="#src-1">1</a>]</sup>.

Fewer bytes per token means more tokens fit in the same KV memory. The capacity experiment (Section 6) holds the KV memory budget fixed on each machine and compares how many tokens <code>octave_k3v4</code> and the reference format hold, and what that does to TPOT and TTFT. Octave results are labelled as a separate configuration, because they change the cache format as well as the kernel.

---

<span id="backend-rules-at-a-glance"></span>

## 5. The Six Backends at a Glance

<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>Machines in this post</th><th>Share (prefill): query heads per KV load</th><th>Split (decode): splits history?</th><th>Merge</th><th>Compress: KV formats</th><th>How it is selected</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code></td><td>All three</td><td>1 (one work group per query head)</td><td>No: at <code>D = 256</code> it runs its Triton paged-attention kernel, one work group per request and KV head (its HIP kernel supports head sizes 64 and 128; on RDNA, vLLM's selector enables it only for 128)</td><td>None</td><td>16-bit, FP8</td><td>Default on Strix Halo; <code>--attention-backend</code> elsewhere</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td>All three</td><td>6</td><td>Yes: 32 / 64 / 16 pieces at one request (R9700 / RX 7900 XTX / Strix Halo)</td><td>Reduce kernel</td><td>16-bit, FP8</td><td>Default on RX 7900 XTX and R9700</td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>All three</td><td>6</td><td>Yes, about 64 work groups</td><td>Reduce kernel (skipped at 1 piece)</td><td>16-bit, FP8</td><td><code>--attention-backend</code></td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>All three</td><td>6</td><td>Yes: aims for 16 work groups per CU, at most 128 pieces</td><td>Reduce kernel</td><td>16-bit, FP8</td><td><code>--attention-backend</code></td></tr>
<tr><td><code>ROCM_RDNA_ATTN</code></td><td>Strix Halo</td><td>6</td><td>Yes, 5 pieces at one request, 2 per request above</td><td>In the same kernel (the last work group to finish merges)</td><td>16-bit</td><td><code>--attention-backend</code></td></tr>
<tr><td><code>ROCM_OCTAVE</code></td><td>R9700, RX 7900 XTX</td><td>6 (RX 7900 XTX: 6 for the cached history, 1 for the new chunk)</td><td>Yes, 32 pieces (RDNA 3) or 256 at one request (RDNA 4)</td><td>Reduce kernel</td><td><code>octave_*</code></td><td><code>--kv-cache-dtype octave_k3v4 --attention-backend ROCM_OCTAVE</code></td></tr>
</tbody></table></div>

---

<span id="experiments"></span>

## 6. Experiments

### 6.1 Setup

All runs use the same image, the same model revision per machine, and the same server flags within each comparison; only <code>--attention-backend</code> (or, for Octave, the KV cache format) changes. Setup details are in the <a href="#appendix-how-we-measured">Appendix</a>. All numbers are rounded half up to the decimal places shown (for example, 12.446 tok/s becomes 12.4), and ratios and differences in the text are computed from the rounded values.

<div class="table-wrap"><table>
<thead><tr><th>Machine</th><th>Model</th><th>Reference KV cache</th><th>TP</th><th>Backends</th></tr></thead>
<tbody>
<tr><td><code>2× R9700</code> (<code>gfx1201</code>)</td><td><code>Qwen/Qwen3.8-27B-FP8</code></td><td>FP8</td><td><code>2</code></td><td><code>ROCM_ATTN</code>, <code>TRITON_ATTN</code>, <code>ROCM_SEGMENTED_ATTN</code>, <code>ROCM_AITER_UNIFIED_ATTN</code>, <code>ROCM_OCTAVE</code></td></tr>
<tr><td><code>2× RX 7900 XTX</code> (<code>gfx1100</code>)</td><td><code>dbirks/Qwen3.8-27B-W4A16-AutoRound</code></td><td>16-bit</td><td><code>2</code></td><td><code>ROCM_ATTN</code>, <code>TRITON_ATTN</code>, <code>ROCM_SEGMENTED_ATTN</code>, <code>ROCM_AITER_UNIFIED_ATTN</code>, <code>ROCM_OCTAVE</code></td></tr>
<tr><td>Strix Halo (<code>gfx1151</code>)</td><td><code>dbirks/Qwen3.8-27B-W4A16-AutoRound</code></td><td>16-bit</td><td><code>1</code></td><td><code>ROCM_ATTN</code>, <code>TRITON_ATTN</code>, <code>ROCM_SEGMENTED_ATTN</code>, <code>ROCM_AITER_UNIFIED_ATTN</code>, <code>ROCM_RDNA_ATTN</code></td></tr>
</tbody></table></div>

<code>W4A16</code> means 4-bit weights with 16-bit activations.

### 6.2 Random Prompts on All Three Machines: <code>2K</code> and <code>32K</code> at Concurrency 1, 2, 4 and 8

Each case sends random prompts of <code>2,048</code> or <code>32,768</code> tokens and asks for <code>256</code> output tokens, at a fixed concurrency (the number of requests in flight). Each case runs 4 warmup requests and then 32 measured requests, once. TPOT is the time per output token after the first; TTFT is the time to the first token; output throughput is the output tokens of all requests divided by the run time, in tok/s. The table below shows one case, <code>32K</code> at concurrency 1; Figure 5 shows all cases, and the Appendix lists every value.

<div class="table-wrap"><table>
<thead><tr><th rowspan="2">Backend, <code>32K</code> prompt, concurrency 1</th><th colspan="3">R9700 (gfx1201)</th><th colspan="3">RX 7900 XTX (gfx1100)</th><th colspan="3">Strix Halo (gfx1151)</th></tr>
<tr><th>TPOT (ms)</th><th>TTFT (s)</th><th>Output throughput (tok/s)</th><th>TPOT (ms)</th><th>TTFT (s)</th><th>Output throughput (tok/s)</th><th>TPOT (ms)</th><th>TTFT (s)</th><th>Output throughput (tok/s)</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code></td><td>108.4</td><td>14.5</td><td>6.1</td><td>93.2</td><td>21.0</td><td>5.7</td><td>137.1</td><td>182.9</td><td>1.18</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td>38.0</td><td>10.8</td><td>12.5</td><td>18.6</td><td>19.4</td><td>10.6</td><td>103.0</td><td>397.9</td><td>0.60</td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>38.1</td><td>10.4</td><td>12.7</td><td>19.2</td><td>19.0</td><td>10.7</td><td>82.9</td><td>154.4</td><td>1.46</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>42.4</td><td>9.7</td><td>12.4</td><td>19.7</td><td>20.2</td><td>10.2</td><td>85.3</td><td>156.0</td><td>1.44</td></tr>
<tr><td><code>ROCM_RDNA_ATTN</code></td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>82.1</td><td>150.7</td><td>1.49</td></tr>
<tr><td><code>ROCM_OCTAVE</code> (<code>octave_k3v4</code>)</td><td>38.5</td><td>9.6</td><td>13.2</td><td>19.4</td><td>19.1</td><td>10.6</td><td>—</td><td>—</td><td>—</td></tr>
</tbody></table></div>

<figure class="media-card static-card prompt-card">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-slate">Figure 5</span>
</div>
<div aria-label="Prompt length for Figure 5" class="tab-group" role="tablist">
<button aria-controls="radeon-panel-4-p32k" aria-selected="true" class="tab-btn active" data-tab="p32k" id="radeon-tab-4-p32k" role="tab" tabindex="0" type="button">32K prompt</button>
<button aria-controls="radeon-panel-4-p2k" aria-selected="false" class="tab-btn" data-tab="p2k" id="radeon-tab-4-p2k" role="tab" tabindex="-1" type="button">2K prompt</button>
</div>
</div>
<div aria-labelledby="radeon-tab-4-p32k" class="tab-panel active print-always" data-panel="p32k" id="radeon-panel-4-p32k" role="tabpanel">
  <img alt="Figure 5, 32,768-token prompts: TPOT, TTFT and output throughput at concurrency 1, 2, 4 and 8, one row per machine. At concurrency 8 (TPOT, TTFT, output throughput): 2× R9700: ROCM_ATTN 513.3 ms, 47.59 s, 11.45 tok/s; TRITON_ATTN 269.9 ms, 29.25 s, 20.85 tok/s; ROCM_SEGMENTED_ATTN 265.3 ms, 28.29 s, 21.31 tok/s; ROCM_AITER_UNIFIED_ATTN 269.9 ms, 25.00 s, 21.79 tok/s; ROCM_OCTAVE 246.5 ms, 26.19 s, 22.96 tok/s. 2× RX 7900 XTX: ROCM_ATTN 560.1 ms, 72.17 s, 9.34 tok/s; TRITON_ATTN 422.4 ms, 58.13 s, 12.21 tok/s; ROCM_SEGMENTED_ATTN 421.6 ms, 58.07 s, 12.23 tok/s; ROCM_AITER_UNIFIED_ATTN 438.6 ms, 60.30 s, 11.76 tok/s; ROCM_OCTAVE 443.1 ms, 49.26 s, 12.62 tok/s. Strix Halo: ROCM_ATTN 4,624.9 ms, 484.25 s, 1.23 tok/s; TRITON_ATTN 8,932.1 ms, 942.52 s, 0.64 tok/s; ROCM_SEGMENTED_ATTN 3,622.9 ms, 406.96 s, 1.54 tok/s; ROCM_AITER_UNIFIED_ATTN 3,547.8 ms, 384.99 s, 1.59 tok/s; ROCM_RDNA_ATTN 3,482.4 ms, 360.53 s, 1.64 tok/s." height="2676" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-5-random-prompts-32k.png" width="3000"/>
</div>
<div aria-labelledby="radeon-tab-4-p2k" class="tab-panel print-always" data-panel="p2k" id="radeon-panel-4-p2k" role="tabpanel">
  <img alt="Figure 5, 2,048-token prompts: TPOT, TTFT and output throughput at concurrency 1, 2, 4 and 8, one row per machine. At concurrency 8 (TPOT, TTFT, output throughput): 2× R9700: ROCM_ATTN 53.1 ms, 2.84 s, 124.86 tok/s; TRITON_ATTN 49.7 ms, 2.83 s, 131.83 tok/s; ROCM_SEGMENTED_ATTN 49.3 ms, 2.82 s, 132.80 tok/s; ROCM_AITER_UNIFIED_ATTN 51.2 ms, 2.74 s, 129.57 tok/s; ROCM_OCTAVE 49.9 ms, 2.83 s, 131.60 tok/s. 2× RX 7900 XTX: ROCM_ATTN 45.9 ms, 5.40 s, 119.65 tok/s; TRITON_ATTN 41.5 ms, 5.37 s, 128.39 tok/s; ROCM_SEGMENTED_ATTN 41.6 ms, 5.38 s, 128.05 tok/s; ROCM_AITER_UNIFIED_ATTN 42.6 ms, 5.27 s, 126.99 tok/s; ROCM_OCTAVE 41.9 ms, 5.31 s, 128.11 tok/s. Strix Halo: ROCM_ATTN 181.6 ms, 45.56 s, 22.28 tok/s; TRITON_ATTN 195.1 ms, 49.11 s, 20.71 tok/s; ROCM_SEGMENTED_ATTN 174.9 ms, 43.59 s, 23.22 tok/s; ROCM_AITER_UNIFIED_ATTN 178.5 ms, 44.58 s, 22.72 tok/s; ROCM_RDNA_ATTN 182.0 ms, 45.53 s, 22.27 tok/s." height="2676" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-5-random-prompts-2k.png" width="3000"/>
</div>
<figcaption class="media-caption"><strong>Figure 5:</strong> TPOT, TTFT and output throughput at concurrency 1, 2, 4 and 8. Use the buttons to switch between 32,768-token and 2,048-token prompts. Each row is one machine, and each panel has its own scale. The Appendix lists every value.</figcaption>
</figure>

The gap between <code>ROCM_ATTN</code> and the other backends depends on the prompt length and the concurrency:

<ul>
<li><strong><code>2K</code> prompts, concurrency 1:</strong> <code>ROCM_ATTN</code>'s TPOT is 1.07 to 1.11 times that of the other backends on R9700, and 1.25 to 1.28 times on RX 7900 XTX.</li>
<li><strong><code>32K</code> prompts, concurrency 1:</strong> 2.56 to 2.85 times on R9700, and 4.73 to 5.01 times on RX 7900 XTX.</li>
<li><strong><code>32K</code> prompts, concurrency 8:</strong> 1.90 to 2.08 times on R9700, and 1.26 to 1.33 times on RX 7900 XTX. At this concurrency, new requests' prefill chunks run in the same steps as the other requests' decode, so TPOT also includes prefill time.</li>
</ul>

The gap grows with prompt length because each decode step's attention reads the whole history, and <code>ROCM_ATTN</code> reads it with two work groups per GPU.

On Strix Halo, at <code>32K</code> prompts and concurrency 1, <code>ROCM_ATTN</code>'s TPOT is 137.1 ms, 1.33 to 1.67 times that of the other backends (82.1 to 103.0 ms). Time to the first token is 182.9 s with <code>ROCM_ATTN</code>, 150.7 to 156.0 s with <code>ROCM_RDNA_ATTN</code>, <code>ROCM_SEGMENTED_ATTN</code> and <code>ROCM_AITER_UNIFIED_ATTN</code>, and 397.9 s with <code>TRITON_ATTN</code>. In this image, <code>TRITON_ATTN</code> has tuned prefill and decode settings for R9700 and RX 7900 XTX only, and runs its default settings on Strix Halo, which gives it the longest TTFT and TPOT among the four backends that split.

#### Where the Time Goes: Kernel Traces

Changing the backend changes two things at once: the kernel code (tiles, FP8 handling) and the number of work groups. To separate them, we use one machine and one backend as the worked example: 2× R9700 with <code>ROCM_SEGMENTED_ATTN</code>. We trace one <code>32K</code> request at concurrency 1 with <code>rocprofv3</code> and add a control: <code>ROCM_SEGMENTED_ATTN</code> with splitting disabled (one piece, the same work-group count as <code>ROCM_ATTN</code>). End-to-end TPOT and TTFT come from separate runs without the profiler.

<div class="table-wrap"><table>
<thead><tr><th>Decode attention per full-attention layer, 2× R9700, <code>32K</code> C1</th><th>Work groups</th><th>Time per layer (ms)</th></tr></thead>
<tbody>
<tr><td>1. <code>ROCM_ATTN</code> (unsplit)</td><td><code>2</code></td><td>4.37</td></tr>
<tr><td>2. <code>ROCM_SEGMENTED_ATTN</code>, splitting disabled</td><td><code>2</code></td><td>2.59</td></tr>
<tr><td>3. <code>ROCM_SEGMENTED_ATTN</code>, default split</td><td><code>64</code></td><td>0.099</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td><code>64</code></td><td>0.070</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td><code>256</code></td><td>0.299</td></tr>
<tr><td><code>ROCM_OCTAVE</code></td><td><code>512</code></td><td>0.086</td></tr>
</tbody></table></div>

Row 1 to row 2 isolates the kernel code; row 2 to row 3 isolates splitting. The kernel code makes the layer 1.69 times as fast (row 1 to row 2), and splitting makes it 26 times as fast again (row 2 to row 3). Times include the merge kernel and are averages over both GPUs and all 4,080 decode launches (255 steps × 16 layers). Traces on the other machines show the same steps: 4.71 → 3.45 → 0.145 ms per layer on RX 7900 XTX, and 5.16 ms unsplit against 0.733 ms split on Strix Halo. The other backends that split use 64 to 512 work groups and take 0.070 to 0.299 ms per layer.

Check that the traced attention time explains the end-to-end difference, for decode and for prefill:

```text
Decode:  predicted = 16 layers × (ROCM_ATTN layer time − ROCM_SEGMENTED_ATTN layer time)
                   = 16 × (4.373 − 0.099) ms                    = 68.4 ms
         measured  = ROCM_ATTN TPOT − ROCM_SEGMENTED_ATTN TPOT
                   = 108.4 − 38.1 ms                            = 70.3 ms
Prefill: predicted = 16 layers × 4 chunks × (94.38 − 28.54) ms  = 4.21 s
         measured  = ROCM_ATTN TTFT − ROCM_SEGMENTED_ATTN TTFT
                   = 14.54 − 10.41 s                            = 4.13 s
```

The 16 attention layers account for 68.4 of the 70.3 ms decode gap (97%), and the prefill prediction is within 0.08 s of the measured gap. The same check for the other backends on R9700 and RX 7900 XTX agrees within 0.8 to 1.9 ms in decode and 0.02 to 0.13 s in prefill.

Figure 6 shows this check for decode, next to the TPOT of every backend on each machine.

<figure class="media-card static-card">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-slate">Figure 6</span>
</div>
</div>
<div class="static-wrap">
  <img alt="Figure 6: TPOT at 32,768 tokens, concurrency 1. 2× R9700: ROCM_ATTN 108.4 ms, TRITON_ATTN 38.0, ROCM_SEGMENTED_ATTN 38.1, ROCM_AITER_UNIFIED_ATTN 42.4, ROCM_OCTAVE 38.5. 2× RX 7900 XTX: ROCM_ATTN 93.2 ms, TRITON_ATTN 18.6, ROCM_SEGMENTED_ATTN 19.2, ROCM_AITER_UNIFIED_ATTN 19.7, ROCM_OCTAVE 19.4. Strix Halo: ROCM_ATTN 137.1 ms, TRITON_ATTN 103.0, ROCM_SEGMENTED_ATTN 82.9, ROCM_AITER_UNIFIED_ATTN 85.3, ROCM_RDNA_ATTN 82.1. R9700 kernel steps: 4.37, 2.59 and 0.099 ms per layer; waterfall: ROCM_ATTN TPOT 108.4 ms, minus a traced saving of 68.4 ms (16 x 4.27 ms), predicts 40.0 ms; ROCM_SEGMENTED_ATTN measures 38.1 ms, so the trace explains 68.4 of 70.3 ms (97%)." height="2094" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-6-decode-time.png" width="3000"/>
</div>
<figcaption class="media-caption"><strong>Figure 6:</strong> Left: time per output token at <code>32K</code>, concurrency 1, for each backend on each machine. Right: on 2× R9700, the decode attention kernel time of one full-attention layer in three steps (unsplit <code>ROCM_ATTN</code>, unsplit <code>ROCM_SEGMENTED_ATTN</code>, split <code>ROCM_SEGMENTED_ATTN</code>), and a waterfall from the <code>ROCM_ATTN</code> TPOT (108.4 ms): removing the traced saving of 16 layers × 4.27 ms (68.4 ms) predicts 40.0 ms, and <code>ROCM_SEGMENTED_ATTN</code> measures 38.1 ms. The trace explains 68.4 of the 70.3 ms gap (97%).</figcaption>
</figure>

Figure 7 shows how much of TPOT and TTFT is attention for each of the five backends on R9700.

<figure class="media-card static-card">
<div class="media-toolbar no-print">
<div class="media-kicker">
<span class="badge badge-slate">Figure 7</span>
</div>
</div>
<div class="static-wrap">
  <img alt="Figure 7: Attention kernel time inside TPOT and TTFT on 2× R9700 at 32,768 tokens, concurrency 1. 2× R9700 decode: ROCM_ATTN 70.0 of 108.4 ms (65%), TRITON_ATTN 1.1 of 38.0 (3%), ROCM_SEGMENTED_ATTN 1.6 of 38.1 (4%), ROCM_AITER_UNIFIED_ATTN 4.8 of 42.4 (11%), ROCM_OCTAVE 1.4 of 38.5 (4%); prefill: 6.04 of 14.54 s (42%), 2.18 of 10.78 (20%), 1.83 of 10.41 (18%), 1.14 of 9.74 (12%), 1.02 of 9.64 (11%)." height="984" loading="lazy" src="/assets/figures/2026-12-13-radeon-attention/figure-7-attention-time.png" width="3000"/>
</div>
<figcaption class="media-caption"><strong>Figure 7:</strong> How much of TPOT and TTFT is attention on 2× R9700, at <code>32K</code>, concurrency 1. Each bar is the measured TPOT (left) or TTFT (right); the colored part is the attention kernel time of the 16 full-attention layers, and the gray part is everything else. On 2× R9700, attention is 65% of TPOT with <code>ROCM_ATTN</code> and 3 to 11% with the backends that split. In prefill, it is 11 to 42% of TTFT.</figcaption>
</figure>

Once the history is split, attention is a small part of each decode step. The same traces show where the rest of the step goes. Each cell gives the time per decode step and its share of GPU busy time, averaged over both GPUs. All-reduce time includes time one GPU waits for the other. Each row is rounded on its own, so the rows can add up to 0.1 ms more than the total (102.3 against 102.2 ms, and 33.5 against 33.4 ms) and the shares to 98% or 101%.

<div class="table-wrap"><table>
<thead><tr><th>Share of GPU time per decode step, 2× R9700, <code>32K</code> C1</th><th><code>ROCM_ATTN</code></th><th><code>ROCM_SEGMENTED_ATTN</code></th></tr></thead>
<tbody>
<tr><td>Dense matrix multiplies (linear layers, LM head)</td><td>21.9 ms (21%)</td><td>21.9 ms (66%)</td></tr>
<tr class="row-hl"><td>Full attention (16 layers, including merge)</td><td>70.0 ms (68%)</td><td>1.6 ms (5%)</td></tr>
<tr><td>All-reduce between the two GPUs</td><td>3.4 ms (3%)</td><td>2.9 ms (9%)</td></tr>
<tr><td>Gated DeltaNet (48 layers)</td><td>1.5 ms (1%)</td><td>1.5 ms (4%)</td></tr>
<tr><td>Other (norms, RoPE, activations, KV writes)</td><td>5.5 ms (5%)</td><td>5.6 ms (17%)</td></tr>
<tr><td>Total GPU busy</td><td>102.2 ms</td><td>33.4 ms</td></tr>
<tr><td>Measured TPOT</td><td>108.4 ms</td><td>38.1 ms</td></tr>
</tbody></table></div>

After splitting, dense matrix multiplies take 66% of GPU busy time and full attention takes 5%. Removing attention entirely would lower GPU busy time per step by 1.6 ms.

### 6.3 Case Study on 2× R9700: Multi-Turn Conversations and Agent Replay

The two experiments below run on 2× R9700 with the five backends of that machine. They use two other request patterns: conversations whose history grows each turn, and a recorded agent workload.

#### Multi-Turn Conversations (GuideLLM)

Each conversation has eight turns. Every turn adds <code>2,048</code> new prompt tokens and generates <code>512</code> output tokens, so the history grows each turn. We run one conversation at a time (concurrency 1) and eight at a time (concurrency 8). The table gives output tokens per second over the whole run and the mean TPOT. Here TPOT follows GuideLLM: the whole turn time, including TTFT, divided by the 512 output tokens. This differs from the TPOT of the random-prompt runs, which starts after the first token. Each conversation sends its next turn as soon as the last one ends, so one or eight turns are always running, and output tokens per second is within 0.2% of concurrency × 1000 / TPOT on every row.

<div class="table-wrap"><table>
<thead><tr><th rowspan="2">Backend, 2× R9700 (gfx1201)</th><th colspan="2">Concurrency 1</th><th colspan="2">Concurrency 8</th></tr>
<tr><th>Output throughput (tok/s)</th><th>TPOT (ms)</th><th>Output throughput (tok/s)</th><th>TPOT (ms)</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code></td><td>16.8</td><td>59.6</td><td>98.1</td><td>81.5</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td>25.2</td><td>39.7</td><td>133.6</td><td>59.8</td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>25.2</td><td>39.7</td><td>132.0</td><td>60.6</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>24.4</td><td>41.0</td><td>123.8</td><td>64.5</td></tr>
<tr><td><code>ROCM_OCTAVE</code></td><td>24.8</td><td>40.3</td><td>126.4</td><td>63.1</td></tr>
</tbody></table></div>

At concurrency 1, <code>ROCM_ATTN</code> produces 16.8 tok/s, and the four backends that split the history produce 24.4 to 25.2 tok/s. At concurrency 8, <code>ROCM_ATTN</code> produces 98.1 tok/s, and the four splitting backends produce 123.8 to 133.6 tok/s.

#### Agent Replay

We replay the same recorded agent workload against each of the five backends on R9700 with <code>agentperf-local</code> 0.3.4. It has 168 turns from eight tasks: three coding tasks from Django and Sphinx issues, and five others, such as meeting notes and Kubernetes debugging. Turns run one at a time. Prompts average 14,878 tokens, and each turn generates exactly the recorded number of output tokens (30,883 in total). Tool calls are not executed. Prefix caching is on, and each run uses its own cache namespace, so no run reuses another run's cached prompts.

<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>Total time (min)</th><th>Output tok/s</th><th>Median time per turn (s)</th><th>Median TTFT (ms)</th></tr></thead>
<tbody>
<tr><td><code>ROCM_ATTN</code></td><td>48.2</td><td>10.7</td><td>5.16</td><td>649</td></tr>
<tr><td><code>TRITON_ATTN</code></td><td>21.7</td><td>23.8</td><td>3.59</td><td>514</td></tr>
<tr><td><code>ROCM_SEGMENTED_ATTN</code></td><td>21.8</td><td>23.6</td><td>3.69</td><td>522</td></tr>
<tr><td><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>23.1</td><td>22.3</td><td>3.71</td><td>484</td></tr>
<tr><td><code>ROCM_OCTAVE</code></td><td>22.2</td><td>23.2</td><td>3.68</td><td>781</td></tr>
</tbody></table></div>

<code>ROCM_ATTN</code> takes 48.2 minutes, 2.1 to 2.2 times as long as the four other backends (21.7 to 23.1 minutes). Median TTFT ranges from 484 ms with <code>ROCM_AITER_UNIFIED_ATTN</code> to 781 ms with <code>ROCM_OCTAVE</code>.

### 6.4 Octave Capacity at Equal KV Memory

On each machine we give <code>octave_k3v4</code> and the reference format (FP8 on R9700, 16-bit on RX 7900 XTX) the same KV memory budget. We fix the budget with <code>--kv-cache-memory-bytes 8589934592</code> (8 GiB per GPU) and run the <code>32K</code> concurrency-1 case, with <code>ROCM_SEGMENTED_ATTN</code> for the reference format and <code>ROCM_OCTAVE</code> for <code>octave_k3v4</code>.

<div class="table-wrap"><table>
<thead><tr><th>Machine</th><th>KV budget per GPU</th><th>Reference: KV tokens</th><th><code>octave_k3v4</code>: KV tokens</th><th>Requests of 65,536 tokens that fit, reference → <code>octave_k3v4</code></th></tr></thead>
<tbody>
<tr><td><code>2× R9700</code></td><td>8 GiB</td><td>486,422 (FP8)</td><td>903,850</td><td>7.42 → 13.79</td></tr>
<tr><td><code>2× RX 7900 XTX</code></td><td>8 GiB</td><td>251,597 (16-bit)</td><td>903,850</td><td>3.84 → 13.79</td></tr>
</tbody></table></div>

The token counts and request counts come from the vLLM startup log. In the same memory, <code>octave_k3v4</code> holds 1.86 times as many tokens as FP8 on R9700 and 3.59 times as many as the 16-bit cache on RX 7900 XTX. These ratios are below the ratios of bytes per token (512 / 248 = 2.06 and 1,024 / 248 = 4.13) for two reasons. Each request also holds a fixed-size state for the model’s layers other than full attention, and this state stays the same size with Octave. vLLM also counts capacity in whole 65,536-token requests, and each request takes whole KV pages (3,264 tokens per page with <code>octave_k3v4</code>, so 21 pages for 65,536 tokens). At <code>32K</code> concurrency 1 with this budget:

<ul>
<li>R9700: TPOT 38.9 ms with <code>octave_k3v4</code> and 38.1 ms with FP8; TTFT 9.6 s and 10.4 s.</li>
<li>RX 7900 XTX: TPOT 19.4 ms with <code>octave_k3v4</code> and 19.2 ms with the 16-bit cache; TTFT 19.2 s and 19.0 s.</li>
</ul>

---

<span id="summary-and-flags"></span>

## 7. Summary and How to Run It

<ul>
<li><strong>Split:</strong> at <code>32K</code> and concurrency 1, splitting the history takes the same <code>ROCM_SEGMENTED_ATTN</code> kernel from 2.59 to 0.099 ms per layer on R9700 (26 times as fast) and from 3.45 to 0.145 ms on RX 7900 XTX (24 times). TPOT with the backends that split is 38.0 to 42.4 ms against 108.4 ms with <code>ROCM_ATTN</code> on R9700, 18.6 to 19.7 against 93.2 ms on RX 7900 XTX, and 82.1 to 103.0 against 137.1 ms on Strix Halo. On R9700, the traced attention time accounts for 68.4 of the 70.3 ms gap.</li>
<li><strong>Share:</strong> loading each KV head once for its six query heads saves 1 to 10% of the prefill kernel time with 8,192-token chunks; with 16-token chunks, the kernel without sharing takes 1.37 to 3.14 times as long.</li>
<li><strong>Compress:</strong> with 8 GiB of KV memory per GPU, <code>octave_k3v4</code> holds 1.86 times as many tokens as FP8 on R9700 and 3.59 times as many as the 16-bit cache on RX 7900 XTX; at <code>32K</code> and concurrency 1, its TPOT is within 0.8 ms of the reference format.</li>
</ul>

Among the backends that split, TPOT at <code>32K</code> and concurrency 1 spans 4.4 ms on R9700, 1.1 ms on RX 7900 XTX and 20.9 ms on Strix Halo, and on each machine the backend with the lowest TPOT changes with prompt length and concurrency. Before a deployment, measure the candidate backends with your own prompt lengths, concurrency and hardware.

### Copy-Paste <code>vllm serve</code> Commands

```bash
# Image: vllm/vllm-openai-rocm@sha256:46ec9cdee83e7dc01e7557d38f3e1923e149c93bd968446f8d3abf0c1de002c1

# 2x Radeon AI PRO R9700 (gfx1201): FP8 model, FP8 KV cache.
# The default backend is TRITON_ATTN; to compare, add
# --attention-backend ROCM_SEGMENTED_ATTN or ROCM_AITER_UNIFIED_ATTN.
NCCL_PROTO=Simple vllm serve Qwen/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 2 --kv-cache-dtype fp8 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --kernel-config.enable_rocm_segmented_attn_autotune=False

# 2x Radeon RX 7900 XTX (gfx1100): W4A16 model, 16-bit KV cache.
# The default backend is TRITON_ATTN; the same alternatives apply.
HSA_ENABLE_IPC_MODE_LEGACY=0 NCCL_P2P_DISABLE=0 \
vllm serve dbirks/Qwen3.8-27B-W4A16-AutoRound \
  --tensor-parallel-size 2 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --kernel-config.enable_rocm_segmented_attn_autotune=False

# Ryzen AI Max+ 395 Strix Halo (gfx1151): W4A16 model, 16-bit KV cache.
# The default backend is ROCM_ATTN; this selects ROCM_RDNA_ATTN
# (ROCM_SEGMENTED_ATTN and ROCM_AITER_UNIFIED_ATTN also work).
vllm serve dbirks/Qwen3.8-27B-W4A16-AutoRound \
  --gpu-memory-utilization 0.8 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --attention-backend ROCM_RDNA_ATTN \
  --kernel-config.enable_rocm_segmented_attn_autotune=False

# Octave KV cache on R9700 or RX 7900 XTX: add (on R9700, in place of
# --kv-cache-dtype fp8)
#   --kv-cache-dtype octave_k3v4 --attention-backend ROCM_OCTAVE

# Measure 32K concurrency-1 TPOT with the same protocol as Section 6.
# The servers below add --no-enable-prefix-caching, so every measured
# prompt is prefilled in full. Start the server, then run the benchmark
# from a second shell.

# 2x Radeon AI PRO R9700
NCCL_PROTO=Simple vllm serve Qwen/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 2 --kv-cache-dtype fp8 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --kernel-config.enable_rocm_segmented_attn_autotune=False \
  --no-enable-prefix-caching
vllm bench serve --model Qwen/Qwen3.8-27B-FP8 --dataset-name random \
  --random-input-len 32768 --random-output-len 256 --random-range-ratio 0 \
  --seed 20260715 --temperature 0 --ignore-eos \
  --num-warmups 4 --num-prompts 32 --max-concurrency 1

# 2x Radeon RX 7900 XTX
HSA_ENABLE_IPC_MODE_LEGACY=0 NCCL_P2P_DISABLE=0 \
vllm serve dbirks/Qwen3.8-27B-W4A16-AutoRound \
  --tensor-parallel-size 2 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --kernel-config.enable_rocm_segmented_attn_autotune=False \
  --no-enable-prefix-caching
vllm bench serve --model dbirks/Qwen3.8-27B-W4A16-AutoRound --dataset-name random \
  --random-input-len 32768 --random-output-len 256 --random-range-ratio 0 \
  --seed 20260715 --temperature 0 --ignore-eos \
  --num-warmups 4 --num-prompts 32 --max-concurrency 1

# Ryzen AI Max+ 395 Strix Halo
vllm serve dbirks/Qwen3.8-27B-W4A16-AutoRound \
  --gpu-memory-utilization 0.8 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --attention-backend ROCM_RDNA_ATTN \
  --kernel-config.enable_rocm_segmented_attn_autotune=False \
  --no-enable-prefix-caching
vllm bench serve --model dbirks/Qwen3.8-27B-W4A16-AutoRound --dataset-name random \
  --random-input-len 32768 --random-output-len 256 --random-range-ratio 0 \
  --seed 20260715 --temperature 0 --ignore-eos \
  --num-warmups 4 --num-prompts 32 --max-concurrency 1
```

---

## Acknowledgements

- **Special thanks:** [Jun Kang Chow](https://github.com/junkang1991), [Pin Siang Tan](https://github.com/tanpinsiang), [Ye Hur Cheung](https://github.com/vllmellm), [Geramy Loveless](https://github.com/Geramy), Mei Ling Leung, [Hongxia Yang](https://github.com/hongxiayang), [Chuan (Richard) Li](https://github.com/ChuanLi1101), and [Peng Sun](https://github.com/sunway513).
- **GPU hardware:** Thanks to [Nextify](https://www.nextifynow.com/) for providing the AMD Radeon AI PRO R9700 GPU server.
- **Octave KV & Radeon stack:**
  - [Miguel Ángel Hidalgo Mora](https://github.com/JartX) of [Neurothic.io](https://www.linkedin.com/company/neurothic-io/) and [In Cloud Solutions](https://www.linkedin.com/company/incloud-solutions/) for creating Octave KV (PR `#59774`) and co-authoring AMD's ROCm Octave KV blog with [Douglas Lehr](https://github.com/dllehr-amd).
  - [Yutthana Boonpalit](https://github.com/wildwestoat) at [Embedded LLM](https://www.linkedin.com/company/embedded-llm/) for Strix Halo PR `#65696`.
  - [Tun Jian Tan](https://github.com/tjtanaa) & [Jeff Aw](https://github.com/big-yellow-duck) at [Embedded LLM](https://www.linkedin.com/company/embedded-llm/) for landing & maintaining the Radeon Octave stack and RDNA 4 support.
- **Other AMD ROCm (`TheRock`, `AITER`, `FlyDSL`, `rocm-libraries`), vLLM, and Radeon contributors:** [Robert Esclapez](https://github.com/roberteg16), [Jipeng Li](https://github.com/lijipeng787), [nemanjaudovic](https://github.com/nemanjaudovic), [Zohaib Moti](https://github.com/zohaibm-amd), [Micah Williamson](https://github.com/micah-wil), [Matthias Gehre](https://github.com/mgehre-amd), [Andreas Karatzas](https://github.com/AndreasKaratzas), and [James E T Smith](https://github.com/jamesETsmith).
- **Open models & quantization:** Qwen and [David Birks](https://github.com/dbirks).

---

## Appendix: How We Measured

<details class="radeon-fold" markdown="1">
<summary>Show machines, setup and full results</summary>

<div class="table-wrap"><table>
<thead><tr><th>Machine</th><th>GPU &amp; memory</th><th>Host CPU / RAM</th><th>OS &amp; kernel</th></tr></thead>
<tbody>
<tr><td><strong><code>2× R9700</code></strong></td><td><code>2× Radeon AI PRO R9700</code> (<code>gfx1201</code>, <code>32 GB</code>, <code>64 CUs</code> each)</td><td>Xeon w7-3565X, <code>251.3 GiB</code></td><td>Fedora 45, Linux <code>7.3.6</code></td></tr>
<tr><td><strong><code>2× RX 7900 XTX</code></strong></td><td><code>2× Radeon RX 7900 XTX</code> (<code>gfx1100</code>, <code>24 GB</code>, <code>96 CUs</code> each)</td><td>Ryzen 7 9700X, <code>61.4 GiB</code></td><td>Ubuntu 26.04.1, Linux <code>7.0.0</code></td></tr>
<tr><td><strong>Strix Halo</strong></td><td><code>Radeon 8060S</code> (<code>gfx1151</code>, <code>40 CUs</code>, unified memory)</td><td>Ryzen AI Max+ 395, <code>124.9 GiB</code></td><td>Fedora 44, Linux <code>7.2.13</code></td></tr>
</tbody></table></div>

<ul>
<li><strong>Image &amp; versions:</strong> <code>vllm/vllm-openai-rocm:nightly</code>, index digest <code>sha256:46ec9cdee83e7dc01e7557d38f3e1923e149c93bd968446f8d3abf0c1de002c1</code> (amd64 manifest <code>sha256:b95fb88d…</code>); vLLM <code>0.35.0rc1.dev342+gc0e35334b</code>; PyTorch <code>2.14.0+rocm10.1.0</code>, HIP <code>7.16.26385</code>, Triton <code>3.8.0+git669b31ac</code>, amd-aiter <code>0.1.30.post2</code>. All main server benchmarks, per-backend traces, code references, and line numbers refer to this image unchanged across all three machines (the hardware and setup measurements cited as <sup class="cite">[<a href="#src-12">12</a>]</sup> use an earlier image, <code>vLLM 0.35.0rc1.dev208+g9bf392079</code>). Strix Halo support for <code>ROCM_OCTAVE</code> (<a href="https://github.com/vllm-project/vllm/pull/65696" rel="noopener noreferrer" target="_blank">PR #65696</a>) was merged after commit <code>c0e35334</code>, so <code>ROCM_OCTAVE</code> results here cover R9700 and RX 7900 XTX; readers with a Strix Halo can try <code>ROCM_OCTAVE</code> with a newer image. Later versions may behave differently <sup class="cite">[<a href="#src-2">2</a>]</sup><sup class="cite">[<a href="#src-3">3</a>]</sup>.</li>
<li><strong>Models:</strong> <code>Qwen/Qwen3.8-27B-FP8</code> @ <code>c3a462cc</code>; <code>dbirks/Qwen3.8-27B-W4A16-AutoRound</code> @ <code>1f05c441</code> (compressed-tensors, group size 128, symmetric).</li>
<li><strong>Server flags:</strong> all machines: <code>--max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 8192 --load-format safetensors --kernel-config.enable_rocm_segmented_attn_autotune=False</code> (the last flag repeats the default), with a pinned model revision. R9700: <code>--tensor-parallel-size 2 --gpu-memory-utilization 0.92 --kv-cache-dtype fp8</code>. RX 7900 XTX: <code>--tensor-parallel-size 2 --gpu-memory-utilization 0.9</code>, 16-bit KV cache. Strix Halo: <code>--tensor-parallel-size 1 --gpu-memory-utilization 0.8</code>, 16-bit KV cache. Prefix caching is off for random prompts, traces and capacity runs, and on for GuideLLM and the agent replay. GuideLLM and agent-replay servers also pass <code>--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --mm-encoder-tp-mode data</code>. Capacity runs add <code>--kv-cache-memory-bytes 8589934592</code>.</li>
<li><strong>Random prompts:</strong> 4 warmups and 32 measured requests per case, one run, <code>256</code> output tokens, temperature 0, <code>--ignore-eos</code>. Warmups and health probes are excluded. Values are single-run results. Seed <code>20260715</code>.</li>
<li><strong>GuideLLM:</strong> <code>0.7.3</code>, seed <code>20260715</code>, eight turns, <code>2,048</code> new prompt tokens and <code>512</code> output tokens per turn, concurrency 1 and 8.</li>
<li><strong>Agent replay:</strong> <code>agentperf-local</code> 0.3.4, suite <code>agentperf-local-attached</code> (digest <code>sha256:7d9b1dae…</code>), 168 turns from eight tasks, one at a time, 65,536-token context, temperature 0.7, top-p 0.8, top-k 20, exact recorded output lengths, tool calls not executed, prefix caching on with a separate cache namespace per run, R9700 only.</li>
<li><strong>Backend check:</strong> a backend's results are included only if it runs its own kernels on that machine, and every backend and machine pair in this post passes. In every run, the server selected the requested backend. On Strix Halo, <code>ROCM_RDNA_ATTN</code> handled every prefill and decode call with its own kernels, with 784-token KV pages. <code>ROCM_OCTAVE</code> ran its native kernels on R9700 and RX 7900 XTX.</li>
<li><strong>Kernel tracing:</strong> <code>rocprofv3 --kernel-trace</code> on post-warmup <code>32K</code> concurrency-1 runs; end-to-end numbers come from separate runs without the profiler.</li>
<li><strong>Sharing isolation:</strong> direct calls to the <code>ROCM_SEGMENTED_ATTN</code> kernel, packed (<code>G = 6</code>) against unpacked (<code>G = 1</code>), same tile settings for both, five warmup runs and the median of ten GPU-event timings, outputs checked to match; run inside the main image on an idle GPU. Hardware cache counters were not usable for this check: with the earlier setup image, <code>rocprofv3 --pmc</code> with <code>FETCH_SIZE</code> aborted on <code>gfx1100</code> <sup class="cite">[<a href="#src-12">12</a>]</sup>, so the check relies on timing.</li>
<li><strong>Memory bandwidth probe:</strong> 512 MiB FP32 HIP read and copy test, larger than the Infinity Cache; measured once per machine, independent of the vLLM image <sup class="cite">[<a href="#src-12">12</a>]</sup>.</li>
<li><strong>Startup probe:</strong> after each server start on the two-GPU machines, five requests at 2K concurrency 1; the server is restarted if TPOT is about 20 ms above the backend's first probe. On a virtualized R9700 host used for earlier runs, some boots added about 35 ms per step because small kernels took at least about 19.7 µs each <sup class="cite">[<a href="#src-12">12</a>]</sup>. Probes are excluded from results. No server in this post needed a restart after its startup probe.</li>
<li><strong>Segmented autotune:</strong> off in all runs. Off is the default in both images used here (<code>vllm 0.35.0rc1.dev342+gc0e35334b</code> for the results and <code>dev208+g9bf392079</code> for the setup measurements). On RX 7900 XTX with the setup image, turning it on raised startup from 97 to 589 s (+492 s) and left steady-state 32K TPOT unchanged (19.18 → 19.12 ms, off → on) <sup class="cite">[<a href="#src-12">12</a>]</sup>.</li>
<li><strong>Full random-prompt matrix:</strong> the tables below list every case on each machine: five backends, two prompt lengths (2K and 32K) and four concurrencies (1, 2, 4 and 8). Each cell gives TPOT (ms) / TTFT (s) / output throughput (tok/s). Strix Halo runs <code>ROCM_RDNA_ATTN</code> in place of <code>ROCM_OCTAVE</code>.</li>
</ul>

<details class="matrix-details"><summary><strong>2× R9700 (gfx1201)</strong></summary>
<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>Prompt</th><th>Concurrency 1</th><th>Concurrency 2</th><th>Concurrency 4</th><th>Concurrency 8</th></tr></thead>
<tbody>
<tr><td rowspan="2"><code>ROCM_ATTN</code></td><td>2K</td><td>40.7 / 0.54 / 23.4</td><td>44.2 / 0.85 / 42.2</td><td>47.1 / 1.79 / 74.1</td><td>53.1 / 2.84 / 124.9</td></tr>
<tr><td>32K</td><td>108.4 / 14.54 / 6.1</td><td>141.3 / 22.96 / 8.7</td><td>264.3 / 34.46 / 10.0</td><td>513.3 / 47.59 / 11.4</td></tr>
<tr><td rowspan="2"><code>TRITON_ATTN</code></td><td>2K</td><td>37.1 / 0.54 / 25.6</td><td>40.7 / 0.85 / 45.6</td><td>43.4 / 1.79 / 79.6</td><td>49.7 / 2.83 / 131.8</td></tr>
<tr><td>32K</td><td>38.0 / 10.78 / 12.5</td><td>62.3 / 16.11 / 16.0</td><td>125.4 / 22.20 / 18.9</td><td>269.9 / 29.25 / 20.8</td></tr>
<tr><td rowspan="2"><code>ROCM_SEGMENTED_ATTN</code></td><td>2K</td><td>36.7 / 0.54 / 25.9</td><td>40.0 / 0.85 / 46.3</td><td>44.1 / 1.50 / 80.4</td><td>49.3 / 2.82 / 132.8</td></tr>
<tr><td>32K</td><td>38.1 / 10.41 / 12.7</td><td>61.8 / 15.58 / 16.3</td><td>124.3 / 21.53 / 19.2</td><td>265.3 / 28.29 / 21.3</td></tr>
<tr><td rowspan="2"><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>2K</td><td>37.9 / 0.54 / 25.1</td><td>41.7 / 0.85 / 44.5</td><td>44.7 / 1.78 / 77.7</td><td>51.2 / 2.74 / 129.6</td></tr>
<tr><td>32K</td><td>42.4 / 9.74 / 12.4</td><td>66.2 / 14.56 / 16.3</td><td>129.6 / 19.42 / 19.5</td><td>269.9 / 25.00 / 21.8</td></tr>
<tr><td rowspan="2"><code>ROCM_OCTAVE</code></td><td>2K</td><td>37.9 / 0.54 / 25.1</td><td>40.9 / 0.85 / 45.3</td><td>43.8 / 1.79 / 79.1</td><td>49.9 / 2.83 / 131.6</td></tr>
<tr><td>32K</td><td>38.5 / 9.64 / 13.2</td><td>60.2 / 14.39 / 17.2</td><td>117.7 / 19.81 / 20.5</td><td>246.5 / 26.19 / 23.0</td></tr>
</tbody></table></div>
</details>

<details class="matrix-details"><summary><strong>2× RX 7900 XTX (gfx1100)</strong></summary>
<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>Prompt</th><th>Concurrency 1</th><th>Concurrency 2</th><th>Concurrency 4</th><th>Concurrency 8</th></tr></thead>
<tbody>
<tr><td rowspan="2"><code>ROCM_ATTN</code></td><td>2K</td><td>21.7 / 1.03 / 39.0</td><td>26.2 / 1.58 / 61.9</td><td>29.1 / 3.36 / 95.0</td><td>45.9 / 5.40 / 119.7</td></tr>
<tr><td>32K</td><td>93.2 / 20.98 / 5.7</td><td>165.1 / 25.16 / 7.6</td><td>308.0 / 37.08 / 8.9</td><td>560.1 / 72.17 / 9.3</td></tr>
<tr><td rowspan="2"><code>TRITON_ATTN</code></td><td>2K</td><td>17.0 / 1.02 / 47.8</td><td>21.4 / 1.57 / 72.8</td><td>24.6 / 3.34 / 106.4</td><td>41.5 / 5.37 / 128.4</td></tr>
<tr><td>32K</td><td>18.6 / 19.43 / 10.6</td><td>60.5 / 29.15 / 11.5</td><td>181.5 / 38.57 / 12.1</td><td>422.4 / 58.13 / 12.2</td></tr>
<tr><td rowspan="2"><code>ROCM_SEGMENTED_ATTN</code></td><td>2K</td><td>17.0 / 1.02 / 47.7</td><td>21.7 / 1.57 / 72.1</td><td>24.7 / 3.34 / 106.3</td><td>41.6 / 5.38 / 128.1</td></tr>
<tr><td>32K</td><td>19.2 / 18.97 / 10.7</td><td>61.3 / 28.54 / 11.6</td><td>196.7 / 38.58 / 11.5</td><td>421.6 / 58.07 / 12.2</td></tr>
<tr><td rowspan="2"><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>2K</td><td>17.4 / 1.02 / 47.0</td><td>22.2 / 1.57 / 70.8</td><td>25.4 / 3.33 / 104.3</td><td>42.6 / 5.27 / 127.0</td></tr>
<tr><td>32K</td><td>19.7 / 20.18 / 10.2</td><td>63.4 / 30.25 / 11.0</td><td>188.1 / 40.35 / 11.6</td><td>438.6 / 60.30 / 11.8</td></tr>
<tr><td rowspan="2"><code>ROCM_OCTAVE</code></td><td>2K</td><td>17.4 / 1.03 / 46.7</td><td>22.0 / 1.58 / 71.2</td><td>26.9 / 2.85 / 105.3</td><td>41.9 / 5.31 / 128.1</td></tr>
<tr><td>32K</td><td>19.4 / 19.12 / 10.6</td><td>61.2 / 28.58 / 11.6</td><td>179.6 / 37.67 / 12.3</td><td>443.1 / 49.26 / 12.6</td></tr>
</tbody></table></div>
</details>

<details class="matrix-details"><summary><strong>Strix Halo (gfx1151)</strong></summary>
<div class="table-wrap"><table>
<thead><tr><th>Backend</th><th>Prompt</th><th>Concurrency 1</th><th>Concurrency 2</th><th>Concurrency 4</th><th>Concurrency 8</th></tr></thead>
<tbody>
<tr><td rowspan="2"><code>ROCM_ATTN</code></td><td>2K</td><td>77.8 / 5.03 / 10.3</td><td>89.1 / 7.76 / 16.8</td><td>110.7 / 25.32 / 19.1</td><td>181.6 / 45.56 / 22.3</td></tr>
<tr><td>32K</td><td>137.1 / 182.86 / 1.18</td><td>665.0 / 254.14 / 1.21</td><td>1,917.8 / 317.64 / 1.27</td><td>4,624.9 / 484.25 / 1.23</td></tr>
<tr><td rowspan="2"><code>TRITON_ATTN</code></td><td>2K</td><td>75.6 / 5.42 / 10.4</td><td>90.7 / 8.35 / 16.3</td><td>116.3 / 27.29 / 18.0</td><td>195.1 / 49.11 / 20.7</td></tr>
<tr><td>32K</td><td>103.0 / 397.90 / 0.60</td><td>989.6 / 576.51 / 0.62</td><td>3,860.3 / 649.42 / 0.63</td><td>8,932.1 / 942.52 / 0.64</td></tr>
<tr><td rowspan="2"><code>ROCM_SEGMENTED_ATTN</code></td><td>2K</td><td>74.1 / 4.57 / 10.9</td><td>85.6 / 7.07 / 17.7</td><td>107.4 / 24.16 / 19.9</td><td>174.9 / 43.59 / 23.2</td></tr>
<tr><td>32K</td><td>82.9 / 154.40 / 1.46</td><td>413.5 / 240.45 / 1.48</td><td>1,510.3 / 288.57 / 1.52</td><td>3,622.9 / 406.96 / 1.54</td></tr>
<tr><td rowspan="2"><code>ROCM_AITER_UNIFIED_ATTN</code></td><td>2K</td><td>75.0 / 4.63 / 10.8</td><td>87.4 / 7.14 / 17.4</td><td>109.9 / 24.68 / 19.4</td><td>178.5 / 44.58 / 22.7</td></tr>
<tr><td>32K</td><td>85.3 / 156.04 / 1.44</td><td>411.5 / 230.93 / 1.52</td><td>1,492.1 / 272.86 / 1.57</td><td>3,547.8 / 384.99 / 1.59</td></tr>
<tr><td rowspan="2"><code>ROCM_RDNA_ATTN</code></td><td>2K</td><td>73.7 / 4.55 / 11.0</td><td>85.8 / 7.50 / 17.4</td><td>106.6 / 23.71 / 20.1</td><td>182.0 / 45.53 / 22.3</td></tr>
<tr><td>32K</td><td>82.1 / 150.71 / 1.49</td><td>391.9 / 225.09 / 1.58</td><td>1,408.4 / 267.79 / 1.63</td><td>3,482.4 / 360.53 / 1.64</td></tr>
</tbody></table></div>
</details>

</details>

---

## Sources

<details class="radeon-fold" markdown="1">
<summary>Show all 13 sources</summary>

<ol>
<li id="src-1"><strong>ROCm Blog (2026-12-04):</strong> <a href="https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html" rel="noopener noreferrer" target="_blank"><em>Octave KV: A Native 3-bit KV Cache for AMD GPUs in vLLM</em></a>.</li>
<li id="src-2"><strong>Upstream <code>vllm-project/vllm</code></strong> @ <code>c0e35334</code>: <code>vllm/platforms/rocm.py</code>, <code>vllm/config/cache.py</code>, <code>vllm/v1/attention/ops/segmented_attention.py</code>, <code>segmented_attention_config.py</code>, <code>rocm_segmented_attn.py</code>, <code>rocm_rdna_attn.py</code>, <code>csrc/rocm/rdna_decode_attn.cu</code>, <code>csrc/rocm/rdna_prefill_attn.cu</code>, <code>vllm/v1/attention/ops/rocm_octave.py</code>, <code>csrc/attention/octave_format.cuh</code>, <code>octave_prefill_rdna3.cu</code>, <code>octave_rdna4/prefill.hip</code>, <code>octave_rdna4/prefix.hip</code>.</li>
<li id="src-3"><strong>Upstream <code>ROCm/aiter</code></strong> @ <code>0.1.30.post2</code>: <code>aiter/ops/triton/attention/unified_attention.py</code>, <code>unified_attention_utils.py</code>, <code>configs/aiter/gfx1201/DEFAULT.json</code>.</li>
<li id="src-4"><strong><a href="https://github.com/vllm-project/vllm/pull/60418" rel="noopener noreferrer" target="_blank">vLLM PR #60418</a> (<code>@nemanjaudovic</code>, merged <code>2026-11-03</code>):</strong> Tuned <code>TRITON_ATTN</code> configs; <code>TRITON_ATTN</code> ahead of <code>ROCM_ATTN</code> on <code>gfx1100</code> and <code>gfx1201</code>.</li>
<li id="src-5"><strong><a href="https://github.com/vllm-project/vllm/pull/69521" rel="noopener noreferrer" target="_blank">vLLM PR #69521</a> (<code>@lijipeng787</code>, merged <code>2026-12-03</code>):</strong> <code>gfx115x</code> 16-token tiles for wide heads in <code>kernel_paged_attention_2d</code>.</li>
<li id="src-6"><strong><a href="https://github.com/vllm-project/vllm/pull/67445" rel="noopener noreferrer" target="_blank">vLLM PR #67445</a> (<code>@roberteg16</code>):</strong> <code>ROCM_RDNA_ATTN</code> on <code>gfx1150..gfx1153</code> and default priority on <code>gfx115x</code>. Open as of 2026-12-08.</li>
<li id="src-7"><strong><a href="https://github.com/vllm-project/vllm/pull/59132" rel="noopener noreferrer" target="_blank">vLLM PR #59132</a> (<code>@big-yellow-duck</code>, merged <code>2026-10-06</code>):</strong> <code>ROCM_SEGMENTED_ATTN</code> for RDNA 3, RDNA 3.5 and RDNA 4. Split and merge code: <code>vllm/v1/attention/ops/segmented_attention.py</code>, lines 374–398 and 429–436.</li>
<li id="src-8"><strong><a href="https://github.com/vllm-project/vllm/pull/63383" rel="noopener noreferrer" target="_blank">vLLM PR #63383</a> (<code>@roberteg16</code>, merged <code>2026-11-11</code>):</strong> <code>ROCM_RDNA_ATTN</code> single-launch decode attention for <code>gfx1151</code> (with <a href="https://github.com/vllm-project/vllm/pull/67344" rel="noopener noreferrer" target="_blank">PR #67344</a>, <code>@zohaibm-amd</code>, 16-token KV blocks).</li>
<li id="src-9"><strong><a href="https://github.com/vllm-project/vllm/pull/59774" rel="noopener noreferrer" target="_blank">vLLM PR #59774</a> (<code>@JartX</code>, merged <code>2026-10-26</code>):</strong> Native 3-bit <code>ROCM_OCTAVE</code> KV cache (RDNA 3, <code>gfx1100</code>).</li>
<li id="src-10"><strong><a href="https://github.com/vllm-project/vllm/pull/67844" rel="noopener noreferrer" target="_blank">vLLM PR #67844</a> (<code>@big-yellow-duck</code>, merged <code>2026-11-29</code>) &amp; <a href="https://github.com/vllm-project/vllm/pull/70859" rel="noopener noreferrer" target="_blank">PR #70859</a> (<code>@micah-wil</code>, merged <code>2026-11-30</code>):</strong> Native <code>ROCM_OCTAVE</code> on RDNA 4 and a build fix.</li>
<li id="src-11"><strong><a href="https://github.com/vllm-project/vllm/pull/65696" rel="noopener noreferrer" target="_blank">vLLM PR #65696</a> (<code>@wildwestoat</code>, merged <code>2026-12-06</code>):</strong> Native <code>ROCM_OCTAVE</code> on Strix Halo (<code>gfx1151</code>); merged after the image used in this post.</li>
<li id="src-12"><strong>Hardware and setup measurements (<code>vllm 0.35.0rc1.dev208+g9bf392079</code>, <code>sha256:bb3c4f05…</code>, 2026-12-06/07):</strong> memory bandwidth probes on all three machines, segmented autotune startup timing, the <code>rocprofv3 --pmc</code> counter check, and the R9700 slow-boot analysis. Different image from the main results; used here only for methods, hardware bandwidth and setup choices.</li>
<li id="src-13"><strong>AMD HIP documentation:</strong> <a href="https://rocm.docs.amd.com/projects/HIP/en/develop/how-to/hip_rtc.html#cu-mode-vs-wgp-mode" rel="noopener noreferrer" target="_blank"><em>CU mode vs WGP mode</em></a>. On RDNA GPUs, a work group runs on one CU (CU mode) or on a pair of CUs (WGP mode).</li>
</ol>

</details>

<p class="table-note"><em>AMD, the AMD Arrow logo, Radeon, RDNA, Ryzen, ROCm, Infinity Cache, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.</em></p>

</div>

<script src="/assets/js/radeon-attention.js" defer></script>
