---
layout: post
title: "vLLM-GR in Production: Serving OneTrans at TikTok"
author: "TikTok-Global E-commerce + vLLM-GR Team"
summary: "Design choices behind serving OneTrans with vLLM-GR for real-time product retrieval at TikTok."
image: /assets/figures/2026-11-24-vllm-gr-announcement/vLLM-GR.jpg
social_image: /assets/figures/2026-11-24-vllm-gr-announcement/vLLM-GR.jpg
tags:
  - generative-recommendation
  - production-serving
  - performance
---

In [our first vLLM-GR post](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement), we introduced the engine for generative recommendation. Here we look at the design choices behind serving OneTrans with vLLM-GR in production at TikTok. These include a low-overhead request path, routing that favors prefix cache reuse, and batching with overload protection. We also cover how model weights and the product catalog are updated while the service handles traffic.

## 1. The OneTrans Retrieval Workload

The **OneTrans** Foundation Model powers candidate retrieval for TikTok e-commerce. A single model retrieves all three types of e-commerce content (products, short videos, and livestreams): given a user’s interaction history and the current request context, it returns candidates for downstream ranking. We use product SID retrieval as the example throughout this post.

OneTrans encodes each interaction as context tokens followed by a three-token semantic ID (SID) for the product. A decoder-only Transformer learns to predict the next token in this sequence. An optional CoT token, supplied by the application, steers retrieval toward objectives such as relevance or discovery.

![OneTrans context and SID tokens, an optional CoT input, decoder layers with grouped-query attention and sparse MoE, and three SID output heads.](/assets/figures/vllm-gr-production-serving/onetrans.svg)

A typical request contains **a few thousand input tokens**. OneTrans prefills the history once, then runs a wide beam search over just three SID positions to return **roughly 1,000 scored, catalog-valid candidates**.

## 2. The Production Serving Architecture

![Online SID retrieval with a multi-GPU serving replica, shared caches, nearline fallback, and a sidecar for model and catalog updates.](/assets/figures/vllm-gr-production-serving/online_serving.svg)

The proxy uses consistent hashing on the user ID to select a serving replica. This gives repeat requests a chance to reuse cached results and prefixes on the same host. When the preferred replica’s in-flight request count is high relative to its peers, the proxy can select another replica within its spillover budget. If the Batcher returns an overload response or the RPC fails, the proxy can fall back to candidates precomputed by nearline jobs.

Each replica runs one Batcher. Each GPU runs one vLLM-GR worker. The Batcher returns cached results on a hit and groups cache misses into batches, each served by one available worker. Requests from the same user can reach different GPUs within the replica, where our production deployment lets workers reuse prefix KV blocks through shared host memory.

## 3. Key Designs for Online Serving

### 3.1 A Low-Overhead Serving Path

LLM serving stacks often separate the API frontend from EngineCore to maximize throughput. The frontend can prepare the next batch while the GPU runs the current one, but each batch pays for a round trip between processes. Search and recommendation services need high throughput under a tight tail-latency budget. A retrieval request may carry thousands of token IDs yet generate candidates in just a few decoding steps, so parsing the input and handing it to the engine can take a significant share of that budget.

**gRPC with packed inputs and outputs.** vLLM-GR reduces overhead in three parts of the serving path.

- **Packed inputs.** The frontend reads packed token IDs through zero-copy NumPy views, avoiding a Python object per token and the subsequent list-to-tensor copy.
- **Packed outputs.** With wide beam search, constructing and serializing a Python object for every candidate is particularly expensive. A batch of four requests with 1,000 candidates each requires 4,000 such objects. vLLM-GR returns token IDs and scores as contiguous binary arrays, avoiding per-candidate object construction and detokenization.
- **Protocol overhead.** The gRPC interface uses Protobuf to carry these arrays as binary fields, avoiding JSON parsing on input and JSON serialization on output.

On a single H20, we benchmarked a randomly initialized Qwen3-MoE model with a batch size of 4, a few thousand input tokens per request, and 1,000 candidates per request. Mean client round-trip latency dropped from **152 ms with HTTP/JSON to 114 ms with gRPC**. We measured from sending the encoded request to receiving the full response. Both paths used a separate EngineCore process.

**In-process execution.** The frontend calls EngineCore directly within the same process, eliminating the interprocess round trip for request submission and result retrieval. We estimate that this saves an additional **2 ms in mean latency**.

![HTTP/JSON builds Python lists, sends the batch across processes, copies tokens into a CPU tensor, and serializes one JSON object per candidate. The optimized gRPC path uses NumPy views, an in-process EngineCore call, and packed arrays of token IDs and scores. Both paths transfer inputs to the GPU for prefill and beam search.](/assets/figures/vllm-gr-production-serving/serving-path.svg)

### 3.2 Efficient Batching and Overload Protection

#### Efficient batching

The request protocol separates batching metadata from the encoded sample payload. The Batcher deserializes only the metadata and transfers ownership of the payload buffers when forming a batch, avoiding an extra copy. Its own processing time was below 1 ms at P99, excluding queueing time.

All GPU workers in a replica share one queue. A batch is ready when it reaches the target size or the oldest request reaches the flush threshold. The Batcher dispatches each ready batch to the next available GPU worker. Each worker processes one batch at a time.

#### Overload protection

- **LIFO scheduling.** For a latency-sensitive online service, sustainable throughput is bounded by its P99 target and the fraction of requests allowed to time out. Under load, the Batcher takes the newest requests first because they have more time left to finish. This helps sustain successful throughput and limit tail latency.
- **Deadline-aware eviction.** The Batcher reserves time for inference in the upstream timeout budget. It removes requests that exhaust their queue-wait budget and checks deadlines again before dispatch.

Under sustained overload, LIFO scheduling and active eviction help maintain successful QPS and keep both mean and P99 latency in check for successful requests. Without overload protection, P99 latency deteriorated rapidly in our tests, rendering the service unavailable. As the queue grew, the engine continued processing the oldest requests first, and queueing came to dominate end-to-end latency.

<div markdown="1" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); column-gap: 16px;">

![Successful QPS by send rate](/assets/figures/vllm-gr-production-serving/batcher-throughput.svg)

![Mean and P99 latency by send rate](/assets/figures/vllm-gr-production-serving/batcher-latency.svg)

</div>

*Test setup: 1 proxy, 4 Batchers, and 1 GPU per Batcher. The upstream service enforces a strict timeout in production.*

### 3.3 Caching Across the Serving Stack

#### Bounded consistent hashing

A user’s next request often extends the same interaction history by just a few tokens. Routing it back to the same replica lets the model reuse the cached prefix and compute only the new suffix. We use consistent hashing on the user ID to preserve that locality.

A fixed mapping also creates a bottleneck. One replica may receive more traffic or take longer to process its requests. Its queue can grow while other replicas still have capacity. Under a tail-latency target, that hot replica can limit how much traffic the service as a whole can sustain. Our proxy handles this with a second routing decision:

1. **Choose a primary.** Hash the user ID onto the ring. Under normal load, send the request to its primary replica.
2. **Detect a hotspot.** Track in-flight requests per replica. The overload threshold follows the average across replicas, with a floor at low traffic. The further the primary exceeds that threshold, the more likely the proxy is to attempt spillover.
3. **Bound spillover.** Each attempt requires a token. With a 10% budget, 1,000 incoming requests per second replenish 100 tokens per second. Once it obtains a token, the proxy scans a limited number of entries along the ring and sends the request to the first available replica within the load threshold. If no token or eligible replica is available, the primary serves the request.

![The proxy maps a user to a hot primary replica and uses a spillover token to select an eligible replica on the hash ring.](/assets/figures/vllm-gr-production-serving/hash.svg)

#### Sharing prefix KV across GPUs

**Result and prefix reuse.** When a user’s behavior sequence and request context are unchanged, the Batcher can return cached candidates and scores. When the sequence changes, the model generates fresh candidates, but it can still reuse KV for the unchanged prefix.

**Replica-level routing.** Pinning each user to one GPU would preserve cache locality, but each GPU would have fewer requests to choose from when forming a batch under the same latency budget. We route users to a replica and let its GPUs draw from a shared queue. A returning user may therefore land on a different GPU. In our production deployment, each replica runs on a single host with multiple PCIe GPUs and no NVLink interconnect. We therefore use shared host RAM to make prefix KV accessible across GPU workers.

**Local HBM and shared host RAM.** Each GPU keeps hot prefix blocks in HBM. A shared host cache holds complete prefix pages written by workers on the same host. All workers map the same shared-memory segment. A background writer reserves space, copies KV from GPU memory, and commits the reservation once the copy completes. Another worker can then look up the prefix and use the returned offset to locate the page in its own mapping.

![GPU workers map the same host memory. The cache manager supplies page offsets for reads and writes, and workers transfer KV directly between host memory and HBM.](/assets/figures/vllm-gr-production-serving/hostram.svg)

**Prefix lookup at scheduling time.** Unlike typical LLM serving, where vLLM can restore KV in the background and reschedule the request when the transfer completes, real-time retrieval has little room for another scheduling round. After checking local HBM, our scheduler blocks only for a brief host-cache lookup to find matching chunk IDs and their offsets. The worker then restores KV asynchronously, layer by layer, during the same prefill.

**Layer-wise asynchronous restore.** In the example below, page A is already in HBM and pages B and C are in shared RAM. The worker copies KV for B and C one layer at a time on a dedicated CUDA stream. As soon as the first layer’s KV is ready, attention can run on the new suffix while later layers are still transferring. For supported prefill shapes, CUDA Graph replay preserves the same per-layer waits. To protect asynchronous reads, the manager defers memory reuse for a short grace period after each lookup, even if the page is evicted. vLLM-GR verifies that the transfer completes within the safe window and, in the rare event of a timeout, recomputes the affected prefix.

![Page A hits in local HBM. Pages B and C are restored from shared RAM layer by layer while attention runs on the new suffix.](/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.svg)

**Cost of a host RAM hit.** On a single H20 with 128-token KV pages, restoring the same number of cached tokens from shared host RAM added **0.27–3.85 ms** to mean EngineCore batch latency compared with a local HBM hit. For the longer history at a batch size of four, a full prefix hit reduced latency from 103.83 ms to 37.75 ms with host RAM and 33.91 ms with HBM. Measurements include prefill, beam search decoding (beam widths of 256, 512, and 1,024), and top-k selection.

![Mean EngineCore batch latency on one H20 for histories of 1K and several thousand tokens and batch sizes one to four. Each panel compares a cold baseline with local HBM and shared host RAM at matching prefix hit rates.](/assets/figures/vllm-gr-production-serving/prefix-cache-latency.png)

#### Serving stability

Caching results and reusing prefix KV improve throughput, but the resulting dependence on cache hit rates can introduce or worsen stability issues, especially after an unexpected replica restart.

Two safeguards keep retrieval available while the caches warm up:

1. **Overload protection at the Batcher.** The Batcher bounds queue depth and wait time so GPU workers can continue serving requests under overload. Each completed batch helps repopulate the caches.
2. **Fallback at the proxy.** When the Batcher rejects a request or an RPC fails, the proxy can return precomputed nearline candidates. It rate-limits fallback lookups to protect the nearline store during recovery.

In a stress test, we restarted all serving replicas simultaneously at peak load. The overall request success rate, including nearline fallback responses, remained high throughout recovery. As replicas came back online and caches warmed up, the fallback share dropped from nearly 100% to near zero within a few minutes.

### 3.4 Live Model and Catalog Updates

As products enter and leave the catalog, the trie that constrains retrieval must stay current. A sidecar validates and applies catalog and model updates independently while the service handles traffic.

- **Model checkpoint.** Workers reload weights one at a time. Each worker drains in-flight requests, reloads its weights, and resumes serving while the others handle traffic.
- **Catalog trie.** Workers refresh their trie in parallel while continuing to serve requests. Each worker loads the new trie into a separate buffer, atomically switches to it, and defers reclamation of the old buffer to protect in-flight GPU operations.

Pluggable file systems, rollout policies, and per-worker update workflows let us adapt the sidecar to different storage backends and deployment setups.

<div markdown="1" style="max-width: 560px; margin: 0 auto;">

![Rolling checkpoint updates and parallel online trie updates.](/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg)

</div>

**Cache consistency during updates.** During rolling updates, workers may temporarily run different model versions.

- **Result Cache.** Entries are versioned by both the model checkpoint and trie. A change to either invalidates cached results once the Batcher observes the new version.
- **Local HBM KV Cache.** Each worker clears its local KV cache before reloading weights.
- **Shared Host RAM KV Cache.** KV entries are namespaced by checkpoint version, allowing old and new versions to coexist safely.

## 4. Serving Efficiency in Practice

**GPU utilization.** In a benchmark replaying production requests on H20, GPU utilization averaged **86.1%**, with **77.6% SM activity** and **56.2% Tensor Core activity**. The service stayed within its latency budget. Utilization is typically slightly lower in production because live traffic fluctuates throughout the day.

**Cache reuse.** Across regions and recommendation surfaces, the Batcher’s result cache serves **30–50% of requests** without running the model. For requests that reach the engine, the prefix cache reuses **35–60% of input tokens**. Assuming similar input lengths for result-cache hits and misses, the two caches together avoid prefill for an estimated **55–80% of input tokens**.

## 5. What’s Next

Some of the designs described here (primarily the shared host RAM cache and the Batcher) are running in our production branch, and we’re working to bring them into vLLM-GR’s main branch. In the meantime, the OneTrans deployment offers a reference for teams making similar trade-offs around cache locality, batching, and tail latency. We welcome feedback on serving workloads and priorities in the [vLLM-GR Q1 2027 roadmap discussion](https://github.com/vllm-project/vllm-gr/issues/578).
