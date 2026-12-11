---
layout: post
title: "vLLM-GR in Production: Serving OneTrans at TikTok"
summary: "Design choices behind serving OneTrans with vLLM-GR for real-time product retrieval at TikTok."
tags:
  - generative-recommendation
  - production-serving
  - performance
---

In [our first vLLM-GR post](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement), we introduced the engine for generative recommendation. Here we look at the design choices behind serving OneTrans with vLLM-GR in production at TikTok. These include a low-overhead request path, routing that favors prefix cache reuse, and batching with overload protection. We also cover how model weights and the product catalog are updated while the service handles traffic.

## 1. The OneTrans Retrieval Workload

The **OneTrans** Foundation Model powers candidate retrieval for TikTok e-commerce. A single model retrieves all three types of e-commerce content (products, short videos, and livestreams): given a user’s interaction history and the current request context, it returns candidates for downstream ranking.

OneTrans encodes each interaction as context tokens followed by a three-token semantic ID (SID) for the product. A six-layer, decoder-only Transformer learns to predict the next token in this sequence. Optional decision tokens steer retrieval toward objectives such as relevance or discovery.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/onetrans.png"><img src="/assets/figures/vllm-gr-production-serving/onetrans.png" width="800" style="max-width: 100%; height: auto;" alt="OneTrans context and SID tokens, six decoder layers with grouped-query attention and sparse MoE, and the CoT and SID output heads. The 1B model activates four of 32 experts per token."></a></p>

A typical request contains **about 4,000 input tokens**. OneTrans prefills the history once, then runs a wide beam search over just three SID positions to return **roughly 1,000 scored, catalog-valid candidates**.

## 2. The Production Serving Architecture

![Online SID retrieval architecture showing the proxy and nearline fallback, the Batcher dispatching work to GPU workers, local and shared caches, and a sidecar for model and catalog updates.](/assets/figures/vllm-gr-production-serving/online_serving.png)

*Figure 1. Online SID retrieval within a multi-GPU serving replica. The sidecar rolls out model checkpoints and refreshes the catalog trie, as described in Section 3.4.*

The proxy uses consistent hashing on the user ID to select a serving replica. This gives repeat requests a chance to reuse cached results and prefixes on the same host. When the preferred replica’s in-flight request count is high relative to its peers, the proxy can select another replica within its spillover budget. If the Batcher returns an overload response or the RPC fails, the proxy can fall back to candidates precomputed by nearline jobs.

Each replica runs one Batcher and one vLLM-GR worker per GPU. The Batcher returns cached results on a hit and groups cache misses into batches, each served by one available worker. Requests from the same user can reach different GPUs within the replica, where the serving preview lets workers reuse prefix KV blocks through shared host memory.

## 3. Key Designs for Online Serving

### 3.1 A Low-Overhead Serving Path

LLM serving stacks often separate the API frontend from EngineCore to maximize throughput. The frontend can prepare the next batch while the GPU runs the current one, but each batch pays for a round trip between processes. Search and recommendation services need high throughput under a tight tail-latency budget. A retrieval request may carry thousands of token IDs yet generate candidates in just a few decoding steps, so parsing the input and handing it to the engine can take a significant share of that budget.

**Binary inputs.** The HTTP/JSON path materializes token IDs twice: first as a Python list during JSON decoding, then as a contiguous numeric buffer for inference. vLLM-GR’s gRPC interface accepts packed 64-bit token IDs. As shown in the “Request decoding” column below, the frontend creates a NumPy view directly over the received bytes. It passes that view into the batch request without copying the token data or creating a Python object per token. In a single-H20 benchmark with four 4,096-token prompts per batch, switching from the HTTP/JSON baseline to the binary gRPC path reduced P95 client round-trip latency by **16.2 ms**, from 223.1 to 206.9 ms.

**In-process execution.** In our online deployment, the Batcher sends a binary batch directly to a vLLM-GR worker. The worker reads packed SID fields through NumPy views and calls EngineCore in the same process, eliminating the interprocess round trip for request submission and result retrieval.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/serving-path.png"><img src="/assets/figures/vllm-gr-production-serving/serving-path.png" width="800" style="max-width: 100%; height: auto;" alt="HTTP/JSON deserializes tokens into a Python list, serializes, copies and deserializes the IPC payload, then copies list values into a tensor. Binary RPC uses a zero-copy NumPy input view, an in-process EngineCore call and array-based staging. Both paths transfer data to the GPU."></a></p>

### 3.2 Efficient Batching and Overload Protection

#### Efficient batching

The request protocol separates batching metadata from the encoded sample payload. The Batcher deserializes only the metadata and transfers ownership of the payload buffers when forming a batch, avoiding an extra copy. Its own processing time was below 1 ms at P99, excluding queueing time.

All GPU workers in a replica share one queue. A batch is ready when it reaches the target size or the oldest request reaches the flush threshold. The Batcher dispatches each ready batch to the next available GPU worker. Each worker processes one batch at a time.

#### Overload protection

- **LIFO scheduling.** For a latency-sensitive online service, sustainable throughput is bounded by its P99 target and the fraction of requests allowed to time out. Under load, the Batcher takes the newest requests first because they have more time left to finish. This helps sustain successful throughput and limit tail latency.
- **Deadline-aware eviction.** The Batcher reserves time for inference in the upstream timeout budget. It removes requests that exhaust their queue-wait budget and checks deadlines again before dispatch.

Under sustained overload, LIFO scheduling and active eviction help maintain successful QPS and keep both mean and P99 latency stable for successful requests. Without these controls, queueing delays can grow until nearly every request times out.

<p align="center">
  <a href="/assets/figures/vllm-gr-production-serving/batcher-throughput.png"><img src="/assets/figures/vllm-gr-production-serving/batcher-throughput.png" width="48%" alt="Successful QPS by send rate"></a>
  <a href="/assets/figures/vllm-gr-production-serving/batcher-latency.png"><img src="/assets/figures/vllm-gr-production-serving/batcher-latency.png" width="48%" alt="Mean and P99 latency by send rate"></a>
</p>

### 3.3 Caching Across the Serving Stack

#### Bounded consistent hashing

A user’s next request often extends the same interaction history by just a few tokens. Routing it back to the same replica lets the model reuse the cached prefix and compute only the new suffix. We use consistent hashing on the user ID to preserve that locality.

A fixed mapping also creates a bottleneck. One replica may receive more traffic or take longer to process its requests. Its queue can grow while other replicas still have capacity. Under a tail-latency target, that hot replica can limit how much traffic the service as a whole can sustain. Our proxy handles this with a second routing decision:

1. **Choose a primary.** Hash the user ID onto the ring. Under normal load, send the request to its primary replica.
2. **Detect a hotspot.** Track in-flight requests per replica. The overload threshold follows the average across replicas, with a floor at low traffic. The further the primary exceeds that threshold, the more likely the proxy is to attempt spillover.
3. **Bound spillover.** Each attempt requires a token. With a 10% budget, 1,000 incoming requests per second replenish 100 tokens per second. Once it obtains a token, the proxy scans a limited number of entries along the ring and sends the request to the first available replica within the load threshold. If no token or eligible replica is available, the primary serves the request.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/hash.png"><img src="/assets/figures/vllm-gr-production-serving/hash.png" width="800" style="max-width: 100%; height: auto;" alt="The proxy maps a user to a hot primary replica and uses a spillover token to select an eligible replica on the hash ring."></a></p>

#### Sharing prefix KV across GPUs

**Result and prefix reuse.** When a user’s behavior sequence and request context are unchanged, the Batcher can return cached candidates and scores for the current model and catalog versions. When the sequence changes, the model generates fresh candidates, but it can still reuse KV for the unchanged prefix.

**Replica-level routing.** Pinning each user to one GPU would preserve cache locality, but each GPU would have fewer requests to choose from when forming a batch under the same latency budget. We route users to a replica and let its GPUs draw from a shared queue. A returning user may therefore land on a different GPU. The GPUs in this deployment have no NVLink interconnect, so our serving preview uses host RAM to share prefix KV across workers.

**Local HBM and shared host RAM.** Each GPU keeps hot prefix blocks in HBM. A shared host cache holds complete prefix pages written by workers on the same host. All workers map the same shared-memory segment. A background writer reserves space, copies KV from GPU memory, and commits the reservation once the copy completes. Another worker can then look up the prefix and use the returned offset to locate the page in its own mapping.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/hostram.png"><img src="/assets/figures/vllm-gr-production-serving/hostram.png" width="680" style="max-width: 100%; height: auto;" alt="GPU workers map the same host memory. The cache manager supplies page offsets for reads and writes, and workers transfer KV directly between host memory and HBM."></a></p>

**Prefix lookup at scheduling time.** Unlike typical LLM serving, where vLLM can restore KV in the background and reschedule the request when the transfer completes, real-time retrieval has little room for another scheduling round. After checking local HBM, our scheduler blocks only for a brief host-cache lookup to find matching chunk IDs and their offsets. The worker then restores KV asynchronously, layer by layer, during the same prefill.

**Layer-wise asynchronous restore.** In the example below, page A is already in HBM and pages B and C are in shared RAM. The worker copies KV for B and C one layer at a time on a dedicated CUDA stream. As soon as the first layer’s KV is ready, attention can run on the new suffix while later layers are still transferring. For supported prefill shapes, CUDA Graph replay preserves the same per-layer waits.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.png"><img src="/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.png" width="680" style="max-width: 100%; height: auto;" alt="Page A hits in local HBM. Pages B and C are restored from shared RAM layer by layer while attention runs on the new suffix."></a></p>

**Cost of a host RAM hit.** On a single H20, restoring the same number of cached tokens from shared host RAM added **0.10–4.40 ms** to mean EngineCore batch latency compared with a local HBM hit. At a 4K-token history and batch size four, a full prefix hit took 34.90 ms from host RAM and 30.50 ms from HBM, compared with 96.93 ms in a matching historical cold run.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/prefix-cache-latency.png"><img src="/assets/figures/vllm-gr-production-serving/prefix-cache-latency.png" width="800" style="max-width: 100%; height: auto;" alt="Mean EngineCore batch latency on one H20 for 1K and 4K histories and batch sizes one to four. Each panel compares a cold baseline with local HBM and shared host RAM at matching prefix hit rates."></a></p>

#### Serving stability

Caching results and reusing prefix KV improve throughput, but the resulting dependence on cache hit rates can introduce or worsen stability issues, especially after an unexpected replica restart.

Two safeguards keep retrieval available while the caches warm up:

1. **Overload protection at the Batcher.** The Batcher bounds queue depth and wait time so GPU workers can continue serving requests under overload. Each completed batch helps repopulate the caches.
2. **Fallback at the proxy.** When the Batcher rejects a request or an RPC fails, the proxy can return precomputed nearline candidates. It rate-limits fallback lookups to protect the nearline store during recovery.

In a stress test, we restarted the entire service at peak load with fully warmed caches. Together, these safeguards maintained the overall request success rate while the replicas came back online and their caches warmed up as expected.

### 3.4 Live Model and Catalog Updates

As products enter and leave the catalog, the trie that constrains retrieval must stay current. A sidecar validates and applies catalog and model updates independently while the service handles traffic.

- **Model checkpoint.** Instances reload weights in rolling groups. Each group drains in-flight requests and resumes serving with the new weights while the others handle traffic.
- **Catalog trie.** Instances refresh their trie in parallel while continuing to serve requests.

Pluggable file systems, rollout policies, and per-instance update workflows let us adapt the sidecar to different storage backends and deployment setups.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg"><img src="/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg" width="680" style="max-width: 100%; height: auto;" alt="Sidecar tasks for rolling checkpoint updates and parallel online trie updates, with pluggable storage and per-instance reload processes."></a></p>

*Each node in the diagram represents one serving instance.*

## 4. Serving Efficiency in Practice

**GPU utilization and latency.** We replayed production requests against a deployed H20 service. Over a 30-minute window, GPU utilization averaged **86.1%**, SM activity **77.6%**, and Tensor Core activity **56.2%**. Mean request latency was **111 ms**, and P99 was **186 ms**.

**Cache reuse.** Across regions and recommendation surfaces, the Batcher’s result cache serves **30–50% of requests** without running the model. For requests that reach the engine, the prefix cache reuses **35–60% of input tokens**. Assuming similar input lengths for result-cache hits and misses, the two caches together avoid prefill for an estimated **55–80% of input tokens**.

## 5. What’s Next

Some of the designs described here are running in our production branch, and we’re working to bring them into vLLM-GR’s main branch. In the meantime, the OneTrans deployment offers a reference for teams making similar trade-offs around cache locality, batching, and tail latency. We welcome feedback on serving workloads and priorities in the [vLLM-GR Q1 2027 roadmap discussion](https://github.com/vllm-project/vllm-gr/issues/578).
