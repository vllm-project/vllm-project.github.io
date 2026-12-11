---
layout: post
title: "Building and Deploying vLLM-GR for Real-Time Product Recommendations on TikTok"
summary: "How a production SID retrieval service uses vLLM-GR with consistent hashing and bounded spillover, efficient batching with overload protection, a low-overhead serving path, GPU and shared host KV caching, and live model and catalog updates."
tags:
  - generative-recommendation
  - consistent hashing
  - GPU and shared host KV caching
---

*Draft outline*

The vLLM-GR announcement introduced the engine’s core design. Here, we share how we deployed vLLM-GR in TikTok’s real-time product recommendation pipeline, where candidate retrieval runs under a tight latency budget. We cover the serving decisions that went into the deployment and what we learned from replaying production traffic. [vLLM-GR announcement](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement)

## 1. The Recommendation Workload on TikTok

- Introduce product recommendations across the shop tab, short videos, and livestreams. Show where candidate retrieval fits before downstream ranking.
- Follow one generative retrieval request. The model uses a user's interaction history and request context to generate scored, catalog-valid product candidates represented as semantic IDs (SIDs).
- Use publishable model and workload dimensions to explain why long histories, short SID sequences, repeat requests, and an evolving catalog matter for online serving.

## 2. The Production Serving Architecture

![Online SID retrieval architecture showing the proxy and nearline fallback, the Batcher dispatching work to GPU workers, local and shared caches, and a sidecar for model and catalog updates.](/assets/figures/vllm-gr-production-serving/online_serving.png)

*Figure 1. Online SID retrieval within a multi-GPU serving replica. The sidecar rolls out model checkpoints and refreshes the catalog trie, as described in Section 3.4.*

The proxy uses consistent hashing on the user ID to select a serving replica. This gives repeat requests a chance to reuse cached results and prefixes on the same host. When the preferred replica’s in-flight request count is high relative to its peers, the proxy can select another replica within its spillover budget. If the Batcher returns an overload response or the RPC fails, the proxy can fall back to candidates precomputed by nearline jobs.

Each replica runs one Batcher and one vLLM-GR worker per GPU. The Batcher returns cached results on a hit and groups cache misses into batches, each served by one available worker. Requests from the same user can reach different GPUs within the replica, where the serving preview lets workers reuse prefix KV blocks through shared host memory.

## 3. Key Designs for Online Serving

For each design, start with the production constraint, explain how the stack handles it, and identify where it was evaluated. Introduce shared host KV as part of our vLLM-GR serving preview and label its replay results accordingly.

### 3.1 A Low-Overhead Serving Path

- Follow requests and responses across the C++ Batcher and vLLM-GR interface. Explain the protocol and payload choices that reduce serialization, Python object creation, and memory copies.
- Show the packed binary payload, C++ buffer ownership, NumPy buffer views, and the return path for candidate IDs and scores. Mark where code reads existing buffers directly and where it still serializes or copies data.

### 3.2 Caching Across the Serving Stack

#### Bounded consistent hashing

A user’s next request often extends the same interaction history by just a few tokens. Routing it back to the same replica lets the model reuse the cached prefix and compute only the new suffix. We use consistent hashing on the user ID to preserve that locality.

A fixed mapping also creates a bottleneck. One replica may receive more traffic or take longer to process its requests. Its queue can grow while other replicas still have capacity. Under a tail-latency target, that hot replica can limit how much traffic the service as a whole can sustain. Our proxy handles this with a second routing decision:

1. **Choose a primary.** Hash the user ID onto the ring. Under normal load, send the request to its primary replica.
2. **Detect a hotspot.** Track in-flight requests per replica. The overload threshold follows the average across replicas, with a floor at low traffic. The further the primary exceeds that threshold, the more likely the proxy is to attempt spillover.
3. **Bound spillover.** Each attempt requires a token. With a 10% budget, 1,000 incoming requests per second replenish 100 tokens per second. Once it obtains a token, the proxy scans a limited number of entries along the ring and sends the request to the first available replica within the load threshold. If no token or eligible replica is available, the primary serves the request.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/hash.png"><img src="/assets/figures/vllm-gr-production-serving/hash.png" width="800" style="max-width: 100%; height: auto;" alt="The proxy maps a user to a hot primary replica and uses a spillover token to select an eligible replica on the hash ring."></a></p>

#### Sharing prefix KV across GPUs

When a user’s behavior sequence and request context are unchanged, the Batcher can return cached candidates and scores for the current model and catalog versions. When the sequence changes, the model generates fresh candidates, but it can still reuse KV for the unchanged prefix.

Pinning each user to one GPU would preserve cache locality, but each GPU would have fewer requests to choose from when forming a batch under the same latency budget. We route users to a replica and let its GPUs draw from a shared queue. A returning user may therefore land on a different GPU. The GPUs in this deployment have no NVLink interconnect, so our serving preview uses host RAM to share prefix KV across workers.

Each GPU keeps hot prefix blocks in HBM. A shared host cache holds complete prefix pages written by workers on the same host. All workers map the same shared-memory segment. A background writer reserves space, copies KV from GPU memory, and commits the reservation once the copy completes. Another worker can then look up the prefix and use the returned offset to locate the page in its own mapping.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/hostram.png"><img src="/assets/figures/vllm-gr-production-serving/hostram.png" width="680" style="max-width: 100%; height: auto;" alt="GPU workers map the same host memory. The cache manager supplies page offsets for reads and writes, and workers transfer KV directly between host memory and HBM."></a></p>

An LLM serving scheduler can queue a KV restore in the background, serve other requests, and reschedule the waiting request once the transfer finishes. For real-time recommendation, that extra scheduling delay counts against the request’s latency budget. Our vLLM-GR scheduler first checks local HBM, then looks up additional contiguous prefix pages in host RAM. It maps their offsets to GPU blocks already assigned to this prefill.

In the example below, page A is already in HBM and pages B and C are in shared RAM. The worker copies KV for B and C one layer at a time on a dedicated CUDA stream. As soon as the first layer’s KV is ready, attention can run on the new suffix while later layers are still transferring. For supported prefill shapes, CUDA Graph replay preserves the same per-layer waits.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.png"><img src="/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.png" width="680" style="max-width: 100%; height: auto;" alt="Page A hits in local HBM. Pages B and C are restored from shared RAM layer by layer while attention runs on the new suffix."></a></p>

#### Serving stability

Caching results and reusing prefix KV increase throughput, but they also make online capacity sensitive to cache hit rates. After an unexpected replica restart, the same incoming traffic can require many more GPU computations: fewer requests hit the result cache, and more prompt tokens need prefill. Queues can grow even if the request rate stays flat.

We handle that pressure at two points. The Batcher bounds queue depth and wait time so admitted requests can complete and repopulate the caches. If the Batcher reports overload or the RPC fails, the proxy can return precomputed nearline candidates when available. It rate-limits those lookups so that a spike in online failures does not overwhelm the nearline store while replicas recover.

### 3.3 Efficient Batching and Overload Protection

#### Efficient batching

The request protocol separates batching metadata from the encoded sample payload. The Batcher deserializes only the metadata and transfers ownership of the payload buffers when forming a batch, avoiding an extra copy. Its own processing time was below 1 ms at P99, excluding queueing and inference.

All GPU workers in a replica share one queue. A batch is ready when it reaches the target size or the oldest request reaches the flush threshold. The first available GPU’s sender takes the batch and waits for the result before taking another, keeping at most one batch in flight per engine.

#### Overload protection

- **LIFO scheduling.** For a latency-sensitive online service, sustainable throughput is bounded by its P99 target and the fraction of requests allowed to time out. Under load, the Batcher takes the newest requests first because they have more time left to finish. This helps sustain successful throughput and limit tail latency.
- **Deadline-aware eviction.** The Batcher reserves time for inference in the upstream timeout budget. It removes requests that exhaust their queue-wait budget and checks deadlines again before dispatch.

Under sustained overload, LIFO scheduling and active eviction help maintain successful QPS and keep both mean and P99 latency stable for successful requests. Without these controls, queueing delays can grow until nearly every request times out.

<p align="center">
  <a href="/assets/figures/vllm-gr-production-serving/batcher-throughput.png"><img src="/assets/figures/vllm-gr-production-serving/batcher-throughput.png" width="48%" alt="Successful QPS by send rate"></a>
  <a href="/assets/figures/vllm-gr-production-serving/batcher-latency.png"><img src="/assets/figures/vllm-gr-production-serving/batcher-latency.png" width="48%" alt="Mean and P99 latency by send rate"></a>
</p>

### 3.4 Live Model and Catalog Updates

Product recommendations need to reflect changes in item availability. A newly listed product should become eligible for retrieval promptly, and an unavailable product should drop out of the candidate set. The catalog and model evolve on different schedules, so we update the catalog trie and model checkpoint independently. The trie constrains which semantic IDs beam search can generate, and the model assigns scores to those candidates.

A sidecar watches for published versions, downloads and validates each update, and applies it to the serving instances in a replica.

- **Model checkpoint.** The sidecar updates instances in rolling groups. Each instance pauses admission, drains in-flight requests, reloads its weights, and resumes serving. The remaining instances continue to handle traffic.
- **Catalog trie.** The sidecar reloads the validated trie online across instances in parallel. Workers can serve requests throughout the catalog refresh.

Old and new versions can briefly coexist during a rollout. Each inference response carries a cache version derived from both the checkpoint and the trie. The Batcher switches its result cache to the version it observes in worker responses. Shared host KV pages are scoped to the checkpoint and KV layout, so a new checkpoint cannot reuse prefixes computed with the previous weights.

<p align="center"><a href="/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg"><img src="/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg" width="680" style="max-width: 100%; height: auto;" alt="Sidecar tasks for rolling checkpoint updates and parallel online trie updates, with pluggable storage and per-instance reload processes."></a></p>

*Each node in the diagram represents one serving instance.*

#### Adapting updates to different deployments

Each task configures three pieces independently. The **file system** discovers and downloads published versions. Our deployment uses HDFS, and other storage systems can supply their own adapter. The **update mode** chooses which instances update together and sets the concurrency of a rolling deployment. The **update process** defines the steps on each instance, such as pausing and draining before a weight reload or applying a trie update online. This lets a deployment change storage backends or rollout policy independently of the resource-specific reload procedure.

## 4. Performance Impact

- Open with a production-traffic replay showing offered and successful QPS, P99 latency, and overload rate across load levels. Label the traffic entry point, warm-up and measurement windows, and whether each run used the production configuration or the serving preview.
- Use a matched GPU-only versus GPU-plus-shared-host KV comparison with the Batcher and result-cache policy held fixed. Show successful QPS with and without result-cache hits, server-side P99 latency, and available prefix-hit metrics.
- Measure serving-path encoding and decoding costs and end-to-end latency with the same engine and request shapes. For routing, compare replica load skew, spillover, cache reuse, and tail latency in replays that enter through the Proxy.
- Use a stepped load replay to show batch sizes, queue-wait P99, and overload responses during the transition and at steady state. Attribute gains to individual designs where there is a matched comparison.
