---
layout: post
title: "Bringing vLLM-GR to Product Recommendations on TikTok"
summary: "  How a production SID retrieval service uses vLLM-GR with consistent hashing and bounded spillover, efficient batching with overload protection, a low-
  overhead serving path, GPU and shared host KV caching, and live model and catalog updates."
tags:
  - generative-recommendation
  - consistent hashing
  - GPU and shared host KV caching
---

*Draft outline*

## 1. The Recommendation Workload and Model

- Introduce product recommendations across TikTok's commerce surfaces, including the shop tab, short videos, and livestreams. Explain where candidate retrieval fits in the recommendation flow and what it passes to downstream ranking.
- Introduce the generative retrieval model through one request. The model takes a user's interaction history and request context, then uses catalog-constrained beam search to return scored product candidates represented as semantic IDs (SIDs).
- Summarize the serving shape: long user histories, short SID sequences, wide beam search, and repeated requests from the same user. Use those properties to explain the latency budget and motivate the architecture in Section 2. Include the model and serving dimensions that can be published.

## 2. The Production Serving Architecture

- Trace a request in one architecture diagram: `Client → Proxy → C++ Batcher → vLLM-GR workers`. Show the Batcher's cached-result response path, each worker's GPU KV cache, and the host KV pool shared by workers on the same machine.
- Mark which components come from public vLLM-GR and which belong to the production integration. Show model and catalog updates on a separate path and explain them in Section 7.

## 3. Caching Across the Serving Stack

- Follow the lookup order. A Batcher result-cache hit returns the complete candidate list. On a miss, the worker first checks its local GPU prefix cache and then looks for additional matching prefix blocks in the shared host KV cache.
- Explain what each hit saves. A result-cache hit bypasses GPU inference. A KV hit skips prefill for the matching prefix. A host hit restores KV to the GPU before the worker computes the remaining prompt tokens and runs beam search.
- Illustrate why host sharing matters. A worker can reuse a user's prefix even when an earlier request ran on a different GPU on the same host.

## 4. Consistent Hashing with Bounded Spillover

- Explain the locality and load trade-off. Routing the same user's requests to the same Batcher improves opportunities for result and prefix KV reuse. A fixed placement can still concentrate traffic on a few replicas.
- Describe the Proxy's two steps. Consistent hashing picks a primary replica. When that replica is overloaded, the Proxy can spill requests to a bounded set of alternatives within a traffic budget. Explain the load signal, candidate selection, and budget.
- Distinguish Proxy routing from worker dispatch. The Proxy selects a Batcher. Available GPU worker senders take ready batches from the Batcher's shared queue. This is why sharing host KV across GPUs still helps when requests preserve Batcher affinity.

## 5. A Low-Overhead Serving Path

- Follow the request and response through the online path. Briefly introduce the original JSON over HTTP path, then show how the protocol and data layout changes reduce encoding, decoding, Python object creation, and memory copies.
- Explain the packed binary payloads, NumPy buffer views, and how candidate IDs and scores make it back to the caller.
- Use a data-path diagram to label where the implementation reads an existing buffer directly and where serialization or copying still occurs.

## 6. Efficient Batching and Overload Protection

- Start when a request misses the result cache and enters the Batcher queue. Explain what triggers a batch, how an available worker takes it, and how batched results are split back into individual responses.
- Show the trade-off between collecting a larger batch and spending the request's latency budget in the queue. Explain how queue capacity, queue-wait budgets, and overload responses bound that wait.
- Clarify how the two overload controls work together. Proxy spillover redirects traffic away from overloaded replicas. Batcher admission and queue limits bound how much work each replica accepts.

## 7. Live Model and Catalog Updates

- Walk through model weight updates and catalog updates separately. Explain which operations require the worker to stop admitting work and drain, and which can run while the service continues to accept traffic.
- Explain how checkpoint and catalog Trie versions govern result-cache reuse, and which changes invalidate prefix KV.
- Use a rolling update to illustrate readiness, removal from routing, update, and resumption. Describe what can happen to result freshness while old and new versions coexist.

## 8. Performance Impact

Start with a production-traffic replay showing offered QPS, successful QPS, P99 latency, and the overload rate. Label the traffic entry point for every experiment. Use matched comparisons to explain the effect of each design.

| Design | What to measure |
| --- | --- |
| Consistent hashing with bounded spillover | Compare routing policies at the Proxy entry point. Measure replica load skew, spillover rate, cache reuse, and tail latency. |
| Low-overhead serving path | Hold the engine and request shape fixed. Compare encode and decode cost, object creation and copies, then measure end-to-end latency. |
| Shared host KV cache | Compare HBM-only with HBM plus shared Host RAM while keeping the Batcher and result-cache policy fixed. Report total successful QPS, successful QPS excluding result-cache hits, and server-side P99. |
| Efficient batching and overload protection | Report observed batch sizes, queue-wait P99, and overload responses. Separate the transition after a load increase from steady-state behavior. |

Lead with the existing Host RAM comparison. Use the 600 QPS ramp as a second example to show how queueing and overload change after a load step. Attribute gains to individual designs where there is a matched comparison.
