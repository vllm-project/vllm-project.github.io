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

![Online SID retrieval architecture showing the proxy and nearline fallback, a C++ batcher dispatching work to GPU workers, local and shared caches, and a sidecar for model and catalog updates.](/assets/figures/vllm-gr-production-serving/online_serving.png)

*Figure 1. The proxy routes each request to a serving replica. A result-cache hit at the C++ Batcher returns candidates and scores immediately. On a miss, an available GPU worker takes the batch. In the serving preview, workers can also restore prefix KV blocks from shared host memory.*

- Explain the two routing decisions. The Proxy uses consistent hashing to preserve user affinity and bounded spillover to route around overloaded replicas. At the selected replica, available GPU workers take ready batches from the Batcher's queue. Explain the overload signal, eligible spillover destinations, and spillover budget alongside the request flow.

## 3. Key Designs for Online Serving

For each design, start with the production constraint, explain how the stack handles it, and identify where it was evaluated. Introduce shared host KV as part of our vLLM-GR serving preview and label its replay results accordingly.

### 3.1 A Low-Overhead Serving Path

- Follow requests and responses across the C++ Batcher and vLLM-GR interface. Explain the protocol and payload choices that reduce serialization, Python object creation, and memory copies.
- Show the packed binary payload, C++ buffer ownership, NumPy buffer views, and the return path for candidate IDs and scores. Mark where code reads existing buffers directly and where it still serializes or copies data.

### 3.2 Caching Across the Serving Stack

- Start at the Batcher's result cache. A hit returns the full candidate list and bypasses batching and inference. On a miss, the selected vLLM-GR worker checks its local GPU prefix KV cache first.
- Show how the serving preview checks shared host RAM for additional matching prefix blocks and restores them to GPU memory. A worker can reuse a prefix from a request previously handled by another GPU on the same host. The worker computes the remaining prompt tokens and runs beam search.
- Report result-cache hits as a share of requests and prefix-cache hits as a share of prompt tokens. Specify the denominator for each GPU and host KV metric.

### 3.3 Efficient Batching and Overload Protection

- Follow a result-cache miss into the Batcher. Describe how partial deserialization lets the Batcher read the SID fields it needs directly from the Thrift payload. Explain what triggers dispatch, how an available worker picks up the batch, and how results are returned to individual callers.
- Show the trade-off between larger batches and queueing delay. Describe the queue capacity, wait budgets, and overload responses that bound admitted work and queueing time.
- Connect Batcher admission to Proxy spillover. The Proxy redistributes traffic within its spillover budget, while the Batcher caps the work each replica accepts.

### 3.4 Live Model and Catalog Updates

- Walk through checkpoint and catalog Trie updates separately. Explain when a worker pauses admission, drains in-flight work, applies an update, and resumes serving.
- Show how model and catalog versions govern result-cache reuse and when a change invalidates prefix KV. Describe what callers can observe during a rolling update when old and new versions coexist.

## 4. Performance Impact

- Open with a production-traffic replay showing offered and successful QPS, P99 latency, and overload rate across load levels. Label the traffic entry point, warm-up and measurement windows, and whether each run used the production configuration or the serving preview.
- Use a matched GPU-only versus GPU-plus-shared-host KV comparison with the Batcher and result-cache policy held fixed. Show successful QPS with and without result-cache hits, server-side P99 latency, and available prefix-hit metrics.
- Measure serving-path encoding and decoding costs and end-to-end latency with the same engine and request shapes. For routing, compare replica load skew, spillover, cache reuse, and tail latency in replays that enter through the Proxy.
- Use a stepped load replay to show batch sizes, queue-wait P99, and overload responses during the transition and at steady state. Attribute gains to individual designs where there is a matched comparison.
