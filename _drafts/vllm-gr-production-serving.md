---
layout: post
title: "Bringing vLLM-GR to Product Recommendations on TikTok"
summary: "How a production SID retrieval service uses vLLM-GR with consistent hashing and bounded spillover, a low-overhead serving path, GPU and shared host KV caching, and live model and catalog updates."
tags:
  - generative-recommendation
  - consistent hashing
  - GPU and shared host KV caching
---

*Draft outline*

## 1. The production workload and its latency budget

- Start with a semantic ID (SID) retrieval request. A long user history feeds a short, wide, catalog-constrained search. Repeated requests from the same user often share a prefix, but fresh interactions can change the suffix.
- Set the service objective in successful requests per second and end-to-end P99. Explain how repeated prefill, queueing and CPU request handling can consume the latency budget before or around the GPU work.
- Pick up where the [vLLM-GR announcement](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement) leaves off. The public engine provides a beam session, device-side beam selection, native prefix caching and gRPC. This post follows an online service built around that engine.

## 2. Follow a request through the serving stack

- Figure 1 traces the path from the upstream retrieval client through the Proxy and shared C++ Batcher to the per-GPU vLLM-GR workers. The Batcher calls the workers directly over `GenerateBatch`. Show the result-cache fast path and the shared host KV pool separately.
- Mark the public vLLM-GR runtime and the production integration clearly. The deployment layer owns the Proxy, C++ Batcher, request and response adaptation, process supervision and host-cache packaging. Link engine-side behavior to public source at the reviewed revision where possible.
- Show resource readiness on a separate path. The service prepares the model and catalog, starts the host-cache manager when enabled, and opens the Batcher after the workers are ready.

## 3. Two-stage routing and load balancing

- At the Proxy, hash a stable user key to preserve affinity at the Batcher. Explain why this matters for repeated user histories and result reuse.
- When the primary is overloaded, use bounded spillover. Explain the in-flight load signal, the limited alternate candidates and the overflow budget. Discuss the trade-off between hot-key skew and locality.
- Within a replica, available worker senders take ready batches from a shared queue. Explain the distinction between choosing a Batcher and choosing an available GPU worker. Shared Host RAM lets a worker recover reusable KV even when an earlier request landed on a different GPU.
- Figure 2 compares the primary path and the overload path. For routing claims, use a comparison that enters through the Proxy and report worker skew, overflow rate, cache reuse, successful QPS and P99.

## 4. Deadline-aware batching and the result fast path

- On a valid result-cache hit, return the candidate list without involving a GPU worker. On a miss, form a microbatch and dispatch it to an available worker. Describe the batch size and time triggers and discuss token or compute budgets where the deployment uses them.
- Explain how queue limits, deadlines and worker readiness bound waiting. Separate queue-full and queue-expiry errors from transport errors in the measurements.
- Show how mixed requested result counts are handled within one worker RPC and how outputs are demultiplexed. Measure the trade-off between time spent waiting and the efficiency gained by batching.

## 5. Tiered caching and result freshness

- Figure 3 follows the outcomes: a Batcher result-cache hit returns a complete response, a GPU HBM hit reuses native prefix KV, and a shared Host RAM hit restores prefix KV to the GPU. The remaining prompt tokens still require prefill, followed by beam search.
- Explain the difference in sharing scope: complete results are owned by the Batcher, GPU prefix blocks are local to a worker, and host KV can be reused across workers on the same host. Keep request-level result hit rate distinct from token-level GPU and Host hit rates.
- Explain the restore budget and how failed or late restores fall back to recomputation. Cover what makes cache entries reusable across model and catalog updates. Include process readiness, pause and drain, and what rolling updates can mean for result-cache freshness.

## 6. Reducing CPU work on the online gRPC path

- Figure 4 traces the payload across the C++ Batcher, gRPC frontend and engine. Show where the production adapter reads packed input, where it writes protobuf-owned buffers and where the frontend can construct a NumPy view over binary input without materializing Python lists.
- Follow packed candidate IDs and scores back to the client. Label the boundaries that still serialize or copy bytes. Attribute the binary gRPC contract and NumPy-view behavior to [the public vLLM-GR frontend](https://github.com/vllm-project/vllm-gr/blob/af5e913dee82d0d624d7826f2c298d68a6f6f0e1/vllm_gr/entrypoints/grpc/serving.py) where applicable, and explain what the production adapter adds.
- Pair an isolated frontend comparison with a service-level breakdown of queue wait, batch construction, worker RPC and response handling. Use the same engine and request shape when isolating serialization costs.

## 7. Evaluation on production-shaped traffic

- Distinguish replay of production traces from live traffic measurements. Describe the model and catalog revision, GPU count, history-length distribution, same-user request gaps, beam geometry, warmup, and arrival schedule.
- Start with matched open-loop load tests. Compare GPU-only KV with GPU plus shared Host RAM while keeping the result-cache policy fixed. Report offered and successful QPS, successful QPS excluding result-cache hits, per-tier hit rates, end-to-end and server-side P99 as available, and overload counts.
- Use an independent Proxy-entry comparison for routing effects and a matched frontend comparison for binary I/O effects. Mark Batcher-only replays explicitly.
- Include the step-up transient and steady window. Show how queue P99 and overload counts change after a load step. Keep warmup policy and measurement windows visible so the reader can compare runs.

## 8. What transfers to other deployments

- Summarize the conditions under which affinity, result reuse, shared Host KV and packed I/O are useful. State the limits of the measured workload.
- Link the relevant public vLLM-GR interfaces and changes. Describe which pieces are specific to the production integration. A public-model smoke example or synthetic replay can illustrate the mechanics if available.
