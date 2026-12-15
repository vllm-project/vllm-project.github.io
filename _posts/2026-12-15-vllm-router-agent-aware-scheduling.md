---
layout: post
title: "From Requests to Programs: Agent-Aware Scheduling in vLLM-Router"
author: "Haichuan Hu"
summary: "How vLLM-Router schedules multi-turn agents across replicas, with AgentX results for colocated and disaggregated inference on NVIDIA H20-3e and colocated inference on Ascend 910C."
image: /assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png
social_image: /assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png
tags:
  - agentic
  - large-scale-serving
  - kv_cache
  - disaggregation
  - performance
---

A coding agent can issue dozens of model requests while working on a single task. Between turns it reads files, runs tests, and appends the results to its context. By the time the next request arrives, much of the work has already been done. The replica that holds the key-value (KV) cache for that history may also have picked up a long queue.

How do we keep the benefits of returning to the same replica without repeatedly sending work to a busy one?

In [vLLM-Router](https://github.com/vllm-project/router), we make two decisions separately. Admission control determines which replicas can take on a multi-turn task. KV-aware load balancing compares how much work each eligible replica would have to do. Session affinity carries that placement across turns. When prefill and decode run on separate workers, we can keep the decode placement and choose a prefill worker on each turn.

## What makes multi-turn agents hard to schedule?

### A long prefix can be expensive twice

In one session from [SemiAnalysis's AgentX 256k traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k), the 40th request contained 131,264 input tokens. **Of those, 129,408 tokens (98.6%) matched the previous turn's prefix.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-session.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-session.png" alt="Input length and shared prefix over 40 top-level requests in one coding session." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 1. One AgentX session. Green marks the prefix shared with the previous request.</em>
</p>

The tokenizer first maps text to token IDs on the CPU. Even when a worker can reuse the entire prefix KV cache, a frontend that tokenizes from scratch still processes the whole input. At high concurrency, repeated tokenization can delay the first token and limit throughput before requests even reach the engine.

### A quiet session may be about to resume

AgentX 256k contains 68,266 model requests across 393 sessions. The main agents issued 28,444 of those requests, with a median of 48 per session. We measured the gaps between consecutive top-level requests. **79.3% lasted at most 10 seconds. Gaps over a minute accounted for just 12.3% of intervals but 89.2% of the time between turns.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png" alt="Short intervals dominate the count, while intervals over a minute account for most elapsed time." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 2. The 28,051 inter-turn gaps include tool execution and user wait time. We capped each gap at 600 seconds.</em>
</p>

A completed request looks the same to a request counter whether the task has finished or is waiting for a tool. If a replica takes on too many new sessions during short gaps, returning agents compete with them for compute and memory bandwidth. Even a full cache hit can wait in the queue. Under memory pressure, the engine can also evict unreferenced blocks before the next turn runs.

Keeping every waiting session active indefinitely has a cost of its own. A long tool call can hold up admission for other agents even though the engine could run their requests.

### The shortest queue and the longest prefix can point to different replicas

Across consecutive top-level requests to the same model, 52.5% shared more than 128,000 tokens. Within that group, the median number of input tokens beyond the shared prefix was just 1,600.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-shared-prefixes.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-shared-prefixes.png" alt="Distribution of shared prefixes and remaining input across consecutive requests to the same model." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 3. Prefix overlap for 27,723 request pairs, measured in 64-token blocks. The overlap is potential reuse. Actual hits depend on worker cache state.</em>
</p>

A replica with a short queue may have to recompute much of that prefix during prefill (P). With disaggregated serving and incremental KV transfer, the KV already present on the decode (D) replica also determines how much data P needs to send. Conversely, sending every request to the replica with the best match can add enough queueing to outweigh the computation saved.

### Placement affects the next turn

The model's reply usually becomes part of the next prompt. Its KV lives on the replica that decoded it. A different replica may have to fetch or recompute that state even if the original replica has evicted nothing.

We simulated round-robin placement separately for each session and model. With a single worker per session, 3.1% of input tokens were outside the locally matched prefix. Rotating across four workers raised that share to **11.2%**.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/worker-locality.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/worker-locality.png" alt="The share of unmatched input rises as a session rotates across more workers." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 4. A simulation over 28,444 top-level requests. We matched historical input prefixes only, with no eviction or cross-worker sharing.</em>
</p>

## How vLLM-Router schedules an agent session

The same token IDs drive both the capacity check and prefix matching. Workers report what they have cached and how much work remains. The scheduler uses this information to place the first turn on a replica that can accommodate the session. Later turns can return to that replica even after the scheduler has released the session's reserved capacity.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png" alt="Request preparation, Agent-Aware admission control, KV-aware load balancing, and session affinity connect to colocated or disaggregated vLLM workers." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 5. Solid arrows show request dispatch. Dashed arrows carry worker feedback.</em>
</p>

### Worker integration and request preparation

With a Python HTTP worker, vLLM-Router can request token IDs from the backend. With a Rust gRPC worker, it renders the chat template and tokenizes locally. Prefix matching, inference, and retries can then share the same token IDs.

The **L0/L1 tokenizer cache** handles two common cases. L0 returns the token IDs for an exact input match. After an agent appends tool output, L1 reuses the longest matching prefix up to a verified tokenizer boundary and encodes the rest.

### Agent-Aware admission control

A [Program](https://github.com/vllm-project/router/tree/main/docs/program_scheduling) groups the model requests that belong to one agent's execution. A main agent and its subagents can carry distinct Program IDs and qualify for admission independently.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/program-admission.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/program-admission.png" alt="Program admission and a timeline in which two sessions interleave inference with tool calls, then a third is admitted." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 6. A returning program can continue within its retention period (green) or reapply after a pause (orange). The reservation is logical. The engine manages physical KV blocks.</em>
</p>

**Admitting the first turn.** With global queueing enabled, each model pool has a pending queue for new and resuming programs. A new program can wait without committing to a replica. The scheduler excludes replicas that have reached their active-program limit or accumulated too many waiting requests.

It estimates the current turn's KV footprint from input length and the output budget. It also estimates growth from recent turns, multiplying the expected remaining turn count by the average tokens added per turn. Worker reports supply current KV usage when available. In colocated serving, growth headroom influences admission, while the scheduler charges the program for its current turn.

**Dispatching individual requests.** The scheduler rechecks capacity before committing admission, on the execution replica for colocation or the D replica for disaggregation. One admission can cover multiple turns. Each turn still needs to be dispatched.

A per-D limit can bound in-flight requests from dispatch to P until decode completes. When requests wait for a permit, the scheduler can favor those with fewer tokens to compute. Once a request has waited long enough, the oldest eligible request takes priority.

**Trading off batch size and future reuse.** When a colocated replica can fit the current turn but lacks growth headroom, the cost model estimates how much decode time a larger batch could save. It relaxes the growth check only if those savings cover the added prefill work and expected recomputation. In disaggregated serving, a D replica without enough growth headroom is ineligible.

**Deciding how long to wait for a tool.** At the end of a turn, the scheduler can fit a log-normal distribution to the replica's recent inter-turn gaps. It uses that distribution to compare candidate retention periods, including an immediate pause. The model estimates recomputation time from the prefix at risk and the impact of prefill on concurrent decoding.

> Expected time saved = probability of returning within the retention period × estimated recomputation time − expected time retained.

Time retained ends when the next request arrives or the timer expires, whichever comes first. It approximates the opportunity cost of keeping a program active when other programs are waiting. The scheduler picks the highest estimated net benefit. With insufficient history it pauses immediately. This dynamic retention policy, called Progress-TTL, is on by default for colocated program scheduling and can also run on D.

**Resuming and finishing.** A program that returns before expiry keeps its admission, subject to a capacity recheck if it outgrows its reservation. Expiry releases logical capacity. With colocated global queueing, a paused program first tries its previous replica when it reapplies. Wait limits and consecutive-turn limits prevent one program from monopolizing admission. An explicit end signal clears state after outstanding requests finish. Stale paused programs can also expire.

### KV-aware load balancing

vLLM-Router subscribes to worker KV block store, eviction, and clear events over ZeroMQ. It maintains a near-real-time prefix index for each replica using the engine's block and hash rules. A gap in event sequence numbers invalidates the affected index while the router attempts replay.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/kv-aware-routing.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/kv-aware-routing.png" alt="A per-worker KV index and prefill progress feed the placement policy for both serving topologies." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 7. In the hybrid attention example, squares, rounded windows, diamonds, and trapezoids represent full, sliding-window, linear, and compressed sparse attention. The dashed line marks the common reuse boundary.</em>
</p>

Two details affect how much work a prefix match can save.

- **Tiered KV caches.** Device-resident blocks are immediately reusable. For host memory or external storage, the scheduler discounts the benefit by the cost of moving the blocks.
- **Hybrid attention.** Full attention needs a continuous prefix. Sliding-window attention needs the relevant window at the restart point. Linear attention may require an aligned checkpoint, and compressed sparse attention imposes alignment constraints. The index uses the longest prefix that all cache groups can restore.

With **colocated P/D**, the scheduler compares the remaining prefill work plus the new request's uncached tokens, multiplied by the number of active requests after placement. It uses the larger of the frontend and worker concurrency counts to reduce the effect of reporting lag. If no candidate has a prefix hit, it first compares active request counts and breaks ties using remaining prefill work.

With **disaggregated P/D**, the scheduler prefers a D replica with a smaller projected context footprint after accounting for locally reusable KV. Each turn then offers a fresh prefill decision.

- **Prefill progress.** A gRPC worker reports how many tokens remain to be computed. This replaces the dispatch-time estimate, allowing the router to subtract completed work or revise the estimate upward after a smaller-than-expected hit. The router weighs remaining work, queued work, and the incoming request's uncached suffix when choosing P.
- **Prefill bypass.** An idle D with a reusable prefix can compute a small suffix locally, avoiding a trip to P. A short suffix or a busy P can trigger the policy, subject to the local work limit. If the worker rechecks the request and finds too much work, it falls back to remote prefill.

### Session affinity

vLLM-Router looks up a program's binding by Program ID. It normally reuses the execution replica in colocated serving and the decode replica in disaggregated serving. If that replica leaves the pool, the router selects another one.

**Admission and affinity have different lifetimes.** A pause can free capacity for another program while preserving the original binding. Returning to that replica gives the agent a chance to reuse KV if the prefix still matches and the blocks are still resident.

## AgentX results

### Experimental setup

We compared vLLM-Router with [vLLM-Router 0.1.15](https://github.com/vllm-project/router/tree/v0.1.15) using consistent hashing. On NVIDIA H20-3e, we tested development builds based on [d6d2811](https://github.com/vllm-project/router/commit/d6d2811e386acc51dca5d5999b32aee568f6282f) for colocated serving and [afd9ba3](https://github.com/vllm-project/router/commit/afd9ba37c240f6cae703c4c8d4b11b23790c2d08) with additional patches for [disaggregated serving](https://github.com/vllm-project/router/pull/650). We also evaluated Dynamo v1.7.0 and SMG v1.15.0 on H20-3e.

| Platform | Deployment | Sessions |
| --- | --- | --- |
| NVIDIA H20-3e | 2 colocated nodes | 8, 32, 64, 128 |
| Ascend 910C | 2 colocated nodes | 16, 32, 64, 96 |
| NVIDIA H20-3e | 1 P node, 1 D node | 8, 32, 64, 128 |

Both platforms ran DeepSeek-V4.1-Flash-1017 with DSpark enabled and tensor parallelism of four. We used two data-parallel (DP) ranks per H20-3e node and four per Ascend 910C node. The 16 H20-3e GPUs ran vLLM 0.32.0 with a limit of 32 concurrent sequences and 8,192 batched tokens per DP rank. We used W4A8 quantization on Ascend 910C.

On H20-3e, we used the [AgentX Harness 1.0.14](https://github.com/SemiAnalysisAI/agentx-harness/tree/agentx-v1.0.14) with InferenceX to replay AgentX 256k, preserving inter-turn delays and subagent dependencies. Each run had a one-hour measurement window. We held each system's configuration fixed within a deployment and varied session concurrency (C). The vLLM-Router 0.1.15 baseline used HTTP workers. The other three configurations used gRPC workers. Dynamo and SMG both used cache-aware routing and session affinity.

**Reading the results.** We divide the recorded output tokens from successful requests that started and finished within the measurement window by its duration in seconds. One completed request in the colocated SMG run at C128 lacked token counts and is excluded from throughput. We report mean, P50, P95, and P99 for time to first token (TTFT), time per output token (TPOT), and end-to-end request latency (E2E). Request latency includes gateway waits and excludes time between turns.

Systems can reach different turns in an hour. We paired requests by trace, agent, and turn, keeping only requests all four systems completed with the same output length. Each main agent and subagent has its own first turn. At C128 on H20-3e, this gave us 6,727 colocated and 7,252 disaggregated requests per system. Worker and gateway logs help locate delays, but the runs compare complete configurations and cannot isolate any single feature's contribution.

### Colocated prefill and decode

#### Throughput and request latency

**vLLM-Router delivered higher output throughput and lower mean request latency than vLLM-Router 0.1.15 at all eight colocated operating points.** It also led Dynamo and SMG on both metrics at all four H20-3e concurrency levels.

At C64 on H20-3e, vLLM-Router delivered **1,788.05 output tokens/s**, up 5.51% over vLLM-Router 0.1.15, 12.41% over Dynamo, and 1.50% over SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png" alt="Output throughput for four colocated configurations on H20-3e, from 8 to 128 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 8a. Lines use the left axis. Bars use the right axis and show the throughput increase or latency reduction over the baseline of the same color. Positive values favor vLLM-Router.</em>
</p>

Both configurations peaked at C64 on Ascend 910C. Throughput rose from 792.93 tokens/s with vLLM-Router 0.1.15 to **904.52 tokens/s**, a **14.07%** gain.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png" alt="Colocated Ascend 910C output throughput peaks at 64 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 8b. Both configurations slowed at C96. vLLM-Router retained a 4.75% throughput lead.</em>
</p>

At C128 on H20-3e, vLLM-Router delivered **1,854.10 output tokens/s**. It completed 140 more requests than vLLM-Router 0.1.15, but responses averaged 16 fewer tokens, so throughput grew by just 0.14%. Throughput was 3.32% higher than Dynamo's and 3.45% higher than SMG's. Mean request latency was **69.47 seconds**, down 1.71%, 6.02%, and 3.80% relative to vLLM-Router 0.1.15, Dynamo, and SMG, respectively.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png" alt="Mean and percentile request latency on H20-3e with colocated prefill and decode." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9a. At C128, vLLM-Router had the lowest mean request latency. Its P99 was 0.76 seconds higher than Dynamo's.</em>
</p>

On Ascend 910C at C64, mean request latency fell **12.66%**. Of the 6.60 seconds saved per request, 5.90 seconds came after the first token.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png" alt="Colocated Ascend 910C request latency across four concurrency levels." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9b. At C64, mean request latency fell from 52.09 to 45.50 seconds and P99 fell by 17.18% relative to vLLM-Router 0.1.15.</em>
</p>

On H20-3e at C128, vLLM-Router returned the first token **5.58 seconds earlier** than vLLM-Router 0.1.15 on average. Mean TTFT fell from 21.23 to 15.65 seconds, a 26.26% reduction. Generating the remaining tokens took 4.37 seconds longer, leaving a net saving of 1.21 seconds per request.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-ttft.png" alt="Colocated H20-3e TTFT and relative differences against the three comparison systems." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10a. On H20-3e at C128, L1 tokenizer cache hits avoided retokenizing about 704 million input tokens.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-ttft.png" alt="Mean and tail TTFT on Ascend 910C from 16 to 96 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10b. On Ascend 910C, mean TTFT was 12.00% to 21.73% lower than with vLLM-Router 0.1.15.</em>
</p>

#### First placement and returning turns at C128 on H20-3e

**Compared with vLLM-Router 0.1.15, more requests ran concurrently and fewer waited in engine queues.** Consistent hashing bound a session to a replica without checking its load. vLLM-Router checked active programs, queue depth, and KV capacity before comparing the remaining work on eligible replicas. Both builds had prefix hit rates near 95%, yet the range of mean queue times across replicas narrowed from 0.73–42.47 seconds to 6.45–9.61 seconds. Mean engine queue time, weighted by request count, fell **56.5%, from 19.58 to 8.52 seconds**. Across the four replicas, an average of 17.83 requests were waiting, down from 40.90, while running sequences increased from 107.03 to 118.73.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-queues.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-queues.png" alt="Per-replica queue times, request-weighted mean wait, and total running sequences on H20-3e at C128." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 11. Each dot shows one replica's mean engine queue time. The right panel sums running sequences across all four replicas. SMG did not expose comparable engine queue times.</em>
</p>

**Against Dynamo, the largest gain came on the first turn.** At admission, [ThunderAgent](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/router-plugins/builtin/src/thunderagent/request_classifier/scheduler.rs) preferred the eligible replica with the fewest tokens assigned to active programs, and the [KV selector](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/kv-router/src/scheduling/queue.rs#L137-L160) honored that choice while it remained eligible. vLLM-Router compared the remaining work across eligible replicas before binding a program. Of 1,379 binding attempts, 1,109 used load alone and 270 also weighed prefix reuse. Mean queue depth per replica ranged from 1.99 to 16.80 requests with Dynamo and from 3.65 to 4.87 with vLLM-Router. Across 1,232 paired first turns, including 1,050 subagent starts, mean TTFT fell from 37.85 to 14.54 seconds, a **23.31-second** gain. Dynamo spent 15.02 seconds on frontend work, including tokenization and admission, before selecting a worker. The remaining 22.83 seconds alone exceeded vLLM-Router's full first-turn TTFT.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png" alt="First-turn and returning-turn TTFT, with short and long inter-turn gaps broken out for main agents." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12. First turns made up 18.3% of the 6,727 paired requests and accounted for 79.8% of the cumulative TTFT savings over Dynamo. The two rightmost groups cover only main-agent follow-up turns.</em>
</p>

**Against SMG, returning turns accounted for 65% of the cumulative TTFT savings.** SMG applied its global limit of 128 in-flight requests to new and returning turns alike. vLLM-Router managed admission per replica. A program returning before its dynamic TTL expired could continue without waiting for readmission. The 5,495 paired follow-up requests outnumbered first turns by more than four to one. Their mean TTFT fell by **2.87 seconds**. Longer pauses freed admission capacity while preserving affinity. In all 1,754 recorded resumptions, the program returned to its original replica, which had admitted another program during 1,418 of those pauses.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png" alt="Colocated H20-3e TPOT across four systems, including mean and tail values." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 13a. At C64, vLLM-Router had the lowest mean TPOT. At C128, it rose to 65.31 ms, compared with 57.86 ms for vLLM-Router 0.1.15.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png" alt="Colocated Ascend 910C TPOT across four concurrency levels." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 13b. At C64, mean TPOT fell from 91.63 to 75.21 ms, a 17.92% reduction from vLLM-Router 0.1.15.</em>
</p>

### Disaggregated prefill and decode

#### Throughput and request latency

**vLLM-Router had the lowest mean TTFT at all four concurrency levels on H20-3e.** It led in output throughput at C8, C32, and C128. At C128, throughput reached **2,275.10 output tokens/s**, up 2.3% over vLLM-Router 0.1.15, 9.63% over Dynamo, and 1.27% over SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-throughput.png" alt="Output throughput on one prefill node and one decode node." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 14. SMG led at C64 with 1,979.58 tokens/s. vLLM-Router was 1.25% behind.</em>
</p>

At C128, vLLM-Router also had the lowest mean and P99 request latency, **56.20 seconds** and **266.56 seconds**, respectively. Mean latency was 8.86% lower than with vLLM-Router 0.1.15, 19.04% lower than with Dynamo, and 9.24% lower than with SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-e2e.png" alt="Disaggregated H20-3e request latency by concurrency and percentile." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 15. At C8 through C64, vLLM-Router had higher P99 latency than all three comparison systems.</em>
</p>

**Requests with fewer than 64K input tokens benefited most.** They made up nearly half of the 7,252 paired C128 requests and finished 14.39 to 19.95 seconds sooner on average than on the other systems. At 128K tokens and above, mean latency was lower than on Dynamo but higher than on vLLM-Router 0.1.15 and SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-by-input-length.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-by-input-length.png" alt="Mean request latency for three input length ranges among matched C128 requests." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 16. We grouped the paired requests by the input length reported by vLLM-Router. Here 1K means 1,024 tokens.</em>
</p>

#### Balancing prefill while retaining decode affinity at C128

**Requests spent less time in both engine queues than with vLLM-Router 0.1.15.** Consistent hashing fixed both P and D for a session. vLLM-Router kept the D binding and evaluated P placement on every turn. All 1,848 observed resumptions returned to the original D. In 1,630 cases, that D had admitted another program during the pause. With P-side prefix hit rates near 95% for both builds, the mean absolute gap between the two P queue lengths fell **68%, from 29.22 to 9.33 requests**. Mean engine queue time fell from 29.27 to 14.88 seconds on P and from 6.98 to 1.58 seconds on D. These timings exclude gateway waits.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-ttft.png" alt="Mean and tail TTFT with disaggregated serving on H20-3e." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 17. At C128, mean TTFT was 37.64 seconds for vLLM-Router. Its P99 TTFT was higher than Dynamo's.</em>
</p>

**Compared with Dynamo, the two P queues were closer in length and more sequences ran on D.** Dynamo enabled [soft affinity on P](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/llm/src/kv_router/prefill_router/activation.rs#L378-L392). All 6,093 consecutive request pairs we could match in its logs returned to the same P rank. Before choosing P on each turn, vLLM-Router accounted for work already completed on each replica using worker progress reports (13,143 updates during the run). The mean gap between P queues fell **40.8%, from 15.77 to 9.33 requests**, even as their combined length rose from 17.31 to 34.62. The two D replicas ran 43.80 sequences on average, up from 37.91. On paired requests, Dynamo spent 39.26 seconds, or 75% of TTFT, on input processing, admission, and routing before selecting P. Despite its longer combined P queue, vLLM-Router returned the first token **14.63 seconds earlier** on average.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png" alt="Average absolute gap between prefill queue lengths and average total running decode sequences at C128." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 18. The left panel averages the absolute difference between P queue lengths over samples taken about 15 seconds apart. Compared with SMG, the gap narrowed from 16.36 to 9.33 requests and the mean number of sequences running across both D replicas rose from 41.35 to 43.80.</em>
</p>

**Against SMG, the reduction in TTFT outweighed slower generation.** [SMG selected P first](https://github.com/smg-project/smg/blob/v1.15.0/model_gateway/src/routers/common/placement.rs), then picked a compatible D. vLLM-Router established the D binding first and checked D capacity before sending work to P. Among requests waiting for a D permit, it favored less prefill work 5,262 times and gave the oldest eligible request priority 1,593 times to prevent starvation. Across paired requests, vLLM-Router returned the first token **9.06 seconds earlier** and completed the response **8.25 seconds sooner** on average. These gains reflect the full configurations, including different in-flight limits per D replica (48 for vLLM-Router and 40 for SMG).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-tpot.png" alt="Mean and tail time per output token under disaggregated serving." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 19. At C128, mean TPOT for vLLM-Router was about 1 ms higher than for Dynamo and SMG.</em>
</p>

## Takeaways

A session's first placement can shape queueing for dozens of turns. With colocated serving, checking replica capacity and remaining work before establishing affinity helped keep those queues balanced. Disaggregation gives us another opportunity on every turn. We can send prefill work where capacity is available while keeping the session close to its decode KV.

Explore [vLLM-Router](https://github.com/vllm-project/router) and its [program scheduling documentation](https://github.com/vllm-project/router/blob/main/docs/program_scheduling/program-scheduling.md).
