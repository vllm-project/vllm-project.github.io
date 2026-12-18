---
layout: post
title: "From Requests to Programs: Agent-Aware Scheduling in vLLM-Router"
author: "vLLM-Router Team"
summary: "How vLLM-Router optimizes throughput and latency for multi-turn agent inference by balancing cluster load and reusing cached work across turns. AgentX results on NVIDIA H20-3e and Ascend 910C."
image: /assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png
social_image: /assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png
tags:
  - agentic
  - large-scale-serving
  - kv_cache
  - disaggregation
  - performance
---

**How can we reuse cached prefixes across turns while balancing load across the cluster?**

As coding agents become more widely used, multi-turn sessions are becoming a major source of traffic for inference clusters. A developer submits a task, and the agent calls tools between rounds of inference, adding retrieved code and test results to the context as it goes.

Consecutive turns often share a long input prefix. Returning to the same replica gives the agent a chance to reuse the previous turn's key-value (KV) cache. If the first turns are distributed unevenly, however, the same sessions can end up competing for one replica's resources on every turn. [vLLM-Router](https://github.com/vllm-project/router) combines admission control, load balancing, and session affinity to spread work across replicas while preserving opportunities for reuse.

## 1. Scheduling challenges for multi-turn agents

### 1. Repeated tokenization of long prefixes

Coding agents typically append tool results to the end of a conversation and resubmit the full context. In one [AgentX 256k](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k) session, 129,408 of the 131,264 input tokens on turn 40 matched the previous turn's prefix, an overlap of 98.6% (Figure 1).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-session.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-session.png" alt="Input length and shared prefix over 40 top-level requests in one coding session." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 1. The 40 top-level requests of one session. Green marks the shared prefix and orange the remaining input. SemiAnalysis's AgentX 256k dataset contains 68,266 model requests across 393 sessions. Of those, 28,444 came directly from the main agent. We call these top-level requests. The median was 48 per session.</em>
</p>

Before inference, the tokenizer splits the text into tokens on the CPU and maps them to integer IDs. The engine can reuse KV for the prefix, but tokenizing the entire input on every turn still makes the CPU process the same text repeatedly. **At high concurrency, repeated tokenization of long prefixes can become a CPU bottleneck, delaying the first token and limiting cluster throughput.**

### 2. Tool calls and competition between sessions

Tool calls between inference steps make each session's demand for compute intermittent. When a model request finishes, the task may be complete or the agent may simply be waiting for a tool. In AgentX 256k, 79.3% of inter-turn gaps lasted at most 10 seconds, so agents often resumed quickly. Gaps longer than one minute accounted for just 12.3% of intervals but 89.2% of the time between turns (Figure 2).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png" alt="Short intervals dominate the count, while intervals over a minute account for most elapsed time." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 2. The 393 sessions in AgentX 256k contain 28,051 inter-turn gaps, including tool execution and time spent waiting for user input. We used the trace's think_time field, capped at 600 seconds per gap.</em>
</p>

When many sessions run concurrently, **scheduling each request independently can hide the future demand of unfinished tasks.** If a replica takes on many new tasks during short tool calls, returning agents compete with them for compute and memory bandwidth. Even with a full prefix hit, repeated queueing delays the first token. Under memory pressure, the engine may evict KV blocks and have to recompute the prefix. Reserving capacity throughout long tool calls, however, can delay new tasks and leave resources idle.

**vLLM-Router extends scheduling from individual requests to multi-turn programs.** Agent-Aware admission control uses execution progress, inter-turn gaps, and replica state to decide when to admit, continue, pause, or resume a program. This helps ongoing sessions make progress while leaving compute and KV capacity available for other work.

### 3. Prefix reuse versus replica load

When several replicas can take a request, the one with the shortest queue may not return the first token soonest. For long contexts, the answer also depends on how much previous computation each replica can reuse.

In AgentX 256k, 52.5% of consecutive top-level request pairs shared more than 128,000 tokens. Within that group, the median number of input tokens beyond the shared prefix was just 1,600 (Figure 3).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-shared-prefixes.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-shared-prefixes.png" alt="Distribution of shared prefixes and remaining input across consecutive requests to the same model." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 3. We compared input prefixes in 64-token blocks for 27,723 consecutive pairs of top-level requests from the same session and model in AgentX 256k. Counts in parentheses show how many pairs exceeded each threshold.</em>
</p>

Figure 3 measures input overlap. The prefill (P) worker can skip computation only for KV it can actually reuse. When prefill and decode (D) run separately and support incremental transfers, the more KV the D replica lacks, the more data P needs to send. **Routing by load alone can underestimate recomputation and transfer costs. Routing by the longest prefix match alone can concentrate enough work on one replica to erase the savings.** vLLM-Router uses KV-aware load balancing to weigh each candidate's remaining work against the extra cost of serving the new request.

### 4. Switching replicas can interrupt KV reuse

Placement also determines where the next turn can find newly generated KV. The model's reply usually becomes part of the next prompt, and its KV stays on the replica that decoded it. **Even if that replica evicts nothing, switching to one that lacks the KV requires transferring or recomputing the missing state.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/worker-locality.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/worker-locality.png" alt="The share of unmatched input rises as a session rotates across more workers." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 4. Round-robin simulation over 28,444 top-level requests, grouped by session and model. We matched historical input prefixes only, with no eviction or cross-replica sharing.</em>
</p>

In our AgentX 256k simulation, 3.1% of input tokens fell outside the locally matched prefix when a session stayed on one replica. Rotating across four replicas raised that share to 11.2% (Figure 4). Switching replicas can reduce reuse even when all the KV remains in device memory. Session affinity keeps a program on the same replica across turns to reduce recomputation.

## 2. How vLLM-Router schedules multi-turn agents across a cluster

Long contexts make much of an agent's prior computation reusable. Tool calls change when each session needs resources. **The goal of vLLM-Router is to balance load across the cluster while reusing as much of that computation as possible.**

vLLM-Router brings the program's lifecycle, cache state, and live load into the same scheduling decision (Figure 5). **Request preparation** reuses tokenization results and supplies token IDs for capacity estimates and prefix matching. **Agent-Aware admission control** uses worker feedback to find replicas that can accept the program and leave room for context growth. That headroom reduces contention and the risk of evicting KV.

**KV-aware load balancing** compares the benefits of prefix reuse and the cost of the incoming request on each eligible replica. **Session affinity** carries the placement across turns. With disaggregated P/D, the decode binding stays in place while prefill can move on each turn, letting the cluster redistribute work without giving up local KV reuse on D.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png" alt="Request preparation, Agent-Aware admission control, KV-aware load balancing, and session affinity connect to colocated or disaggregated vLLM workers." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 5. Cluster scheduling in vLLM-Router. Solid arrows show request dispatch. Dashed arrows carry worker feedback.</em>
</p>

### 1. Worker integration and request preparation

**Worker integration.** With a Python HTTP worker, vLLM-Router can request token IDs from the backend as needed. With a Rust gRPC worker, vLLM-Router renders the chat template and tokenizes locally. Prefix matching, inference, and retries share the same token IDs, avoiding a network round trip for tokenization and repeated work on the backend.

**L0/L1 tokenizer cache.** L0 returns the token IDs for an exact input match. After an agent appends tool output, L1 reuses the longest matching prefix up to a verified tokenizer boundary and encodes only the remaining text.

To isolate frontend costs from variations in inference time, we used two mock Rust gRPC workers that each returned 8 tokens per request. Enabling L1 **reduced median frontend time from 58–70 ms to 3.2–3.5 ms** and cut median time to first token (TTFT) at the client by 46.8%–49.0% (Figure 6).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/l1-tokenizer-cache.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/l1-tokenizer-cache.png" alt="Median rendering and tokenization time, total frontend time, and TTFT with L1 on and off. The line shows the percentage reduction at each concurrency level." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 6. From left to right, time spent rendering the template and tokenizing, total frontend preparation time, and client TTFT.</em>
</p>

### 2. Agent-Aware admission control

**Agent-Aware admission control uses a [Program](https://github.com/vllm-project/router/tree/main/docs/program_scheduling) as its unit of admission.** vLLM-Router uses a Program ID to link requests across turns of the same agent so they share admission state. A main agent and its subagents can use distinct Program IDs and apply for admission independently (Figure 7).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/program-admission.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/program-admission.png" alt="Program admission and a timeline in which two sessions interleave inference with tool calls, then a third is admitted." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 7. Agent-Aware admission control. Green shows a program continuing within its retention period. Orange shows a paused program applying for admission again.</em>
</p>

#### First-turn admission and capacity checks

**Concurrency and load.** With global queueing enabled, each model pool maintains a single pending queue for new and resuming programs. Replicas that reach their active-program limit or accumulate too many waiting requests stop admitting new programs. A new program waits without committing to a replica, so the scheduler can reconsider placement as load changes.

**KV for the current turn.** The scheduler estimates the KV footprint from the input length and expected output length, then excludes replicas with insufficient capacity. It uses worker reports for current KV usage when available. Otherwise, it estimates usage from the logical allocations of active programs.

**Room for future turns.** Each reply and tool result can extend the context. The scheduler estimates growth from recent turns by multiplying the expected number of remaining turns by the average tokens added per turn. In colocated serving, this headroom affects admission, but the scheduler charges the program only for its current turn.

#### Confirming admission and dispatching each turn

**Capacity recheck.** Before confirming admission, the scheduler checks capacity again to prevent multiple programs from claiming the same space. It checks the execution replica for colocated serving and the D replica for disaggregated serving. Once the check passes, the program becomes active.

**One admission can cover multiple turns. The gateway still dispatches each request separately.** To limit the backlog at D in disaggregated serving, the gateway can cap the number of requests in flight to each D replica. A request counts toward that limit from dispatch to P until decode completes. When D reaches its limit, the gateway holds back new requests.

The scheduler can prioritize requests that need less prefill work. To keep larger requests from repeatedly yielding to smaller ones, it gives the oldest eligible request priority once the wait reaches a threshold.

#### The inference cost model and scheduling decisions

The cost model expresses both benefits and costs in units of time. It helps the scheduler decide when to expand a batch and how long to keep a program active between turns.

**Batching gains.** If a colocated replica can fit the current turn but lacks headroom for growth, the scheduler estimates how much decode time a larger batch could save given its size and total context length. It relaxes the growth check only if those savings cover the added prefill work and expected recomputation. In disaggregated serving, a D replica without enough growth headroom is ineligible.

**Dynamic retention (Progress-TTL).** To choose a time to live (TTL) after each turn, the scheduler fits a log-normal distribution to the replica's recent inter-turn gaps. It uses that distribution to estimate the probability that the next request will arrive within each candidate retention period. It then estimates the prefill time for tokens at risk of recomputation and the impact on concurrent decoding.

During the retention period, a program waiting for a tool still counts toward the replica's active-program limit. The engine can process other requests in the meantime. Once the replica reaches its limit, the longer it holds a program's place, the longer new programs wait. The model estimates this cost using the mean retention time.

> **Expected net benefit = probability that the next turn arrives before expiry × recomputation time − mean retention time**

Retention ends when the next turn arrives or the timer expires, whichever comes first. The scheduler chooses the period with the highest expected net benefit, including the option to pause immediately. It defaults to an immediate pause if there is too little history. Progress-TTL is on by default for colocated program scheduling and can also run on D.

#### Continuing, pausing, and resuming a program

**Continuing within the retention period.** A returning program keeps its admission. If the new turn exceeds the KV reservation, the scheduler rechecks capacity.

**Resuming after a pause.** When the retention period expires, the program pauses and releases its logical capacity. The engine manages the physical KV blocks and their eviction. The next turn applies for admission again. With colocated global queueing, the scheduler first tries the previous replica. Programs that reach the wait limit get priority, and a program at its consecutive-turn limit yields once to a peer of equal priority.

**Completion.** An explicit end signal clears the program's state after outstanding requests finish. The scheduler also reclaims records for programs that remain paused too long without an end signal.

### 3. KV-aware load balancing

**KV-aware load balancing weighs prefix reuse against live replica load.** For each candidate, vLLM-Router uses the replica's cache state to estimate the extra work the current request would add. It combines that estimate with the remaining work of in-flight requests to compare the projected load after placement (Figure 8).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/kv-aware-routing.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/kv-aware-routing.png" alt="A per-worker KV index and prefill progress feed the placement policy for both serving topologies." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 8. KV-aware load balancing. Squares, rounded rectangles, diamonds, and trapezoids in the hybrid attention panel represent full, sliding-window, linear, and compressed sparse attention. The vertical blue dashed line marks the common reuse boundary.</em>
</p>

#### Tracking KV across the cluster

**KV event subscription.** vLLM-Router subscribes to worker events over ZeroMQ as workers store, evict, and clear KV blocks. It updates a near-real-time prefix index for each replica. A gap in event sequence numbers invalidates the affected index while vLLM-Router attempts replay.

To match an incoming request, the scheduler queries the index using the engine's block and hash rules. Two factors determine the value of a match.

- **Tiered KV caches.** Device-resident blocks are immediately reusable. For host memory or external storage, the scheduler discounts the benefit by the cost of moving the blocks.
- **Hybrid attention.** Full attention requires a contiguous prefix. Sliding-window attention checks the window immediately preceding the resume point. Linear attention with aligned checkpoints requires matching state at the checkpoint. Compressed sparse attention requires alignment to the compression ratio. Following the vLLM worker's rules, the scheduler takes the longest prefix that all cache groups can restore.

#### Weighing prefix reuse against live load

**Colocated P/D.** On the first turn, the scheduler uses the larger of the gateway's in-flight count and the worker's reported request count to reduce the effect of reporting lag. When there is a prefix hit, it adds the remaining prefill work to the incoming request's uncached tokens, then multiplies the sum by the projected request count after placement. It favors the lowest score. If no candidate has a prefix hit, the scheduler compares active request counts first and breaks ties using remaining prefill work.

**Disaggregated P/D.** On the first turn, vLLM-Router favors the D replica with the smallest projected context footprint. Local KV hits add no new occupancy and can also be skipped during incremental transfer. Before dispatching each turn, it evaluates whether to use P or compute the missing suffix locally on D.

- **Prefill progress.** vLLM-Router estimates each request's prefill work at dispatch. The worker reports the remaining token count over gRPC. Each update replaces the previous estimate, accounting for finished work or revising the load upward when a cache hit is smaller than expected. The scheduler adds queued work and the new request's uncached tokens, then favors the P with the least total work.
- **Prefill bypass.** When D is idle and holds a matching prefix, vLLM-Router also evaluates local prefill. A small uncached fraction or a busy P can trigger local prefill and decode on D, avoiding queueing on P and transferring KV. If D finds that the work exceeds its local limit, the request goes back to P for prefill.

### 4. Session affinity

**Session affinity uses the Program ID to look up an existing binding.** The scheduler reuses the execution replica in colocated serving and the D replica in disaggregated serving. Even when the prefill placement changes, the same D can reuse its local KV.

**Admission and affinity have different lifetimes.** A paused program can keep its binding. When it resumes, the scheduler first tries the original replica and selects another if that replica has left the pool. A binding does not pin KV blocks in memory. Reuse still depends on a matching prefix and resident blocks.

## 3. AgentX results

### 1. Experimental setup

**Model and engine.** We ran DeepSeek-V4.1-Flash-1017 with DSpark speculative decoding. On NVIDIA H20-3e, we used vLLM 0.32.0 with prefix caching, up to 32 concurrent sequences and 8,192 batched tokens per data-parallel (DP) rank. On Ascend 910C, we used W4A8 quantization.

**Hardware.** Both clusters had two servers. Each NVIDIA H20-3e server had 8 GPUs with 140 GB per GPU. Each Ascend 910C server had 16 dies with 64 GB per die.

**Deployment and parallelism.** We followed the [vLLM Recipes](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash). On H20-3e, each node used TP4 × DP2. Both nodes handled prefill and decode in colocated serving. In disaggregated serving, we dedicated one node to each stage. On Ascend 910C, we tested only colocated serving, with DP4 × TP4 per node.

**Workload.** We replayed AgentX 256k traces, preserving inter-turn gaps and subagent dependencies. On both platforms, we compared vLLM-Router with vLLM-Router 0.1.15, Dynamo, and SMG. We held each system's deployment settings fixed and varied the number of concurrent sessions (C). On H20-3e, we used the [InferenceX AgentX Harness 1.0.14](https://github.com/SemiAnalysisAI/agentx-harness/tree/agentx-v1.0.14) to send streaming HTTP requests at C8, C32, C64, and C128, with a one-hour measurement window at each level. On Ascend 910C, we tested C16, C32, C64, and C96.

| System | Worker | Features enabled |
| --- | --- | --- |
| vLLM-Router | gRPC | As described in Section 2 |
| [vLLM-Router 0.1.15](https://github.com/vllm-project/router/tree/v0.1.15) | HTTP | Consistent hashing |
| Dynamo v1.7.0 | gRPC | Tokenizer cache, KV-aware routing, session affinity, ThunderAgent admission |
| SMG v1.15.0 | gRPC | Tokenizer cache, KV-aware routing, session affinity, global priority admission with one request class |

**Metrics.** We counted successful requests that started and finished within the measurement window. Output throughput is the number of output tokens divided by the window length in seconds. We report the mean, P50, P95, and P99 for time to first token (TTFT), time per output token (TPOT), and end-to-end request latency (E2E).

**Reading the charts.** In the dual-axis performance charts below, bars show measured values on the left axis. Lines use the right axis to show the percentage increase in throughput or reduction in latency relative to vLLM-Router 0.1.15 at the same concurrency. Higher is better. Values below the dashed blue line at 0% indicate a regression.

### 2. Colocated prefill and decode

**vLLM-Router delivered the highest output throughput and the lowest mean E2E in seven of the eight colocated tests.** It led at all four concurrency levels on H20-3e and at C16, C32, and C96 on Ascend 910C. Dynamo led on both metrics at C64 on Ascend 910C.

On H20-3e at C64, vLLM-Router delivered **1,788.05 output tokens/s**, up 5.51% over vLLM-Router 0.1.15, 12.41% over Dynamo, and 1.50% over SMG. At C128, throughput exceeded Dynamo's by 3.32% and SMG's by 3.45%. Compared with vLLM-Router 0.1.15, it completed 140 more requests in the hour, with about 16 fewer output tokens per request on average.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png" alt="Colocated H20-3e output throughput and gains over vLLM-Router 0.1.15 at 8, 32, 64, and 128 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9a. Colocated output throughput on H20-3e.</em>
</p>

On Ascend 910C, all four systems reached peak throughput at C64. vLLM-Router delivered **904.52 tokens/s**, 14.07% above vLLM-Router 0.1.15 (792.93 tokens/s) and 9.02% above SMG (829.68 tokens/s), but 3.74% below Dynamo (939.67 tokens/s). Throughput fell for all four systems at C96. vLLM-Router led at **572.67 tokens/s**, ahead of vLLM-Router 0.1.15, Dynamo, and SMG by 4.75%, 3.78%, and 7.72%, respectively.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png" alt="Colocated Ascend 910C output throughput peaks at C64. Dynamo reaches 939.67 tokens/s and vLLM-Router reaches 904.52 tokens/s." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9b. Colocated output throughput on Ascend 910C.</em>
</p>

On H20-3e at C128, **vLLM-Router's mean E2E was 69.47 seconds**, down 1.71%, 6.02%, and 3.80% relative to vLLM-Router 0.1.15, Dynamo, and SMG, respectively. P99 was 0.76 seconds higher than Dynamo's.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png" alt="Colocated H20-3e request latency in seconds and percentage reductions relative to vLLM-Router 0.1.15 for the mean, P50, P95, and P99." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10a. Colocated E2E on H20-3e.</em>
</p>

On Ascend 910C at C64, **vLLM-Router reduced mean E2E by 12.66% and P99 by 17.18%** relative to vLLM-Router 0.1.15. Of the 6.60 seconds saved per request, 5.90 seconds came from decoding after the first token. Mean E2E was 45.50 seconds for vLLM-Router, 43.75 for Dynamo, and 47.33 for SMG. Compared with SMG, vLLM-Router reduced mean E2E by 3.87%, but P99 rose by 6.24%, from 325.13 to 345.41 seconds. Dynamo had the lowest P99 at 315.47 seconds.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png" alt="Colocated request latency on Ascend 910C. At C64, Dynamo has the lowest mean E2E and P99. vLLM-Router has the lowest mean at C16, C32, and C96." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10b. Colocated E2E on Ascend 910C.</em>
</p>

On H20-3e at C128, **mean TTFT fell from 21.23 seconds with vLLM-Router 0.1.15 to 15.65 seconds**, a 26.26% reduction. During that hour, the L1 tokenizer cache reused token IDs for about 704 million input tokens. On Ascend 910C, **vLLM-Router reduced mean TTFT at all four concurrency levels** by 12.00%–21.73% relative to vLLM-Router 0.1.15 and 1.63%–21.15% relative to Dynamo. Compared with SMG, its mean TTFT was 7.11% higher at C16 and 0.86%, 13.15%, and 11.92% lower at C32, C64, and C96, respectively.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-ttft.png" alt="Colocated H20-3e TTFT in seconds and percentage reductions relative to vLLM-Router 0.1.15 for the mean, P50, P95, and P99." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 11a. Colocated TTFT on H20-3e.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-ttft.png" alt="Colocated TTFT on Ascend 910C. vLLM-Router has the lowest mean at C32, C64, and C96. SMG leads at C16." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 11b. Colocated TTFT on Ascend 910C.</em>
</p>

At C64 on Ascend 910C, vLLM-Router's mean TPOT was 75.21 ms, 17.92% lower than with vLLM-Router 0.1.15 and 6.33% lower than with SMG, but slightly higher than Dynamo's 74.87 ms. Compared with Dynamo, vLLM-Router returned the first token 41.62 ms sooner on average, but spent 1.79 seconds longer generating the remaining tokens, more than offsetting the TTFT gain.

On H20-3e at C64, vLLM-Router had the lowest mean TPOT of the four systems. At C128 on H20-3e, more sequences decoded concurrently and mean TPOT rose to 65.31 ms, compared with 57.86 ms for vLLM-Router 0.1.15. The first token arrived 5.58 seconds sooner, offsetting 4.37 additional seconds spent generating the remaining tokens. **Mean E2E fell by 1.21 seconds overall.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png" alt="Colocated H20-3e TPOT in milliseconds and percentage reductions relative to vLLM-Router 0.1.15 for the mean, P50, P95, and P99." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12a. Colocated TPOT on H20-3e.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png" alt="Colocated TPOT on Ascend 910C. Mean TPOT at C64 is 74.87 ms for Dynamo and 75.21 ms for vLLM-Router." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12b. Colocated TPOT on Ascend 910C.</em>
</p>

At C128 on H20-3e, we split the 6,727 matched requests into first turns and follow-ups, counting turns separately for each main agent and subagent. **vLLM-Router had the lowest mean TTFT on both first turns and follow-ups.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png" alt="Mean TTFT per conversation for first turns and follow-ups. The two right groups show main agents returning within 10 seconds and after more than a minute." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 13. Mean TTFT by conversation for colocated serving on H20-3e at C128. The right panel includes only main-agent follow-ups.</em>
</p>

For main agents, all four systems had lower mean TTFT after gaps of 10 seconds or less than after gaps longer than a minute.

**Compared with vLLM-Router 0.1.15, vLLM-Router distributed first turns more evenly and reduced queueing across turns.** Consistent hashing keeps sending a session to the replica chosen by its ID. Before binding a program, vLLM-Router checks active programs, engine queue depth, and KV capacity, then compares outstanding work and the new request's uncached tokens. At C128 on H20-3e, both builds achieved prefix hit rates near 95%. Across four replicas, the mean number of running sequences rose from 107.03 to 118.73, while mean engine queue time fell from 19.58 to 8.52 seconds, **a 56.5% reduction**.

**Compared with Dynamo, vLLM-Router separates program admission from placement so it can balance live inference load across eligible replicas.** In our configuration, [ThunderAgent](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/router-plugins/builtin/src/thunderagent/request_classifier/scheduler.rs) preferred the eligible replica with the fewest tokens assigned to active programs. Dynamo's [KV selector](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/kv-router/src/scheduling/queue.rs#L137-L160) honored that choice while the replica remained eligible. vLLM-Router compared concurrency, remaining prefill work, and potential prefix reuse. Mean first-turn TTFT was 14.54 seconds with vLLM-Router and 37.85 seconds with Dynamo, **a reduction of 23.31 seconds (61.6%)**.

**Compared with SMG, vLLM-Router lets one admission cover multiple turns of the same program.** SMG admits each request separately. Once its global in-flight limit is reached, follow-up requests must also wait. vLLM-Router keeps a program admitted for a dynamic TTL so the next turn can skip readmission if the tool returns quickly. Mean follow-up TTFT was 17.56 seconds with vLLM-Router and 20.79 seconds with SMG, **a reduction of 3.23 seconds (15.5%)**.

### 3. Disaggregated prefill and decode

**vLLM-Router had the lowest mean TTFT at all four concurrency levels on H20-3e.** It led in output throughput at C8, C32, and C128.

At C128, throughput reached **2,275.10 output tokens/s**, up 2.28% over vLLM-Router 0.1.15, 9.63% over Dynamo, and 1.27% over SMG. At C64, SMG led with 1,979.58 tokens/s and vLLM-Router trailed by 1.25%.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-throughput.png" alt="Disaggregated H20-3e output throughput and gains over vLLM-Router 0.1.15. vLLM-Router leads at C8, C32, and C128. SMG leads at C64." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 14. Disaggregated output throughput on H20-3e.</em>
</p>

At C8, C32, and C64, vLLM-Router had higher P99 E2E than all three baselines. **At C128, it had the lowest mean and P99 E2E**, at 56.20 seconds and 266.56 seconds, respectively. Mean E2E was 8.86% lower than with vLLM-Router 0.1.15, 19.04% lower than with Dynamo, and 9.24% lower than with SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-e2e.png" alt="Mean, P50, P95, and P99 request latency with disaggregated serving on H20-3e. vLLM-Router has the lowest mean and P99 at C128." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 15. Disaggregated E2E on H20-3e.</em>
</p>

At C128, **vLLM-Router's mean TTFT was 37.64 seconds**, compared with 41.30 seconds for vLLM-Router 0.1.15, 51.90 seconds for Dynamo, and 44.17 seconds for SMG. P99 TTFT was higher than Dynamo's.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-ttft.png" alt="Mean, P50, P95, and P99 TTFT with disaggregated serving on H20-3e. vLLM-Router has the lowest mean at every concurrency level." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 16. Disaggregated TTFT on H20-3e.</em>
</p>

Mean TPOT at C128 was 20.65 ms, down from 21.73 ms with vLLM-Router 0.1.15 but about 1 ms higher than with Dynamo and SMG. **Against Dynamo and SMG, the E2E improvement came primarily from returning the first token sooner.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-tpot.png" alt="Disaggregated H20-3e TPOT in milliseconds and percentage reductions relative to vLLM-Router 0.1.15 for the mean, P50, P95, and P99." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 17. Disaggregated TPOT on H20-3e.</em>
</p>

**Compared with vLLM-Router 0.1.15, vLLM-Router balanced prefill work more evenly while preserving cross-turn KV reuse on D.** vLLM-Router 0.1.15 uses consistent hashing to bind each session to a fixed pair of P and D replicas. vLLM-Router combines session affinity on D with per-turn selection of P based on each P replica's remaining work and the number of tokens it would need to recompute. At C128, both versions had P-side prefix hit rates near 95%. The mean absolute gap between the two P queue lengths fell from 29.22 to 9.33 requests, **a 68.1% reduction**. Mean engine queue time fell from 29.27 to 14.88 seconds on P and from 6.98 to 1.58 seconds on D. Including gateway waits, **matched requests finished 6.88 seconds sooner on average**.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png" alt="Average absolute gap between prefill queue lengths and average total running decode sequences at C128." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 18. Disaggregated serving at C128, sampled about every 15 seconds. The left panel shows the mean absolute difference between the two P queue lengths. Smaller values indicate more evenly distributed queues. The right panel shows the mean number of sequences running across both D replicas.</em>
</p>

**Compared with Dynamo, vLLM-Router used live prefill progress to weigh prefix reuse against the load on each P.** With [soft affinity on P](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/llm/src/kv_router/prefill_router/activation.rs#L378-L392) enabled, Dynamo kept the same P across turns in all 6,093 consecutive request pairs we could trace. vLLM-Router used worker progress reports to compare remaining prefill work, queued work, and the current turn's recomputation cost when selecting P on every turn. The mean gap between P queue lengths was **40.8% smaller** than Dynamo's (Figure 18, left). **On D, vLLM-Router managed in-flight requests to overlap prefill and decode.** Each D replica could run up to 32 sequences and have up to 48 requests in flight, allowing prefill for later requests to proceed during decode. Across both D replicas, the mean number of running sequences rose from 37.91 with Dynamo to 43.80 with vLLM-Router, **a 15.5% increase** (Figure 18, right).

**Compared with SMG, vLLM-Router keeps programs admitted across turns through Agent-Aware admission control and schedules each dispatch based on D capacity and prefill cost.** SMG admits each request separately. vLLM-Router binds a program to D on its first turn and releases the request's in-flight slot when the turn ends. A program can continue within its TTL. On expiry, it frees admission capacity while keeping its original D binding. When dispatching to P, the scheduler favors requests that need less prefill work. Requests that reach the wait threshold take priority so that longer requests do not keep yielding to shorter ones.

## Takeaways

**Multi-turn agent inference opens up new opportunities for cluster scheduling.** Requests from the same task share much of their context, and tool calls make the demand for inference intermittent. Improving performance means reusing prior computation while keeping the cluster's compute resources busy.

vLLM-Router extends scheduling from individual requests to multi-turn programs. A two-level tokenizer cache avoids repeated encoding. Agent-Aware admission control, KV-aware load balancing, and session affinity work together to manage program concurrency, distribute work, and reuse cached state. With disaggregated serving, we can redistribute prefill work on each turn while keeping the session close to its cached KV on the decode replica.
