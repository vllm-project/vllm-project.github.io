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

*Optimizing throughput and latency for multi-turn agent inference by balancing cluster load and reusing cached prefixes across turns.*

**With a 95% prefix cache hit rate, why do requests still spend nearly 20 seconds in the queue?**

We replayed AgentX Full traces on 16 NVIDIA H20-3e GPUs. With 128 concurrent sessions and colocated prefill and decode, both vLLM-Router 0.1.15 and the new vLLM-Router achieved a prefix cache hit rate of about 95%. The new scheduler cut mean engine queueing time from 19.58 seconds to 8.52 seconds, **a 56.5% reduction**.

A coding session in AgentX typically spans many model calls. After the first turn, the agent uses the model's output to look up code or run tests, appends the tool results to the context, and calls the model again. Consecutive turns share much of their input, so later requests usually return to the same replica to reuse its key-value (KV) cache.

**That first placement shapes the distribution of work for many turns to come.** When several sessions return to the same replica after their tools finish, every request can hit the cache and still have to queue there while other replicas have compute to spare.

How can we reuse computation across turns while balancing load across the cluster? [vLLM-Router](https://github.com/vllm-project/router) schedules entire multi-turn programs as well as individual requests to improve throughput and reduce request latency.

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

Tool calls between rounds of inference make each session's demand for compute intermittent. When a model request finishes, the task may be complete or the agent may simply be waiting for a tool. Of the 28,051 inter-turn gaps in AgentX 256k, 79.3% lasted at most 10 seconds. Gaps longer than a minute accounted for just 12.3% of intervals but 89.2% of the total time between turns (Figure 2).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png" alt="Short intervals dominate the count, while intervals over a minute account for most elapsed time." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 2. The 28,444 top-level requests across 393 AgentX 256k sessions yielded 28,051 inter-turn gaps. We used <code>think_time</code> between consecutive top-level requests in the same session, including zero-length gaps. The median was 2.40 seconds. We capped each gap at 600 seconds when summing durations. Gaps can include tool execution and time spent waiting for user input.</em>
</p>

When many sessions run concurrently, **scheduling each request independently can hide the future demand of unfinished tasks.** If a replica takes on many new tasks during short tool calls, returning agents compete with them for compute and memory bandwidth. Even with a full prefix hit, repeated queueing delays the first token. Under memory pressure, the engine may evict KV blocks and have to recompute the prefix. Reserving capacity throughout long tool calls, however, can delay new tasks and leave resources idle.

**vLLM-Router extends scheduling from individual requests to multi-turn programs.** Agent-Aware admission control uses program progress, inter-turn gaps, and replica resource availability to decide when to admit, continue, pause, or resume a program. This keeps ongoing tasks moving while making efficient use of limited compute and KV capacity.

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

**Agent-Aware admission control operates at the level of a [Program](https://github.com/vllm-project/router/tree/main/docs/program_scheduling).** vLLM-Router uses a Program ID to link requests across turns of the same agent so they share admission state. Within a single user task, the main agent and its subagents can use distinct Program IDs and apply for admission independently (Figure 7).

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

- **Prefill Progress.** vLLM-Router estimates each request's prefill work at dispatch. The P worker streams the remaining token count over gRPC. These updates let the scheduler subtract completed work and revise the estimate upward when fewer tokens hit the cache than expected. On each turn, the scheduler adds up the remaining in-flight work, queued work, and tokens to recompute for the new request on each P. It favors the P with the least total work.
- **Local prefill on D (Prefill Bypass).** If D supports local prefill, is idle, and can reuse a cached prefix, vLLM-Router can bypass P when the uncached fraction of the input is small or the candidate P is busy. D rechecks the recomputation budget before execution. If the work fits, D computes the missing suffix and decodes locally, avoiding both the queue on P and the KV transfer. Otherwise, P handles prefill.

### 4. Session affinity

**Session affinity uses the Program ID to look up an existing binding.** The scheduler reuses the execution replica in colocated serving and the D replica in disaggregated serving. Even when the prefill placement changes, the same D can reuse its local KV.

**Admission and affinity have different lifetimes.** A paused program can keep its binding. When it resumes, the scheduler first tries the original replica and selects another if that replica has left the pool. A binding does not pin KV blocks in memory. Reuse still depends on a matching prefix and resident blocks.

## 3. AgentX results

### 1. Experimental setup

**Model and engine.** We ran DeepSeek-V4.1-Flash-1017 with DSpark speculative decoding on both platforms. Our vLLM 0.32.0 configuration enabled prefix caching and limited each data-parallel (DP) rank to 32 concurrent sequences and 8,192 tokens per batch. On Ascend 910C, we used W4A8 quantization.

**Worker configuration.** For the disaggregated vLLM-Router runs, we used patched vLLM 0.32.0 workers. P workers reported how many tokens remained to prefill for each request. D workers checked their local KV cache to verify that the uncached suffix fit their prefill budget.

**Hardware.** Both clusters had two servers. Each NVIDIA H20-3e server had 8 GPUs with 140 GB per GPU. Each Ascend 910C server had 16 dies with 64 GB per die.

**Deployment and parallelism.** We followed the [vLLM Recipes](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash). On H20-3e, each node used TP4 × DP2. Both nodes handled prefill and decode in colocated serving. In disaggregated serving, we dedicated one node to each stage. On Ascend 910C, we tested only colocated serving, with DP4 × TP4 per node.

**Workload.** We replayed AgentX Full (`semianalysis_cc_traces_weka_062126`) on both clusters. The dataset contains 393 source sessions and 98,827 model requests. The [InferenceX AgentX Harness 1.0.14](https://github.com/SemiAnalysisAI/agentx-harness/tree/agentx-v1.0.14) sent streaming HTTP requests in the original turn order, preserving subagent dependencies. When a trace and all its subtasks were idle, the harness capped the gap at 300 seconds. When the entire replay was idle, it capped the gap at 10 seconds. On both platforms, each data point came from a single replay with a one-hour measurement window and random seed 42.

We compared vLLM-Router, vLLM-Router 0.1.15, Dynamo, and SMG on both platforms. We kept each system's deployment settings fixed and varied only the number of concurrent sessions (C). We tested C8, C32, C64, and C128 on H20-3e and C16, C32, C64, and C96 on Ascend 910C.

| System | Router-to-worker protocol | Features enabled |
| --- | --- | --- |
| vLLM-Router | gRPC | Tokenizer cache, Agent-Aware admission control, KV-aware load balancing, session affinity |
| vLLM-Router 0.1.15 | HTTP | Consistent hashing |
| Dynamo v1.7.0 | gRPC | Tokenizer cache, KV-aware routing, session affinity, ThunderAgent admission |
| SMG v1.15.0 | gRPC | Tokenizer cache, KV-aware routing, session affinity, global priority admission with one request class |

**Metrics.** We counted successful requests that started and finished within the measurement window. Output throughput is the number of output tokens divided by the window length in seconds. We report the mean, P50, P95, and P99 for time to first token (TTFT), time per output token (TPOT), and end-to-end request latency (E2E).

**Reading the charts.** Both vertical axes use linear scales. Bars show measured values on the left axis. Lines on the right axis show the percentage increase in throughput or reduction in latency relative to vLLM-Router 0.1.15 at the same concurrency. The dashed blue line marks 0%. Positive values indicate an improvement and negative values a regression.

### 2. Colocated prefill and decode

We tested colocated serving at four concurrency levels on H20-3e and four on Ascend 910C. **Across all eight tests, vLLM-Router achieved the highest output throughput and the lowest mean E2E of the four systems.**

On H20-3e at C64, vLLM-Router delivered **1,788.05 output tokens/s**, up 5.51% over vLLM-Router 0.1.15, 12.41% over Dynamo, and 1.50% over SMG. At C128, throughput exceeded Dynamo's by 3.32% and SMG's by 3.45%. **At C128, vLLM-Router and version 0.1.15 delivered nearly identical throughput** (1,854.10 vs. 1,851.55 tokens/s, a 0.14% difference). vLLM-Router completed 140 more requests in the hour, with about 16 fewer output tokens per request on average.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png" alt="Colocated H20-3e output throughput and gains over vLLM-Router 0.1.15 at 8, 32, 64, and 128 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9a. Colocated output throughput on H20-3e.</em>
</p>

On Ascend 910C, all four systems reached peak throughput at C64. At C64, output throughput rose from 792.93 tokens/s with vLLM-Router 0.1.15 to **994.85 tokens/s with vLLM-Router, a gain of 25.47%**. vLLM-Router outperformed Dynamo (939.67 tokens/s) by 5.87% and SMG (829.68 tokens/s) by 19.91%. At C16 and C32, vLLM-Router delivered 533.45 and 768.38 tokens/s, respectively, ahead of SMG by 2.13% and 0.58%. Throughput fell for all four systems at C96, where vLLM-Router still led at 572.67 tokens/s.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png" alt="Colocated output throughput on Ascend 910C peaks at C64 for all four systems. vLLM-Router leads with 994.85 tokens/s, followed by Dynamo at 939.67 tokens/s." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9b. Colocated output throughput on Ascend 910C.</em>
</p>

On H20-3e at C128, **vLLM-Router's mean E2E was 69.47 seconds**, down 1.71%, 6.02%, and 3.80% relative to vLLM-Router 0.1.15, Dynamo, and SMG, respectively. P99 was 0.76 seconds higher than Dynamo's.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png" alt="Colocated H20-3e request latency in seconds and percentage reductions relative to vLLM-Router 0.1.15 for the mean, P50, P95, and P99." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10a. Colocated E2E on H20-3e.</em>
</p>

On Ascend 910C at C64, **vLLM-Router reduced mean E2E by 26.45% and P99 by 33.39%** relative to vLLM-Router 0.1.15. Mean E2E fell from 52.09 to 38.31 seconds. Of the 13.78 seconds saved, 12.71 came from generating the tokens after the first. Mean E2E was 12.43% lower than Dynamo's and 19.05% lower than SMG's. P99 was also lower at 277.81 seconds, compared with 315.47 seconds for Dynamo and 325.13 for SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png" alt="Colocated request latency on Ascend 910C. At C64, vLLM-Router has a mean E2E of 38.31 seconds and a P99 of 277.81 seconds, both the lowest among the four systems." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10b. Colocated E2E on Ascend 910C.</em>
</p>

On H20-3e at C128, **mean TTFT fell from 21.23 seconds with vLLM-Router 0.1.15 to 15.65 seconds**, a 26.26% reduction. During that hour, vLLM-Router reused the tokenization results for about 704 million tokens through the L1 cache. On Ascend 910C, vLLM-Router reduced mean TTFT by 12.00%–33.35% relative to version 0.1.15 across the four concurrency levels. At C64, mean TTFT fell from 3.21 to 2.14 seconds, 16.23% lower than Dynamo's and 26.04% lower than SMG's. At C16, SMG had the lowest mean TTFT (914 ms), with vLLM-Router 2.67% higher at 938 ms.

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

At C64 on Ascend 910C, vLLM-Router's mean TPOT was **63.72 ms**, 30.46% lower than with version 0.1.15, 14.89% lower than with Dynamo, and 20.64% lower than with SMG. At C64 on H20-3e, vLLM-Router also had the lowest mean TPOT of the four systems. At C128 on H20-3e, more sequences decoded concurrently and mean TPOT was higher than with version 0.1.15 (65.31 vs. 57.86 ms). The first token arrived 5.58 seconds sooner, offsetting 4.37 additional seconds spent generating the remaining tokens. **Mean E2E fell by 1.21 seconds overall.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png" alt="Colocated H20-3e TPOT in milliseconds and percentage reductions relative to vLLM-Router 0.1.15 for the mean, P50, P95, and P99." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12a. Colocated TPOT on H20-3e.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png" alt="Colocated TPOT on Ascend 910C. At C64, vLLM-Router records a mean of 63.72 ms, down 30.46% from vLLM-Router 0.1.15." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12b. Colocated TPOT on Ascend 910C.</em>
</p>

Figure 11a includes all requests each system successfully completed within the measurement window. To compare TTFT for the same model calls, Figure 13 includes only requests that all four systems completed at C128. We matched requests by source trace (`source_trace_id`), agent session (`conversation_id`), and turn (`turn_index`). We excluded cancellations, errors, requests skipped for exceeding the context limit, and requests that did not finish within the window. Of 6,728 matches, one had differing output lengths across systems, leaving **6,727 matched requests**.

We counted turns separately for the main agent and each subagent, giving every matched request equal weight. Across 1,232 first turns, vLLM-Router had the lowest TTFT for all four statistics, with a mean of 14.54 seconds, P50 of 9.58, P95 of 44.18, and P99 of 65.00. Across 5,495 follow-ups, vLLM-Router had the lowest mean (17.40 seconds) and P99 (85.10 seconds). Dynamo had the lowest P50 (6.19 seconds), and SMG had the lowest P95 (44.47 seconds).

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png" alt="Mean, P50, P95, and P99 TTFT for matched first turns and follow-ups, then for main-agent follow-ups after gaps of at most 10 seconds or over 60 seconds." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 13. TTFT for colocated serving on H20-3e at C128, with equal weight for each matched request.</em>
</p>

For main-agent follow-ups, we compared 1,502 requests after gaps of 10 seconds or less with 228 requests after gaps longer than 60 seconds. All four systems had lower mean TTFT in the short-gap group. Dynamo had the lowest mean TTFT after short gaps (15.56 seconds), compared with 17.72 seconds for vLLM-Router. After long gaps, vLLM-Router had the lowest mean (24.27 seconds). The two groups contain different requests, so this comparison cannot isolate the effect of gap duration on TTFT.

**Compared with vLLM-Router 0.1.15, vLLM-Router distributed first turns more evenly and reduced queueing on later turns.** Version 0.1.15 uses consistent hashing on the session ID to select a replica and sends follow-ups to that same replica. Before binding a program, vLLM-Router checks active programs, engine queue depth, and KV capacity, then compares outstanding work and the new request's uncached tokens. At C128 on H20-3e, both builds achieved prefix hit rates near 95%. Across four replicas, the mean number of running sequences rose from 107.03 to 118.73, while mean engine queue time fell from 19.58 to 8.52 seconds, **a 56.5% reduction**.

**Compared with Dynamo, vLLM-Router separates program admission from placement so it can balance live inference load across eligible replicas.** In our configuration, [ThunderAgent](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/router-plugins/builtin/src/thunderagent/request_classifier/scheduler.rs) preferred the eligible replica with the fewest tokens assigned to active programs. Dynamo's [KV selector](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/kv-router/src/scheduling/queue.rs#L137-L160) honored that choice while the replica remained eligible. vLLM-Router compared concurrency, remaining prefill work, and potential prefix reuse. Mean first-turn TTFT was 14.54 seconds with vLLM-Router and 37.85 seconds with Dynamo, **a reduction of 23.31 seconds (61.6%)**.

**Compared with SMG, vLLM-Router lets one admission cover multiple turns of the same program.** SMG admits each request separately. Once its global in-flight limit is reached, follow-up requests must also wait. vLLM-Router can keep a program admitted for a dynamic TTL during a tool call. A follow-up that arrives within that period can continue without readmission. For the matched follow-ups at C128, mean TTFT was 17.40 seconds with vLLM-Router and 20.26 seconds with SMG, **a reduction of 2.87 seconds (14.14%)**.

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

**Compared with vLLM-Router 0.1.15, vLLM-Router balanced prefill work more evenly while preserving cross-turn KV reuse on D.** vLLM-Router 0.1.15 uses consistent hashing to bind each session to a fixed pair of P and D replicas. vLLM-Router combines session affinity on D with per-turn selection of P based on each P replica's remaining work and the number of tokens it would need to recompute. At C128, both versions had P-side prefix hit rates near 95%. The mean absolute gap between the two P queue lengths fell from 29.22 to 9.33 requests, **a 68.1% reduction**. Mean engine queue time fell from 29.27 to 14.88 seconds on P and from 6.98 to 1.58 seconds on D. Using the same source trace, agent session, and turn keys as in Figure 13, we matched 7,252 requests that all four systems completed within the measurement window with identical output lengths. Including gateway waits, mean E2E for this subset fell from 62.978 seconds with vLLM-Router 0.1.15 to 56.095 seconds with vLLM-Router, **a reduction of 6.88 seconds**.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png" alt="Average absolute gap between prefill queue lengths and average total running decode sequences at C128." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 18. Disaggregated serving at C128, sampled about every 15 seconds. The left panel shows the mean absolute difference between the two P queue lengths. Smaller values indicate more evenly distributed queues. The right panel shows the mean number of sequences running across both D replicas.</em>
</p>

**Dynamo and vLLM-Router differ in how they select prefill replicas.** With [soft affinity on P](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/llm/src/kv_router/prefill_router/activation.rs#L378-L392) enabled, Dynamo kept the same P across all 6,093 pairs of consecutive requests. vLLM-Router used progress reports from P workers to weigh remaining computation, queued work, and the current turn's recomputation cost when selecting P on each turn. The mean gap between the two P queue lengths was **40.8% smaller** than Dynamo's (Figure 18, left). Over the same measurement window, the two D replicas ran an average of 43.80 sequences concurrently with vLLM-Router, **15.5% more** than Dynamo's 37.91 (Figure 18, right).

**SMG admits individual requests. vLLM-Router manages admission across turns at the program level.** SMG admits requests up to a global limit and queues both first turns and follow-ups in arrival order. vLLM-Router binds the program to D on the first turn and releases each request's in-flight slot at the end of the turn. The program can continue within its retention period. When that period expires, it releases admission capacity but keeps its D binding. When multiple requests wait for the same D, vLLM-Router prioritizes those that need less recomputation while preventing long requests from repeatedly giving way. During the C128 measurement window, the counter for dispatches prioritized by recomputation cost increased by 5,262 and the counter for dispatches prioritized by wait time increased by 1,593. Compared with SMG, vLLM-Router reduced mean TTFT from 44.17 to 37.64 seconds and **mean E2E by 9.24%**.

## Summary and outlook

**Multi-turn agent inference opens up new opportunities for cluster scheduling.** Requests from the same task share much of their context, and tool calls make the demand for inference intermittent. Improving performance means reusing prior computation while keeping the cluster's compute resources busy.

vLLM-Router extends scheduling from individual requests to multi-turn programs. A two-level tokenizer cache avoids repeated encoding. Agent-Aware admission control, KV-aware load balancing, and session affinity work together to manage program concurrency, distribute work, and reuse cached state. With disaggregated serving, we can redistribute prefill work on each turn while keeping the session close to its cached KV on the decode replica.

**Reinforcement learning (RL).** In multi-turn rollouts, a few long trajectories can delay an entire batch. We plan to explore scheduling at the trajectory level, using each trajectory's progress and replica load to place subsequent inference requests and shorten the time to complete the batch.

**Online tuning through recursive self-improvement (RSI).** The best scheduling parameters can change as context lengths, tool runtimes, and session concurrency vary. We plan to use feedback on queueing delays, cache reuse, and throughput to adjust admission limits, retention periods, and placement weights online and continuously evaluate the effects.

## Quick start

[KV-aware program scheduling](https://github.com/vllm-project/router/pull/797) is available on the vLLM-Router `main` branch. Start by enabling [prefix caching and KV events](https://github.com/vllm-project/router/blob/main/docs/load_balancing/kv_aware.md#configure-the-workers) on your gRPC workers.

For **colocated serving**, this example enables KV-aware routing and checks capacity before binding a new program to a replica. It assumes two workers serving a full-attention model.

```bash
vllm-router --worker-urls grpc://worker-0:50051 grpc://worker-1:50051 \
  --enable-program-scheduling --policy kv_aware \
  --program-scheduling-config-json '{"capacity_first_binding":true,"binding_strategy":"kv_aware"}'
```

For **[disaggregated serving](https://github.com/vllm-project/router/blob/main/docs/program_scheduling/pd-program-scheduling.md#static-grpc-pd)**, use the same placement settings with static gRPC workers and NIXL pull. Configure KV capacity per D rank and disable batch-gain admission. Upstream vLLM supports `--enable-prefill-progress` on P through its Rust gRPC frontend. To bypass P for short suffixes, D must advertise local prefill support and enforce the token budget using its own KV cache.

In either deployment, send the same Program ID on every turn of a given agent.

```json
{
  "vllm_xargs": {
    "agentic_context": {
      "program_id": "task-1:agent-1"
    }
  }
}
```

## Acknowledgments

The vLLM-Router community worked together to improve scheduling for multi-turn agents. We especially thank the following teams and individuals.

- Bugen Zhao, Nick Hill, Roger Wang, Tianyu Guo, Kevin Luu, and others on the **Inferact team** supported the development and continued evolution of vLLM-Router.
- At **InferMatrix**, Hongsheng Liu, Hang Wu, Haichuan Hu, Tengwen Liang, TAI Ho Chiu Hero, Mingjue Zhu, Yu Wang, Weiqing Chen, Bingyu Liu, and Jianjuan Yang worked together to design and implement scheduling policies for multi-turn agents.
- **Yanchang Niu** contributed an early implementation of program scheduling.
- Xuxiong Chen, Yongchun Li, and their colleagues on the **China Merchants Bank development team** provided technical support to improve the reliability of KV events.

We also thank all the other open source contributors who submitted code, reviewed changes, reported issues, and shared their experience with vLLM-Router.
