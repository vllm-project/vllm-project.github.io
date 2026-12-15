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

Coding agents are changing the traffic that inference clusters serve. A single task can generate dozens of model requests as an agent retrieves code, runs tests, and appends the results to its context. Most of the next prompt may be text the model has already processed.

Returning to the same replica lets the agent reuse its key-value (KV) cache. But if too many sessions start on that replica, their later turns can keep joining the same queue. **How can we reuse work across turns while balancing load across the cluster?**

[vLLM-Router](https://github.com/vllm-project/router) treats the requests from one agent working on a task as a single program. We first determine which replicas can admit that program, then compare the work it would add to each. Session affinity carries that placement across turns.

## What makes multi-turn agents hard to schedule?

### Repeated tokenization of long prefixes

Coding agents typically send the full context again after appending a tool result. In one session from [SemiAnalysis's AgentX 256k traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k), the 40th request contained 131,264 input tokens. **Of those, 129,408 tokens (98.6%) matched the previous turn's prefix.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-session.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-session.png" alt="Input length and shared prefix over 40 top-level requests in one coding session." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 1. The first 40 top-level requests in an AgentX session. Green marks the shared prefix and orange the remaining input.</em>
</p>

Before inference, the tokenizer maps the input text to token IDs on the CPU. Even if the engine can reuse all the KV for a prefix, a frontend that tokenizes from scratch still processes the entire prompt. **At high concurrency, repeated tokenization can become a CPU bottleneck, delaying the first token and limiting throughput.**

### Tool calls and competition between sessions

When a request finishes, the agent may have completed its task or it may simply be waiting for a tool. The distinction matters when a replica takes on new work.

AgentX 256k contains 68,266 model requests across 393 sessions. Main agents issued 28,444 top-level requests, with a median of 48 per session. Of the gaps between consecutive top-level requests, **79.3% lasted at most 10 seconds. Gaps over a minute accounted for just 12.3% of intervals but 89.2% of the time between turns.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-turn-gaps.png" alt="Short intervals dominate the count, while intervals over a minute account for most elapsed time." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 2. The 28,051 inter-turn gaps include tool execution and user wait time. We capped each gap at 600 seconds.</em>
</p>

**Scheduling each request independently can hide the demand from agents about to resume.** If a replica admits many new tasks during short tool calls, returning agents compete with those tasks for compute and memory bandwidth. Even a full cache hit can wait in the queue. Under memory pressure, the engine may also evict KV blocks before the agent can reuse them. Keeping every session active throughout a long tool call, however, can delay new work while compute sits idle.

Agent-Aware admission control tracks the program across these gaps. It uses execution progress, time between turns, and replica capacity to decide when to admit, continue, pause, or resume a program.

### Prefix reuse versus replica load

The replica with the shortest queue may need to do the most prefill work. Across consecutive top-level requests to the same model, 52.5% shared more than 128,000 tokens. Within that group, the median number of input tokens beyond the shared prefix was just 1,600.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-shared-prefixes.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/agentx-shared-prefixes.png" alt="Distribution of shared prefixes and remaining input across consecutive requests to the same model." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 3. Prefix overlap across 27,723 consecutive request pairs within the same session and model, measured in 64-token blocks.</em>
</p>

The overlap in Figure 3 measures potential reuse. The prefill (P) worker can skip computation only for KV it can actually reuse. When prefill and decode (D) run separately and support incremental KV transfer, the KV already present on D also determines how much data P needs to send.

**Routing by load alone can underestimate recomputation and transfer costs. Routing by prefix match alone can concentrate enough work on one replica to erase the savings.** KV-aware load balancing weighs the work left on each candidate against the extra work the request would add.

### Switching replicas can interrupt KV reuse

The model's reply usually becomes part of the next prompt. Its KV lives on the replica that decoded it. A different replica may have to fetch or recompute that state even if the original replica has evicted nothing.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/worker-locality.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/worker-locality.png" alt="The share of unmatched input rises as a session rotates across more workers." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 4. Round-robin simulation over 28,444 top-level requests, grouped by session and model. We matched historical input prefixes only, with no eviction or cross-worker sharing.</em>
</p>

In the simulation, 3.1% of input tokens fell outside the locally matched prefix when each session used one replica. Rotating across four replicas raised that share to **11.2%**. Session affinity preserves the placement across turns so the next request can reuse locally cached work.

## How vLLM-Router schedules multi-turn agents

vLLM-Router uses the same token IDs for inference, capacity estimates, and prefix lookups on each worker. Agent-Aware admission control uses worker feedback to find replicas that can accommodate a program and leave room for its context to grow. This reduces the risk of evicting prefixes that other programs will soon need.

KV-aware load balancing compares the cost of serving the request on those replicas. Session affinity carries the chosen placement across turns. With disaggregated serving, we can keep the decode placement and choose a prefill worker on every turn.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/router-architecture.png" alt="Request preparation, Agent-Aware admission control, KV-aware load balancing, and session affinity connect to colocated or disaggregated vLLM workers." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 5. Cluster scheduling in vLLM-Router. Solid arrows show request dispatch. Dashed arrows carry worker feedback.</em>
</p>

### Worker integration and request preparation

With a Python HTTP worker, vLLM-Router can request token IDs from the backend. With a Rust gRPC worker, vLLM-Router renders the chat template and tokenizes locally. Prefix matching, inference, and retries share the same token IDs, avoiding a network round trip for tokenization and repeated work on the backend.

The **L0/L1 tokenizer cache** handles two common cases. L0 returns the token IDs for an exact input match. After an agent appends tool output, L1 reuses the longest matching prefix up to a verified tokenizer boundary and encodes the rest.

To isolate frontend costs from variations in model execution, we used two mock Rust gRPC workers that returned eight tokens per request. With L1 enabled, median frontend time fell from 58–70 ms to 3.2–3.5 ms across the tested concurrency levels. **Median time to first token (TTFT) at the client fell by 46.8–49.0%.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/l1-tokenizer-cache.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/l1-tokenizer-cache.png" alt="L1 on versus off at 8, 32, 64, and 128 concurrent requests. Median frontend preparation time fell below 3.5 ms at every level." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 6. Median time for template rendering and tokenization, total frontend preparation, and client TTFT. Bars show the reduction with L1 enabled.</em>
</p>

### Agent-Aware admission control

**A [Program](https://github.com/vllm-project/router/tree/main/docs/program_scheduling) is the unit of admission.** vLLM-Router uses a Program ID to associate requests from the same agent across turns. A main agent and its subagents can have separate IDs and qualify for admission independently.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/program-admission.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/program-admission.png" alt="Program admission and a timeline in which two sessions interleave inference with tool calls, then a third is admitted." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 7. A program can continue within its retention period (green) or reapply after a pause (orange).</em>
</p>

#### First-turn admission and capacity checks

With global queueing enabled, each model pool has a pending queue for new and resuming programs. A new program waits without committing to a replica, so the scheduler can reconsider placement as load changes. It excludes replicas that have reached their active-program limit or accumulated too many waiting requests.

**KV for this turn.** The scheduler estimates the turn's KV footprint from the input length and output budget. It checks available capacity using worker reports, falling back to the logical usage of active programs when reports are unavailable.

**Room for future turns.** Each reply and tool result can extend the context. The scheduler estimates growth from recent turns by multiplying the expected number of remaining turns by the average tokens added per turn. In colocated serving, this headroom affects admission, but the scheduler charges the program only for its current turn.

#### Confirming admission and dispatching each turn

Before admitting a program, the scheduler rechecks capacity on the execution replica for colocated serving or the D replica for disaggregated serving. This prevents concurrent admissions from counting the same capacity twice.

**One admission can cover multiple turns. Each request still needs to be dispatched.** To limit the backlog at D, the gateway can cap the number of requests in flight to each D replica. A request counts against that limit from dispatch to P until decode completes.

When several requests wait for the same D, the scheduler can favor those with less prefill work. Once the oldest eligible request has waited long enough, it goes first so that large requests do not keep yielding to smaller ones.

#### Estimating the cost of admission and retention

The cost model expresses both benefits and costs in units of time. It helps the scheduler decide when to expand a batch and how long to keep a program active between turns.

**Batching.** If a colocated replica can fit the current turn but lacks headroom for growth, the scheduler estimates how much decode time a larger batch could save given its size and total context length. It relaxes the growth check only if those savings cover the added prefill work and expected recomputation. In disaggregated serving, a D replica without enough growth headroom is ineligible.

**Dynamic retention (Progress-TTL).** To set a program's time to live (TTL) after each turn, the scheduler fits a log-normal distribution to the replica's recent inter-turn gaps. For each candidate retention period, it estimates the probability of a follow-up arriving in time. It estimates the cost of recomputing the prefix from the tokens at risk and the impact of prefill on concurrent decoding.

A program waiting for a tool still counts toward the active-program limit, even as the engine processes other requests. When the replica reaches that limit, retaining the program can delay new admissions. The model uses the expected time retained as an estimate of that cost.

> Expected net time saved = probability of returning before expiry × estimated recomputation time − expected time retained.

Retention ends when the next request arrives or the timer expires, whichever comes first. The scheduler chooses the retention period with the highest estimated net benefit. Pausing immediately is always an option and is the default when there is too little history. Progress-TTL is on by default for colocated program scheduling and can also run on D.

#### Continuing, pausing, and resuming a program

A program that returns before expiry keeps its admission. If the new turn exceeds the reservation, the scheduler rechecks capacity.

On expiry, the program pauses and releases its logical capacity. The engine controls which physical KV blocks stay resident. The next turn applies for admission again. With colocated global queueing, the scheduler first tries the previous replica. Programs that reach the wait limit get priority, and a program at its consecutive-turn limit yields once to a peer of equal priority.

An explicit end signal clears the program's state after outstanding requests finish. The scheduler also reclaims records for programs that remain paused too long without an end signal.

### KV-aware load balancing

**For each eligible replica, vLLM-Router estimates how much work the request would add and how much work is already outstanding.** Both estimates depend on what the worker has actually cached and computed.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/kv-aware-routing.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/kv-aware-routing.png" alt="A per-worker KV index and prefill progress feed the placement policy for both serving topologies." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 8. In the hybrid attention example, squares, rounded rectangles, diamonds, and trapezoids represent full, sliding-window, linear, and compressed sparse attention. The blue dashed line marks the common reuse boundary.</em>
</p>

#### Tracking KV across the cluster

vLLM-Router subscribes to worker events over ZeroMQ as workers store, evict, and clear KV blocks. It maintains a near-real-time prefix index for each replica using the engine's block and hash rules. A gap in event sequence numbers invalidates the affected index while vLLM-Router attempts replay.

Two details affect how much work a prefix match can save.

- **Tiered KV caches.** Device-resident blocks are immediately reusable. For host memory or external storage, the scheduler discounts the benefit by the cost of moving the blocks.
- **Hybrid attention.** Full attention needs a continuous prefix. Sliding-window attention needs the relevant window at the restart point. Linear attention may require an aligned checkpoint, and compressed sparse attention imposes alignment constraints. The index uses the longest prefix that all cache groups can restore.

#### Weighing prefix reuse against live load

With **colocated P/D**, vLLM-Router takes the larger of the gateway's in-flight request count and the worker's reported count to reduce the effect of reporting lag. On the first turn, it adds the remaining prefill work to the incoming request's uncached tokens and multiplies that sum by the projected request count after placement. It favors the lowest score. If no candidate has a prefix hit, it compares active request counts first and breaks ties using remaining prefill work.

With **disaggregated P/D**, vLLM-Router favors the D replica with the smallest projected context footprint. KV already present on D adds no new occupancy and can also be skipped during incremental transfer. Each turn then offers a choice between remote prefill and computing a small suffix locally on D.

- **Prefill progress.** A gRPC worker reports how many tokens remain to be computed. Each report replaces the dispatch-time estimate, subtracting completed work or revising the estimate upward after a smaller-than-expected cache hit. vLLM-Router weighs outstanding work, queued work, and the incoming request's uncached suffix when choosing P.
- **Prefill bypass.** An idle D with a reusable prefix can compute a small suffix locally, avoiding queueing at P and transferring KV. A short suffix or a busy P can trigger the policy, subject to the local work limit. If the worker rechecks the request and finds too much work, it falls back to remote prefill.

### Session affinity

vLLM-Router looks up a program's binding by Program ID. It normally reuses the execution replica in colocated serving and the decode replica in disaggregated serving. Even when the prefill placement changes, the same D can reuse its local KV.

**Admission and affinity have different lifetimes.** Pausing a program can free capacity while preserving its binding. When it resumes, the scheduler first tries the original replica and selects another if that replica has left the pool. A binding does not pin KV blocks. Reuse still depends on a matching prefix and resident blocks.

## AgentX results

### Experimental setup

**Model and engine.** We ran DeepSeek-V4.1-Flash-1017 with DSpark speculative decoding. On NVIDIA H20-3e, we used vLLM 0.32.0 with prefix caching, up to 32 concurrent sequences and 8,192 batched tokens per data parallel (DP) rank. On Ascend 910C, we used W4A8 quantization.

**Hardware and deployment.** We followed [vLLM Recipes](https://recipes.vllm.ai/) on two platforms.

- **NVIDIA H20-3e.** Two nodes, each with eight 140 GB GPUs, using TP4 × DP2 per node. Both nodes ran prefill and decode in the colocated tests. For disaggregated serving, we dedicated one node to each stage.
- **Ascend 910C.** Two nodes, each with 16 dies and 64 GB per die, using DP4 × TP4 per node. We tested colocated serving only.

**Workload.** We replayed AgentX 256k traces, preserving inter-turn gaps and subagent dependencies. For each system and deployment, we held the configuration fixed and varied the number of concurrent sessions (C). On H20-3e, we used the [InferenceX AgentX Harness 1.0.14](https://github.com/SemiAnalysisAI/agentx-harness/tree/agentx-v1.0.14) to send streaming HTTP requests at C8, C32, C64, and C128. Each measurement window lasted one hour. On Ascend 910C, we compared the two vLLM-Router versions at C16, C32, C64, and C96.

On H20-3e, vLLM-Router used gRPC workers and development builds based on [d6d2811](https://github.com/vllm-project/router/commit/d6d2811e386acc51dca5d5999b32aee568f6282f) for colocated serving and [afd9ba3](https://github.com/vllm-project/router/commit/afd9ba37c240f6cae703c4c8d4b11b23790c2d08) with additional patches for [disaggregated serving](https://github.com/vllm-project/router/pull/650). We compared against three baselines.

| Baseline | Worker | Features enabled |
| --- | --- | --- |
| [vLLM-Router 0.1.15](https://github.com/vllm-project/router/tree/v0.1.15) | HTTP | Consistent hashing |
| Dynamo v1.7.0 | gRPC | Tokenizer cache, KV-aware routing, session affinity, ThunderAgent admission |
| SMG v1.15.0 | gRPC | Tokenizer cache, cache-aware routing, session affinity, global priority admission with one request class |

**Metrics.** We counted successful requests that started and finished within the measurement window. Output throughput is the total recorded output tokens divided by the window length in seconds. One completed SMG request in the colocated C128 run had no token count and was excluded from throughput. We report the mean, P50, P95, and P99 for TTFT, time per output token (TPOT), and end-to-end request latency (E2E). E2E includes gateway waiting time and excludes the gap between turns. We calculated differences before rounding.

Systems can reach different turns in one hour. For matched comparisons, we paired requests by trace, agent, and turn, keeping only requests that all four systems completed with the same output length. The results compare complete serving configurations. They do not isolate individual features.

### Colocated prefill and decode

**vLLM-Router delivered the highest output throughput and lowest mean E2E in all eight colocated tests across both platforms.**

On H20-3e at C64, vLLM-Router delivered **1,788.05 output tokens/s**, up 5.51% over vLLM-Router 0.1.15, 12.41% over Dynamo, and 1.50% over SMG. At C128, throughput exceeded Dynamo's by 3.32% and SMG's by 3.45%. Compared with vLLM-Router 0.1.15, it completed 140 more requests in the hour, but responses averaged about 16 fewer tokens, so output throughput grew by only 0.14%.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-throughput.png" alt="Output throughput for four colocated configurations on H20-3e, from 8 to 128 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9a. Colocated throughput on H20-3e. In the dual-axis charts, lines show measured values and bars show throughput gains or latency reductions relative to the baseline of the same color.</em>
</p>

On Ascend 910C, both versions peaked at C64. Throughput rose from 792.93 tokens/s with vLLM-Router 0.1.15 to **904.52 tokens/s**, a **14.07%** gain. Both slowed at C96, where vLLM-Router retained a 4.75% lead.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-throughput.png" alt="Colocated Ascend 910C output throughput peaks at 64 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 9b. Colocated throughput on Ascend 910C.</em>
</p>

On H20-3e at C128, mean E2E was **69.47 seconds**, down 1.71%, 6.02%, and 3.80% relative to vLLM-Router 0.1.15, Dynamo, and SMG, respectively. P99 was 0.76 seconds higher than Dynamo's.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-e2e.png" alt="Mean and percentile request latency on H20-3e with colocated prefill and decode." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10a. Colocated E2E on H20-3e.</em>
</p>

On Ascend 910C at C64, mean E2E fell **12.66%** and P99 fell **17.18%** compared with vLLM-Router 0.1.15. Of the 6.60 seconds saved per request, 5.90 seconds came after the first token.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-e2e.png" alt="Colocated Ascend 910C request latency across four concurrency levels." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 10b. Colocated E2E on Ascend 910C.</em>
</p>

On H20-3e at C128, mean TTFT fell from 21.23 seconds with vLLM-Router 0.1.15 to **15.65 seconds**, a **26.26%** reduction. During that hour, the L1 tokenizer cache reused token IDs for about 704 million input tokens. On Ascend 910C, mean TTFT fell by 12.00–21.73% across the four concurrency levels.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-ttft.png" alt="Colocated H20-3e TTFT and relative differences against the three comparison systems." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 11a. Colocated TTFT on H20-3e.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-ttft.png" alt="Mean and tail TTFT on Ascend 910C from 16 to 96 concurrent sessions." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 11b. Colocated TTFT on Ascend 910C.</em>
</p>

At C64, mean TPOT was 17.92% lower than with vLLM-Router 0.1.15 on Ascend 910C and the lowest of the four systems on H20-3e. At C128 on H20-3e, more sequences ran concurrently and mean TPOT rose to 65.31 ms, compared with 57.86 ms for vLLM-Router 0.1.15. The first token arrived 5.58 seconds sooner, offsetting 4.37 additional seconds spent generating the remaining tokens. **Each request finished 1.21 seconds sooner on average.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-tpot.png" alt="Colocated H20-3e TPOT across four systems, including mean and tail values." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12a. Colocated TPOT on H20-3e.</em>
</p>

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-910c-tpot.png" alt="Colocated Ascend 910C TPOT across four concurrency levels." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 12b. Colocated TPOT on Ascend 910C.</em>
</p>

To see where the latency gains came from, we split the 6,727 matched requests at C128 on H20-3e into 1,232 first turns and 5,495 follow-ups. Each main agent and subagent had its own first turn. **Most of the cumulative TTFT savings over Dynamo came on first turns. Against SMG, most came on follow-ups.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/colocated-h20-by-turn.png" alt="Mean TTFT per conversation for first and follow-up turns, with separate groups for main agents returning within 10 seconds or after more than a minute." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 13. TTFT at C128 on H20-3e. Each conversation contributes one mean per group. The right panel covers only main-agent follow-ups. The comparisons below give each request equal weight.</em>
</p>

**Compared with vLLM-Router 0.1.15, vLLM-Router distributed first turns more evenly and reduced queueing across turns.** Consistent hashing keeps sending a session to the replica chosen by its ID. Before binding a program, vLLM-Router checks active programs, engine queue depth, and KV capacity, then compares outstanding work and the new request's uncached tokens. Both builds achieved prefix hit rates near 95%. Across four replicas, the mean number of running sequences rose from 107.03 to 118.73, while mean engine queue time **fell 56.5%, from 19.58 to 8.52 seconds**.

**Compared with Dynamo, vLLM-Router separates program admission from placement so it can balance live inference load across eligible replicas.** In our configuration, [ThunderAgent](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/router-plugins/builtin/src/thunderagent/request_classifier/scheduler.rs) preferred the eligible replica with the fewest tokens assigned to active programs. Dynamo's [KV selector](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/kv-router/src/scheduling/queue.rs#L137-L160) honored that choice while the replica remained eligible. vLLM-Router compared concurrency, remaining prefill work, and potential prefix reuse. For main agents returning within 10 seconds, the gap was small (Figure 13, right). Across the 1,232 matched first turns, mean TTFT fell from 37.85 seconds with Dynamo to 14.54 seconds with vLLM-Router, **a reduction of 23.31 seconds (61.6%)**.

**Compared with SMG, vLLM-Router lets one admission cover multiple turns of the same program.** SMG admits each request separately. Once its global in-flight limit is reached, follow-up requests must also wait. vLLM-Router keeps a program admitted for a dynamic TTL so the next turn can skip readmission if the tool returns quickly. Across the 5,495 matched follow-up requests, mean TTFT fell from 20.26 seconds with SMG to 17.40 seconds with vLLM-Router, **a reduction of 2.87 seconds (14.1%)**.

### Disaggregated prefill and decode

**vLLM-Router had the lowest mean TTFT at all four concurrency levels on H20-3e.** It led in output throughput at C8, C32, and C128.

At C128, throughput reached **2,275.10 output tokens/s**, up 2.28% over vLLM-Router 0.1.15, 9.63% over Dynamo, and 1.27% over SMG. At C64, SMG led with 1,979.58 tokens/s and vLLM-Router trailed by 1.25%.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-throughput.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-throughput.png" alt="Output throughput on one prefill node and one decode node." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 14. Disaggregated throughput on H20-3e.</em>
</p>

At C8, C32, and C64, vLLM-Router had higher P99 E2E than all three baselines. At C128, it had the lowest mean and P99 E2E, **56.20 seconds** and **266.56 seconds**, respectively. Mean E2E was 8.86% lower than with vLLM-Router 0.1.15, 19.04% lower than with Dynamo, and 9.24% lower than with SMG.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-e2e.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-e2e.png" alt="Disaggregated H20-3e request latency by concurrency and percentile." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 15. Disaggregated E2E on H20-3e.</em>
</p>

At C128, mean TTFT was **37.64 seconds** for vLLM-Router, compared with 41.30 seconds for vLLM-Router 0.1.15, 51.90 seconds for Dynamo, and 44.17 seconds for SMG. P99 TTFT was higher than Dynamo's.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-ttft.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-ttft.png" alt="Mean and tail TTFT with disaggregated serving on H20-3e." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 16. Disaggregated TTFT on H20-3e.</em>
</p>

Mean TPOT at C128 was 20.65 ms, down from 21.73 ms with vLLM-Router 0.1.15 but about 1 ms higher than with Dynamo and SMG. **Against Dynamo and SMG, the E2E improvement came from returning the first token sooner.**

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-tpot.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-tpot.png" alt="Mean and tail time per output token under disaggregated serving." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 17. Disaggregated TPOT on H20-3e.</em>
</p>

**Compared with vLLM-Router 0.1.15, vLLM-Router balanced prefill work more evenly while preserving decode affinity.** Consistent hashing fixes both P and D for a session. vLLM-Router keeps the D binding and reconsiders P on every turn, weighing each replica's remaining work against the extra prefill work the turn would add.

At C128, both versions had P-side prefix hit rates near 95%. The mean absolute gap between the two P queue lengths **fell 68.1%, from 29.22 to 9.33 requests**. Mean engine queue time fell from 29.27 to 14.88 seconds on P and from 6.98 to 1.58 seconds on D. Including gateway waits, the 7,252 matched requests finished **6.88 seconds sooner** on average.

<p align="center">
  <a href="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png"><img src="/assets/figures/2026-12-15-vllm-router-agent-aware-scheduling/disaggregated-load.png" alt="Average absolute gap between prefill queue lengths and average total running decode sequences at C128." width="100%" loading="lazy"></a>
  <br>
  <em>Figure 18. Disaggregated serving at C128. The left panel shows the mean absolute difference between the two P queue lengths, sampled about every 15 seconds. The right panel shows the mean number of sequences running across both D replicas.</em>
</p>

**Compared with Dynamo, vLLM-Router used live prefill progress to weigh prefix reuse against the load on each P.** Dynamo ran with [soft affinity on P](https://github.com/ai-dynamo/dynamo/blob/v1.7.0/lib/llm/src/kv_router/prefill_router/activation.rs#L378-L392). In all 6,093 pairs of consecutive requests we could trace in its logs, the second request returned to the same P as the first. On each turn, vLLM-Router used worker progress reports to compare the sum of unfinished, queued, and uncached prefill tokens across replicas. The gap between the two P queue lengths was the smallest of the four systems (Figure 18, left).

Each D replica in our vLLM-Router configuration could run 32 sequences and have up to 48 requests in flight. This let later requests start prefill while others were still decoding. Across both D replicas, the mean number of running sequences rose from 37.91 with Dynamo to 43.80 with vLLM-Router, **an increase of 15.5%** (Figure 18, right).

**Compared with SMG, vLLM-Router carries admission across turns and uses estimated prefill work to order requests waiting for the same D.** SMG admits each request separately and [uses arrival order](https://github.com/smg-project/smg/blob/v1.15.0/model_gateway/src/routers/common/pd_admission.rs#L25-L34) when requests need the same number of slots on D. vLLM-Router binds a program to D on the first turn and releases the request's in-flight slot when decoding ends. A program can continue within its TTL. When that period expires, it frees admission capacity while keeping its D binding. As capacity becomes available, vLLM-Router favors requests with less estimated prefill work. Once the oldest request reaches the wait threshold, it goes first.

## Takeaways

Multi-turn inference combines long stretches of shared context with intermittent demand for compute. A tool call can take a session out of the request queue for seconds or minutes. When the next turn arrives, much of the previous turn's work may still be reusable.

**vLLM-Router schedules across the lifetime of a program.** Its two-level tokenizer cache reuses work before a request reaches the engine. Agent-Aware admission control tracks which programs can continue, KV-aware load balancing weighs reuse against outstanding work, and session affinity keeps later turns close to their cached KV. With disaggregated serving, the cluster can redistribute prefill work on every turn while preserving decode affinity.

Explore [vLLM-Router](https://github.com/vllm-project/router) and its [program scheduling documentation](https://github.com/vllm-project/router/blob/main/docs/program_scheduling/program-scheduling.md).
