---
layout: post
title: "Introducing Agent-Native Routing: vLLM Semantic Router Now Remembers Your Agent's Session"
author: "Xunzhuo Liu and the vLLM Semantic Router Team"
summary: "Today we're introducing agent-native routing in vLLM Semantic Router: it reads the agent harness, asks one decision model what each instruction needs, and remembers the session, so every instruction gets the right model and effort."
image: /assets/figures/2026-12-20-agent-native-routing/hero.png
social_image: /assets/figures/2026-12-20-agent-native-routing/hero.png
read_time_minutes: 15
tags:
  - ecosystem
  - semantic-router
  - agentic-routing
---

Today we're introducing **agent-native routing** in [vLLM Semantic Router](https://github.com/vllm-project/semantic-router): routing built for the agent's session, not the single prompt. The Router reads the agent harness to tell your instructions from tool results and subagent reports, asks one decision model what each instruction needs, and remembers the session's tasks and evidence. So it chooses the right model and reasoning effort for every instruction, per task, without breaking the agent's loop.

> **Agents are stateful. Your router should be too.**

A coding agent doesn't send prompts. It runs a session: it plans, calls tools in loops, sends subagents off to search, hears "that's wrong" and tries again, answers a quick side question, and comes back to the task. Every step is a model call, and a router that looks at one call at a time can't see the program the call belongs to.

> **50%+ lower cost than sending every turn to the top model** · in production use · varies by task

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/hero.png" alt="Introducing Agent-Native Routing: vLLM Semantic Router Now Remembers Your Agent's Session" width="100%">
</picture>
<br>
<em>Figure 1: Agent-native routing reads the agent, reads the task, and remembers the session.</em>
</p>

It stands on three pillars:

- **It reads the agent.** Only your instructions get a decision. Tool results, a subagent's report and the harness's reminders keep their instruction's step, so a tool loop is never broken, and each subagent routes in a session of its own.
- **It reads the task.** One decision model, System One, reads each instruction once and returns six readings: role, complexity, relation to the session, feedback, pace and task type.
- **It remembers and decides.** A small memory per session keeps its tasks, the step it holds, its warm caches and the evidence against the current step. The Router keeps the step by default, climbs only on evidence, steps down for a side question, and goes back when the user does.

<!-- VIDEO: replace with the published URL -->
<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/video-poster.png" alt="Watch the launch video: Introducing Agent-Native Routing" width="100%">
</picture>
<br>
<em>The launch video: agent-native routing in about four minutes.</em>
</p>

## Why Per-Request Routing Breaks Agents

Pinning an agent to the most capable model works, and it pays frontier prices for every `grep`: most calls in a long session are tool turns, reads and searches, not hard thinking. Routing each request on its own breaks in ways that are specific to agents:

| What the agent sends | What a per-request router does | What goes wrong |
|---|---|---|
| A tool result, such as forty lines of `grep` output | Routes it like a new short prompt, often to a small model | The model that asked for the tool doesn't read its result; a weaker model fumbles the next tool call and the loop falls apart |
| Its own text: a `<system-reminder>`, a hook's output, a background task's notification, a subagent's report | Reads it as the user's words | A decision call, and sometimes a model switch, on text nobody typed |
| A subagent's task: "find every place that shares the backoff timer" | Routes it inside the parent's session | The search runs on the parent's top model at high effort, or the subagent's model becomes the parent's last model |
| "That's wrong." or "Back to the upload retry." | Sees a few words and no history | It can't tell a second failure from a first, or a return from a new task |
| The next instruction after a switch | Prices the request on its own | The new model writes the whole prompt into its cache again; a needless switch throws a warm cache away |

No single-request signal fixes these. Routing an agent well takes fluency in two things at once: the **harness** (which turns are the user's, which are tool results, subagents or reminders) and the **models** (what each is good at, what it costs, what is warm in its cache, how hard it should think, and when it may refuse). Agent-native routing is built on both.

## From Prompt Routing to Agent-Native Routing

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/lineage.png" alt="Prompt routing, then session routing, then one decision model for every judgment, then agent-native routing" width="100%">
</picture>
<br>
<em>Figure 2: Four steps from routing a prompt to routing an agent.</em>
</p>

1. **Prompt routing.** [Iris](https://blog.vllm.ai/2026/01/05/vllm-sr-iris.html) (v0.1) and [Athena](https://blog.vllm.ai/2026/03/10/v0.2-vllm-sr-athena-release.html) (v0.2) routed each request on composable signals read from that request.
2. **Session routing.** [Session-Aware Agentic Routing](https://blog.vllm.ai/2026/06/02/session-aware-agentic-routing.html) (SAAR, June 2026) made the session the unit of control, with a router memory of the last model, hard locks around tool loops and provider state, and cache-aware switch pricing. It answered *is it safe to switch now?*
3. **One decision model.** [v0.5 Ariadne](https://blog.vllm.ai/2026/12/02/v0.5-vllm-sr-ariadne-release.html) (December 2026) put every routing judgment into one decision model, System One, and connected coding agents in one command.
4. **Agent-native routing.** The Router reads the harness's own turns, asks System One about each instruction once, and remembers the session's tasks and evidence. It answers the next question: *which step does this task need now?*

## The Three Pillars

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/pillars.png" alt="Three pillars: it reads the agent, it reads the task with System One, it remembers and decides with router memory" width="100%">
</picture>
<br>
<em>Figure 3: Read the agent, read the task, remember and decide.</em>
</p>

### 1. It Reads the Agent

A harness speaks to the model through user turns, and most of them aren't the user's. The Router knows the harness behind each call (Claude Code, Codex, OpenCode, OpenClaw, Antigravity, Cursor and DeepSeek Harness) and reads the newest user turn the way Claude Code, Codex, OpenCode and OpenClaw write it in their own code. Every response names the kind of turn in `x-vsr-turn-kind`, and Router Replay records it:

| Turn kind | What it is | For example |
|---|---|---|
| `instruction` | The user's own words or a picture | "Add a retry with exponential backoff to UploadFile" |
| `tool` | A tool result, which continues a tool loop | a `tool_result` block, a Responses `function_call_output` |
| `agent_message` | Another agent's message, such as a subagent's report | Claude Code's `<agent-message>`, Codex's `<subagent_notification>` |
| `command` | The echo of a command the user ran locally | `<command-name>`, `<bash-input>`, Codex's `<user_shell_command>` |
| `context` | Text the harness injects | `<system-reminder>`, a hook's output, a task notification, Codex's `<environment_context>` |
| `interrupt` | An interrupt marker on its own | `[Request interrupted by user]`, Codex's `<turn_aborted>` |

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/turn-kinds.png" alt="The user turns of one Claude Code session sorted into six kinds: only instructions get a decision; a subagent routes in a session of its own" width="100%">
</picture>
<br>
<em>Figure 4: Only an instruction gets a decision. Every other turn keeps its instruction's step.</em>
</p>

**Only an instruction gets a decision.** Every other turn keeps the decision, model and reasoning effort of its instruction, with no decision call; the user's words anywhere in a turn, such as after an interrupt marker, make it an instruction again. A tool loop is never broken: its turns hold their step, and no move up or down the ladder applies inside an active loop.

**A subagent is routed by its own task.** In a subagent's conversation the main agent plays the user's part, so the task prompt that opens it, and every later message the main agent sends into it, are the subagent's instructions. Each subagent routes in a session of its own, keyed by the session and the agent: it starts from none of its parent's models, its answers never become its parent's last model, and it keeps its own memory. Claude Code, Codex and OpenCode need no identity headers configured for this. Side calls such as a session title or a compaction are held apart, so they never move the agent's model.

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        scope: session
        hold_decision_on_tool_turns: true
```

### 2. It Reads the Task: System One

[System One](https://vllm-sr.ai/docs/system-one/overview) is how the Router judges a request: a decision model answers typed questions about it with probabilities. A recipe for coding agents asks it for six readings of every instruction. Questions that read the same input share one call, so the decision model reads each instruction once and answers them all together; tool turns and harness turns ask nothing.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/system-one-signals.png" alt="System One reads one instruction once and returns six readings: role, complexity, relation, feedback, pace and task type" width="100%">
</picture>
<br>
<em>Figure 5: One call, six readings of the instruction.</em>
</p>

| Signal | For example, in order | What the Router does with it |
|---|---|---|
| **Role**: plan · work · judge · ask | "Plan the retry" · "Implement it" · "Review the diff" · "What does HTTP 425 mean?" | Picks a new task's first step: planning and review on a strong model, implementation on the code model, a question on a fast one |
| **Complexity**: easy · medium · hard | "Commit it" · "Add a retry, with a test" · "Two retries race on a shared timer" | Sets the starting step with the role, and the base success rate each step is scored with |
| **Relation to the session**: continues · side question · returns to an earlier task · re-ask · new task | "Good. Also retry on 429" · "Unrelated quick question: …" · "Back to the upload retry" · "Go through that once more" | Keeps the step for a continuation, chooses afresh for a new task, reopens the earlier task for a return. It reads the task list in router memory, so a return names its task |
| **Feedback**: wrong answer · want something different · need clarification · satisfied | "That's wrong" · "Try another approach" · "What did you mean?" · "Looks good" | A wrong answer moves up the ladder, something different moves to the next model, a clarification or satisfaction keeps the step; the memory counts it for or against the step that answered |
| **Pace**: faster · deeper | "Just the answer" · "Think harder" (a format limit such as "at most 120 words" is neither) | An explicit ask wins: faster moves down, deeper moves up |
| **Task type**: code · knowledge · writing | "Fix this failing test" · "What is a mutex?" · "Write the README" | Tells coding work from the rest when a new task starts |

The Router also reads the agent's own signals straight from its traffic: failed tool results and test runs in the last loop, an interrupt, a repeated instruction, a subagent, and side calls such as a compaction or a session title. When the decision call fails or leaves a question unanswered, keyword cues stand in for the relation, feedback and pace answers ("OK, back to the cache module" still reads as a return), and the memory marks the record as a fallback.

Each question is plain language in the recipe. The relation question reads the task list from router memory:

```yaml
recipes:
  - name: coding-agent
    signals:
      systemone:
        - name: continuity
          question:
            type: choice
            instructions: How does the current instruction relate to the task the previous instruction asked for?
            choices: [{key: continues}, {key: related}, {key: "returns:1"}, {key: "returns:2"}, {key: "returns:3"}, {key: new}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}
```

### 3. It Remembers and Decides

#### Router Memory

Each agent session gets a routing memory under its protection key, so every subagent has one of its own. It holds:

- **The session's tasks:** the open task and the earlier ones, each with the decision and role it opened with, the models that served it, and its counts of positive outcomes, negative outcomes and returns.
- **A record of each instruction:** System One's labels, the model and effort that answered, the tokens and cost of its loop, and how it went: tool results and failures, the last test run, and what the next instruction said about it.
- **The step it holds,** the model and effort of the last answer, and **warm caches:** the models whose prompt cache it last wrote or read, when, and how long the cached prefix is.
- **Vendors to avoid** after a server error, until their cool-down ends.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/memory-decision.png" alt="A session's router memory holds tasks, the held step, warm caches and evidence; each candidate step is scored by value against cost, and keep is the default" width="100%">
</picture>
<br>
<em>Figure 6: What a session's memory holds, and how a step is chosen from it.</em>
</p>

The memory keeps labels, counts and hashes, never what anyone wrote. A task points at its opening instruction by position and a 64-bit HMAC hash; the Router finds that instruction in the conversation the client resends and quotes its first sentence, at most 120 bytes, into one call's summary, which is how System One tells "Back to the upload retry" from a new task. The memory is bounded (16 instruction records, 8 tasks and 8 warm models in 4 KB by default, oldest out first) and expires after two hours idle.

#### Levels, Steps and Moves

A recipe puts its models on a ladder: **levels** of models, cheapest first, and within a level, **steps** by reasoning effort. Several models can share a rung, the first leading and the others standing by as its failover. These are the Claude steps of the ladder the session below climbs:

```yaml
decisions:
  - name: escalate
    rules: {type: user_feedback, name: wrong}
    modelRefs: &ladder
      - {model: claude-haiku-5-5, rung: 1}
      - {model: claude-sonnet-5-5, use_reasoning: true, reasoning_effort: high, rung: 2}
      - {model: claude-opus-5-5, use_reasoning: true, reasoning_effort: low, rung: 3}
      - {model: claude-opus-5-5, use_reasoning: true, reasoning_effort: high, rung: 4}
      - {model: claude-fable-5-2, use_reasoning: true, reasoning_effort: high, rung: 5}
    retention: {move: up}
  - name: keep
    rules: {type: turn_relation, name: continues}
    modelRefs: *ladder
    retention: {move: keep}
```

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/levels-cascade.png" alt="Models grouped into levels with effort steps inside a level; the cascade climbs effort first, then the next level; a side question steps down; a return goes back" width="100%">
</picture>
<br>
<em>Figure 7: Levels, effort steps, and the moves between them.</em>
</p>

- **Keep is the default.** A continuation, an approval or a clarification keeps the session's step, and with it a warm prompt cache.
- **Cascade up as evidence builds.** A wrong answer, "still failing" or "think harder" moves one step up: more effort on the same model where the ladder lists it, then the next level. Each round of failure is one step, never a jump to the top.
- **Step down for side questions and easy new tasks.** A new task gets a fresh choice by role and complexity, so a one-line question goes to the fast model; an explicit ask for speed moves one step down.
- **Return to an earlier task.** System One names the task and the memory reopens it; the recipe picks its step afresh by role and complexity.
- **Hold when System One gives no reading.** If the decision call times out or reads nothing above its threshold, `no_reading: {action: hold}` keeps the session's step instead of falling through to the recipe's catch-all route.

#### The Decision: Value Against Cost

Beside the recipe's ladder runs the session policy, which decides by value against cost. On every instruction it scores each step it could take from the one the session holds: `keep`, `effort_up` (more effort within the level), `model_up` (the next level), `next_model`, `down`, `fresh` (the decision's own choice), and `return` (the step that last served an earlier task). Each step's utility, in dollars, is

```text
U = value_usd · P − tokens − cache − latency − friction − hysteresis
```

- **P** is the chance of solving the instruction first time at that step: a calibrated base rate by the step's place on the ladder and the instruction's complexity. For `keep` it falls as evidence of a capability gap builds. A confident negative answer weighs heavily against the held step, and each earlier negative in the same task weighs as much again; a failed tool result in the last loop counts against it, two or more count more, and so does a failed test run; an interrupt or a repeated instruction counts as a full negative answer.
- **tokens** prices the instruction's expected requests at the step's prices, its prefix read from cache, and **cache** is the one-time cost of writing the prompt again on a step whose cache is cold: another model or, over Anthropic Messages, the same model at another effort the Router sets, since the effort is rendered into the prompt. The harness's static prefix (about 21,800 tokens of system prompt and tools for Claude Code) counts as warm on every step.
- **latency** prices the cold part's time to first byte, **friction** is $0.02 for another model of the same API format and $0.05 across formats, and **hysteresis** is a $0.02 flap penalty for going back to a model the session left within its last four instructions.

Guardrails decide what may win. An explicit ask comes first: "deeper" chooses only between `effort_up` and `model_up`, "faster" between `down` and `fresh`. A step down needs a new task or an ask for speed, and a fresh choice a new task. After a switch the step holds for one instruction unless new negative evidence arrives, and at most two switches fit in four instructions. Another step must beat `keep` by a margin, $0.02 by default.

Take instruction 10 of the session below, "That's wrong: Retry-After is ignored, so the test still fails." The explicit wrong answer, on top of the failed test in the last loop, sharply raises the odds that the held step, Sonnet 5.5 at high effort, lacks what this task needs, so keeping it loses most of its value. A step down would cost less, but the instruction continues its task and asks for no speed, so the guardrail rules it out. Moving up a level, to Opus 5.5, buys back far more chance of success than it costs in tokens and friction, and beats `keep` by much more than the margin. The policy, in observe mode, recorded `model_up`; the recipe's ladder made the same move.

The session policy is opt-in. In `observe` mode, the default and the mode of the session below, it scores every instruction and records its choice in Router Replay while the recipe's ladder routes, so you can compare the two on your own sessions. In `apply` mode its choice routes.

```yaml
global:
  router:
    learning:
      protection:
        session_policy:
          enabled: true
          mode: observe            # apply routes by the policy's choice
          value_usd: 1             # what an instruction solved first time is worth
          margin_usd: 0.02         # how much another step must beat keep by
          failover: {enabled: true, cooldown_seconds: 600}
```

#### When a Model Refuses or Fails

- **Refusals retry on another vendor.** A refusal is a successful reply (Anthropic's `stop_reason: refusal`, OpenAI's `content_filter`), so fallback never sees it. With `on_refusal: switch_vendor` the Router asks the nearest-rung model from another vendor once, before the client receives anything; if a streamed answer had already started, the next turn goes to that vendor.
- **Errors fail over, with a vendor cool-down.** An empty server error before the first byte is retried once, then the fallback tries other vendors first, and the session keeps off the failing vendor for a minute, or for `cooldown_seconds` after a second error within ten minutes.
- **Cache breakpoints for clients that send none.** Chat Completions and Responses clients never mark Anthropic's prompt cache, so their conversation is billed as new input on every turn. With `prompt_cache.automatic` the Router places up to three breakpoints where Claude Code puts its own.

```yaml
recipes:
  - name: coding-agent
    on_refusal: switch_vendor
    no_reading: {action: hold, rules: [role]}
providers:
  models:
    - name: claude-sonnet-5-5
      api_format: messages
      prompt_cache: {automatic: true, ttl: 5m}
```

## A Real Session, Step by Step

To see it all at once, we ran one synthetic Claude Code session through a real vLLM-SR deployment, on a vLLM-SR routing recipe for coding agents: 30 requests with nine instructions, tool loops, a background notification, a subagent, a side question and a return. Every word in it is ours, and we read back routing metadata only. The task: add a retry with exponential backoff to a Go upload client, then honour HTTP 429's `Retry-After`.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/session-timeline.png" alt="One Claude Code session's 30 requests on a timeline: the model and effort of each step, System One's readings at each instruction, and the memory's tasks" width="100%">
</picture>
<br>
<em>Figure 8: One real session. Instructions get a decision; everything else holds.</em>
</p>

| # | The turn | System One reads | The move | The memory |
|---|---|---|---|---|
| 1 | "Add a retry with exponential backoff to UploadFile in pkg/upload, and a test for it." | work · medium · new task · code | **Claude Sonnet 5.5, high** | Opens task 1 |
| 2–5 | Read, Grep, Edit, Bash: tests pass | (tool turns ask nothing) | hold | The loop's results |
| 6 | "Good. Also retry on HTTP 429 and honour the Retry-After header." | continues · satisfied | **keep** | A positive outcome |
| 7–8 | Edit, Bash: `TestRetryAfter` fails | | hold | A failed test |
| 9 | `[SYSTEM NOTIFICATION - NOT USER INPUT] Background task finished: lint passed` | a `context` turn | hold, no decision call | Joins instruction 6's loop |
| 10 | "That's wrong: Retry-After is ignored, so the test still fails. Fix it." | wrong answer · continues | **up a level: Claude Opus 5.5, low** | A negative outcome |
| 11–13 | Read, Edit, Bash: still failing | | hold | Another failed test |
| 14 | "Still failing. Think harder: the backoff timer starts before the response is read." | wrong answer · deeper · hard | **more effort: Opus 5.5, high** | Another negative |
| 15–17 | The subagent: "Find every place in pkg/upload that shares the backoff timer…", then Grep and Read | ask · medium · new task, in its own session | **Claude Sonnet 5.5, high** | The subagent's own memory |
| 18–20 | The subagent's report comes back as the Task tool's result; Edit, Bash: a data race | | hold on Opus 5.5, high | |
| 21 | "No, still wrong: two retries race on the shared timer. Fix it properly." | wrong answer · hard | **the top level: Claude Fable 5.2, high** | A third negative |
| 22–24 | Read, Edit, Bash: all tests pass with `-race` | | hold | Tests pass |
| 25 | "Unrelated quick question: what does HTTP status 425 mean? One line." | ask · easy · side question · knowledge | **down: Claude Haiku 5.5** | Opens task 2 |
| 26 | "Back to the upload retry: also export a metric that counts the retries." | work · medium · returns to task 1 | **Claude Sonnet 5.5, high** | Reopens task 1 |
| 27–28 | Edit, Bash: tests pass | | hold | |
| 29 | "Looks good. Commit it with a short message." | continues · satisfied · easy | **keep** | A positive outcome |
| 30 | Bash: `git commit` | | hold | |

What the session shows:

- **30 requests, 9 decision calls.** System One read each instruction once, the subagent's task included; the 20 tool turns and the notification held their step without asking.
- **The task climbed only on evidence.** Three rounds of negative feedback moved it three steps, up a level, more effort, then the top level, while "Good" and "Looks good" kept the step.
- **The subagent didn't inherit the top model.** While the main agent held Opus 5.5 at high effort, the subagent's search ran on Sonnet 5.5, decided from its own task.
- **No frontier prices for a side question.** The one-line question went from the top level to Haiku 5.5, and the return went back to an implementation step instead of staying on Haiku.
- **The cache stayed warm wherever the session held.** Every held request read the previous request's entire prompt from cache. Each move to another step wrote most of the prompt into the cache again, and the next request read it back; that write is the cost the cache term prices.

## The Architecture

<p align="center">
<picture>
<img src="/assets/figures/2026-12-20-agent-native-routing/architecture.png" alt="System One, the decision model; the vLLM Semantic Router with its router memory; System Two, any model behind an API or open models served by vLLM; on AMD, NVIDIA, Intel, Google TPU, AWS, Arm and other hardware" width="100%">
</picture>
<br>
<em>Figure 9: System One decides, the Router remembers and routes, System Two answers, on any hardware.</em>
</p>

- **System One, the decision model,** reads each instruction and answers the recipe's questions. It runs on a CPU (the default, vela3-fast) or on a GPU (the Decision 3.0 family, up to d3-ultra).
- **The vLLM Semantic Router** speaks the APIs the harness already uses (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages), reads the harness's turns, keeps each session's memory, and routes. It runs on CPUs, and its built-in runtime serves its own models on CPUs, AMD Instinct and NVIDIA GPUs.
- **System Two, the models that answer,** is any model behind an API, from any vendor, or open models served by [vLLM](https://github.com/vllm-project/vllm) on AMD, NVIDIA, Intel, Google TPU, AWS and Arm hardware, among others.

The harness calls one model, such as `vllm-sr/auto`, and the Router picks the model behind each call.

## Results

One production number, and one observation from our own test; benchmarks come in a later post.

**Cost, in production use.**

> **50%+ lower cost than sending every turn to the top model** · in production use · varies by task

It comes from 14 days of aggregated routing metadata in production use: each request's tokens (input, output, cache reads and writes) priced at list prices on the model that served it, against the same tokens on the top model. How much depends on the work: the more of it that needs the top level, the less there is to save.

**Cache, in our synthetic session above.** Every held request read the previous request's entire prompt from cache; only a move to another step wrote most of it again.

## Get Started

Install vLLM Semantic Router, finish setup in the Dashboard, then connect your harness:

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash
vllm-sr connect claude-code
```

`vllm-sr connect codex` does the same for Codex; `--dry-run` previews every change and `--undo` takes it back. Then read:

- [Connect an agent harness](https://vllm-sr.ai/docs/installation/agent-harness), for every harness and its settings.
- [Protection](https://vllm-sr.ai/docs/tutorials/learning/protection), for held tool and harness turns and for subagents.
- [Session routing memory](https://vllm-sr.ai/docs/tutorials/learning/session-memory), for the memory, the session policy and failover.
- [Retention](https://vllm-sr.ai/docs/tutorials/decision/retention), for ladders and their moves, and [decisions](https://vllm-sr.ai/docs/tutorials/decision/overview), for an instruction with no reading.
- [Model configuration](https://vllm-sr.ai/docs/installation/model-configuration), for refusals and automatic prompt-cache breakpoints.
- [System One](https://vllm-sr.ai/docs/system-one/overview), for the decision models and writing your own questions.

## What's Next

- **Terminal-Bench 2.1.** Results for agent-native routing on Terminal-Bench 2.1 are coming, in a post of their own.
- **The roadmap.** The project's [public roadmap](https://github.com/vllm-project/semantic-router/issues/2287) has an [Agentic & Context direction](https://github.com/vllm-project/semantic-router/issues/2987): bounded context, memory, session state, continuity, and safe model and workflow switching for long-running workloads. As [Ariadne](https://blog.vllm.ai/2026/12/02/v0.5-vllm-sr-ariadne-release.html) set out, routing also gets cheaper, with proof: KV-cache reuse measured in real agent sessions, per-replica cache state for load balancing and model selection, faster decisions on more hardware, the next Vela, and offline replay of recipe changes.

## Join Us

Agent-native routing is open source, with plenty left to build: more harness formats, calibrations, and evaluations of long-running agents. [Join a Workgroup](https://vllm-sr.ai/blog/join-vllm-sr-workgroups), or talk to us:

- GitHub: [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router)
- Documentation: [vllm-sr.ai/docs](https://vllm-sr.ai/docs/intro)
- Community: the **#semantic-router** channel on [vLLM Slack](https://vllm-dev.slack.com/archives/C09CTGF8KCN)
