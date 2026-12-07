---
layout: post
title: "From EPLB to AFORE: How AFD Changes MoE Load Balancing and Wide-EP GPU utilization"
author: "Itai Guez, Ronen Kat, Itay Etelis, Shlomit Koyfman, Almog Tavor, Sharon Keidar-barner"
date: 2026-12-10 09:00:00 +0000
summary: "Why AFD changes MoE load balancing: how AFORE uses upcoming microbatch demand and overlapped expert migration, and where it fits alongside EPLB, LPLB, and Wide-EP."
image: /assets/figures/from-eplb-to-afore/afd-pipeline.png
social_image: /assets/figures/from-eplb-to-afore/afd-pipeline.png
tags:
  - moe
  - expert-parallelism
  - eplb
  - afd
  - wide-ep
---

*A draft vLLM-style technical blog*

## Introduction

As MoE models scale from a handful of GPUs to full-rack deployments, a new problem emerges: adding GPUs no longer automatically improves utilization.

<p align="center"><strong>GPU Utilization≈ Useful Compute Time / (Compute + Wait + Communication Time)</strong></p>

Traditional discussions around MoE load balancing often focus on **routing imbalance** which aims to reduce wait time. When experts are imbalanced - some experts become hot, others remain cold, and tokens are distributed unevenly. Systems such as Expert Parallelism Load Balancer (EPLB), LPLB, UltraEP, and others attempt to mitigate this issue.

Better load balancing usually reduces waiting and therefore **can increase utilization**, but it does not guarantee it.

However, recent Attention-FFN Disaggregation (AFD) systems fundamentally change the problem landscape. The recently proposed paper AFORE argues that AFD not only amplifies expert imbalance, but also creates entirely new opportunities for solving it.

Traditional EPLB optimizes GPU utilization. AFD changes the objective: the critical bottleneck becomes maintaining balanced FFN service rate inside a disaggregated pipeline.

If vLLM adopts AFD broadly, EPLB may no longer be sufficient, this blog post explains why.

## Why Wide EP Makes Placement Hard

Expert Parallelism originally assumed:

- Expert count grows roughly with model size
- GPU count grows roughly with model size

But in modern deployments the situation is different.

Consider:

| Configuration | Experts | GPUs |
|---|---:|---:|
| Small EP | 128 | 8 |
| Wide EP | 128 | 64 |

The number of experts remains fixed.

The number of GPUs increases dramatically.

As a result:

- Expert density per GPU falls.
- Many GPUs become underutilized.
- Replicas become necessary.

This is the scenario emphasized by NVIDIA's Wide EP work and increasingly adopted in vLLM deployments.

Now the problem is no longer:

"How do I fit experts?"

Instead:

"How do I keep all GPUs busy?"

Idle GPUs represent wasted compute capacity.

## EPLB: The Current vLLM Answer

The current vLLM EPLB implementation is fundamentally a **GPU utilization optimizer**.

The reasoning is simple:

- Measure expert popularity.
- Detect hot experts.
- Create additional replicas.
- Spread those replicas across GPUs.
- Reduce worker stragglers.

Conceptually:

```text
Before:
GPU0 -> Hot Expert E7
GPU1 -> Cold Expert E18
GPU2 -> Cold Expert E44
GPU3 -> Cold Expert E99

After EPLB:
GPU0 -> E7
GPU1 -> E7 replica
GPU2 -> E7 replica
GPU3 -> E99
```

The objective is:

<p align="center">Balance expert compute load<br>≈<br>Balance GPU utilization</p>

The original DeepSeek EPLB and the implementations that followed are mostly solving **placement imbalance**, not routing imbalance.

Token routing to replicas in vLLM EPLB default is done by deterministic routing rule (token id hashing), which is suboptimal as it does not take into account the workload token distribution which can still cause GPU workload imbalance.

## Current EPLB Implementation

vLLM currently implements **Expert Parallelism Load Balancing (EPLB)** as a **periodic expert-replica reassignment mechanism**. Rather than changing token routing decisions at runtime, EPLB periodically moves expert replicas across GPUs to better match the observed load distribution.

The workflow is:

1. **Collect expert statistics**
    - During serving, each expert tracks token counts and utilization.
    - Statistics are aggregated across the EP group.
2. **Build a placement plan**
    - EPLB estimates the long-term load of every expert.
    - Heavily used experts receive additional replicas.
    - Lightly used experts may lose replicas.
    - The optimizer attempts to spread popular experts across GPUs while respecting memory constraints.
3. **Periodic reconfiguration**
    - At a configurable interval, the system computes a new placement.
    - Expert weights are copied to the target GPUs.
    - Routing tables are updated so future requests use the new layout.
4. **Static routing between reconfigurations**
    - Once a placement is installed, token routing remains deterministic.
    - All requests use the same expert-to-GPU mapping until the next EPLB cycle.

**Simplified Configuration Example**

Python

```text
--enable-eplb

--eplb-config '{
"window_size": 1000,
"step_interval": 3000,
"num_redundant_experts": 32
}'
```

Typical parameters:

| Parameter | Purpose |
|---|---|
| window_size | Number of recent routing observations used to estimate expert popularity |
| step_interval | How often EPLB recomputes expert placement |
| num_redundant_experts | Number of additional expert replicas available for balancing |
| enable_eplb | Enables periodic expert-placement optimization |

Simplified and summarized from
[https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb)

## The Hidden Assumption Behind EPLB

EPLB assumes:

If expert load is balanced, overall MoE throughput improves.

This assumption is mostly true in traditional monolithic execution where:

<p align="center">Attention<br>+<br>FFN<br>+<br>Communication</p>

all execute within the same GPU pipeline.

But AFD changes this.

## MoE imbalance problem has multiple levels

One mistake in many discussions is mixing two separate challenges:

| Level | Question |
|---|---|
| Expert placement | Where should experts live? |
| Token routing | Which replica should execute each token? |

These are related but different.

### Placement front

Given a typical Wide-EP setup of 128 experts and 64 GPUs:

- Experts are unevenly used.
- Some experts are "hot".
- Some GPUs become overloaded.
- Some GPUs remain mostly idle.

The system must decide:

Which experts should be replicated and on which GPUs?

This is primarily what **EPLB** tries to solve.

### Routing front

After replicas already exist:

- Which replica receives which token?
- How should traffic be divided among replicas?

This is what systems like:

- LPLB
- METRO
- Waterfill
- UltraEP routing

focus on.

A useful mental model:

<p align="center">Placement = moving experts<br>Routing = moving tokens</p>

Current approach is to create a common framework-independent library for both expert placement and token routing in Mixture-of-Experts inference such as EvenMoe

<p align="center">
<img src="/assets/figures/from-eplb-to-afore/evenmoe-architecture.png" alt="EvenMoe architecture for expert placement and token routing" style="display: block; width: 100%; height: auto;">
</p>

[https://github.com/ai-dynamo/evenmoe#vllm](https://github.com/ai-dynamo/evenmoe#vllm)

## Enter AFD: Attention–FFN Disaggregation

AFD separates:

| Component | Resource Pool |
|---|---|
| Attention | Attention workers |
| FFN / Experts | Expert workers |

Instead of one pipeline:

<p align="center">Attention -&gt; FFN</p>

you get:

<p align="center">
<img src="/assets/figures/from-eplb-to-afore/afd-pipeline.png" alt="Attention-FFN disaggregation pipeline" style="display: block; width: 100%; height: auto;">
</p>

**\*taken from fastAFD**

This separation improves utilization but introduces an important consequence:

FFN load imbalance becomes a standalone bottleneck.

## Why AFD Makes Expert Imbalance Worse

The AFORE paper demonstrates that routing skew hurts more under AFD than under monolithic

The paper reports:

- Skewed routing reduces throughput by ~11.9% in monolithic execution.
- The same routing skew reduces throughput by ~20.1% under AFD.

Why?

Because overloaded FFN workers now directly throttle a separate pipeline stage.

Instead of:

```text
Slow expert
    ↓
Local slowdown
```

you get:

```text
Slow FFN worker
      ↓
FFN bottleneck
      ↓
Pipeline backpressure
      ↓
Attention stalls
      ↓
Higher ITL
```

This is a fundamentally different system dynamic.

## AFD Changes the Goal

Before AFD:

<p align="center">Goal:<br>Keep GPUs utilized</p>

After AFD:

<p align="center">Goal:<br>Keep FFN service rate balanced</p>

This sounds similar but isn't.

A GPU being busy is no longer enough.

The FFN stage must sustain the throughput required by the attention stage.

The bottleneck shifts from:

<p align="center">Expert utilization</p>

to:

<p align="center">Pipeline throughput</p>

If vLLM adopts AFD broadly, EPLB may no longer be sufficient because history-based placement cannot react to microbatch-level expert demand.

## The New Opportunity Created by AFD

The surprising observation in AFORE is that AFD not only creates a problem.

It also creates a solution.

The paper identifies two unique properties.

### 1. Future demand becomes visible

Attention executes before FFN.

Therefore when a microbatch leaves attention:

- top-k selections already exist
- expert IDs already exist
- future expert demand is known

The system can see:

Exactly which experts will be hot before FFN execution starts.

This is very different from EPLB.

Most EPLB implementations rely on Past demand, while AFORE can use Near-future demand.

### 2. Expert migration can be hidden

AFD creates a scheduling window between:

<p align="center">Demand observed and Demand executed</p>

Expert replicas can be moved during this window.

The migration latency can overlap with ongoing FFN computation.

<p align="center">
<img src="/assets/figures/from-eplb-to-afore/afore-overlap.jpg" alt="Overlapped expert migration in the AFD pipeline" style="display: block; width: 80%; height: auto;">
</p>

This means:

<p align="center">Replication cost ≈ hidden</p>

instead of:

<p align="center">Replication cost ≈ exposed latency</p>

which is what traditional EPLB-style systems typically experience.

## How AFORE Differs from EPLB

The easiest way to understand AFORE is:

EPLB decides expert placement from history.

AFORE decides expert placement from the future.

| Aspect | EPLB | AFORE |
|---|---|---|
| Signal | Historical statistics | Upcoming microbatch |
| View | Reactive | Near-future |
| Goal | Utilization balancing | FFN-stage balancing |
| Replica movement | Periodic | Per microbatch |
| Migration cost | Visible | Overlapped |
| Designed for AFD | No | Yes |

Based on the reported evaluation, AFORE outperforms EPLB and other placement baselines across throughput and P95 ITL under AFD deployments.

## Where Does LPLB Fit?

LPLB solves a different level of the stack.

EPLB/AFORE answer:

Where should replicas exist?

LPLB answers:

Given replicas already exist, how should traffic be split?

Therefore they are complementary.

A simplified hierarchy:

```text
Level 1
Placement
-----------
EPLB
AFORE
UltraEP

Level 2
Routing
-----------
LPLB
METRO
Waterfill
UltraEP
```

This is why LPLB can still be useful with AFORE.

AFORE improves placement.

LPLB improves token distribution over that placement.

## The Bigger Takeaway for vLLM

The vLLM ecosystem originally adopted EPLB because MoE inference was primarily viewed as a utilization problem.

Wide-EP deployments strengthened that need:

- more GPUs
- same experts
- more replication
- more chances for idle devices

But AFD shifts the optimization target.

The critical bottleneck becomes:

Maintaining FFN throughput inside a disaggregated pipeline.

When demand is visible before execution and migration can be hidden behind pipeline overlap, a static or history-based placement strategy becomes less attractive.

AFD effectively promotes expert balancing from:

<p align="center">Periodic cluster optimization</p>

to

<p align="center">Real-time microbatch scheduling</p>

## Conclusion

The traditional MoE balancing landscape separates naturally into two layers:

- **Placement balancing** (EPLB, AFORE, UltraEP)
- **Routing balancing** (LPLB, METRO, Waterfill, UltraEP)

Current vLLM EPLB primarily addresses the placement problem by improving GPU utilization through expert replication.

AFD fundamentally changes the environment because:

- expert imbalance becomes more harmful,
- future expert demand becomes observable,
- expert migration can be hidden behind pipeline overlap.

This is the central insight of AFORE: once attention and FFN are disaggregated, the best placement decision is no longer based on historical expert popularity, but on the actual expert demand of the microbatch that is about to execute.

As MoE serving moves toward rack-scale Wide-EP deployments and AFD architectures, AFORE suggests one possible direction for future MoE serving systems: shifting from periodic placement toward microbatch-level expert scheduling
