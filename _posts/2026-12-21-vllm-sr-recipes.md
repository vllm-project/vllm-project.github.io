---
layout: post
title: "Introducing recipes.vllm-sr.ai: Ready-to-Run Routing for Your Agents, on Any Model and Any Hardware"
author: "Xunzhuo Liu and the vLLM Semantic Router Team"
summary: "Introducing recipes.vllm-sr.ai: ready-to-run routing recipes for AI agents. Pick a scenario, run one command, and every turn of Claude Code, Codex or five more harnesses reaches the right model, on any model and any hardware."
image: /assets/figures/2026-12-21-vllm-sr-recipes/hero.png
social_image: /assets/figures/2026-12-21-vllm-sr-recipes/card.png
read_time_minutes: 6
tags:
  - ecosystem
  - semantic-router
  - agentic-routing
---

Today we're launching **[recipes.vllm-sr.ai](https://recipes.vllm-sr.ai)**: ready-to-run routing for your agents, on any model and any hardware. Pick the scenario your agents work in, such as Software Engineering, Research or a Private Assistant, and one command starts [vLLM Semantic Router](https://github.com/vllm-project/semantic-router) with a routing recipe built for it. Bring models from any vendor, connect Claude Code, Codex or five other agent harnesses, and every turn your agent sends reaches the right model.

> **Every agent turn, on the right model.**

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel dev
vllm-sr serve --recipe software-engineering
```

[recipes.vllm.ai](https://recipes.vllm.ai) shows how to serve a model with vLLM on your hardware. recipes.vllm-sr.ai does the same for routing: which model each turn of an agent's session should reach, how hard it should think, and how your agent connects.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/hero.png" alt="The recipes.vllm-sr.ai home page: Every agent turn, on the right model. Router mode sends an agent's turns through the Router to a level of models; Engine mode serves a decision model to any app or gateway" width="100%">
</picture>
<br>
<em>Figure 1: Router mode routes an agent's turns. Engine mode serves a decision model on its own.</em>
</p>

## What's New

- **A recipe for every scenario.** Nine routing recipes, from Software Engineering to a Private Assistant, each route an agent's session across five levels of models, from Free to Max.
- **One command to a running Router.** `vllm-sr serve --recipe` starts the Router, its decision model and the Dashboard, with no credentials.
- **Any model, any hardware.** Start from Open Weights, Closed Models or Hybrid AI and swap in any model you like. Pick your hardware, from a CPU to AMD Instinct and NVIDIA GPUs, and the page lists every decision model that fits.
- **Seven agent harnesses, one contract.** Claude Code, Codex, OpenCode, OpenClaw, Antigravity, DeepSeek Harness and Pi are all Supported, and each connects with one command.
- **Engine mode.** Serve one of 18 open decision models on its own, for guardrails, moderation, intent or answer scoring in any app or gateway.

## A Recipe for Every Scenario

An agent's session isn't one prompt. It plans, works through tool loops, asks quick questions, hears "that's wrong" and tries again, while the harness adds calls of its own, such as session titles and compactions. A routing recipe routes all of it, for one scenario.

Take **Software Engineering**. Plans and reviews go to a strong model, implementation to a general one, and quick questions to the fast or free level. A failed answer moves one step up, effort first; an approval keeps the step; a tool loop keeps its instruction's model. Titles and compactions go to cheap models and never move the session's step.

A recipe's models are five levels: Free, Fast, General, Strong and Max. A recommendation style fills them, and you keep or replace any pick:

- **Open Weights**, the default: open models served by vLLM on your own GPUs, from a small Gemma to Kimi K3.
- **Closed Models**: Anthropic, OpenAI and Google models through their own APIs.
- **Hybrid AI**: local models for everyday work, Claude and GPT in the cloud for hard work.

For personal AI and on-prem teams, **Private Assistant** keeps everyday and private work on the local levels, and only hard or failed work climbs to the strong ones. A private instruction, or one that follows a private one, never leaves the lower levels.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/recipes.png" alt="Featured recipes, the nine routing recipes in five categories, and the seven agent harnesses they work with, on the recipes.vllm-sr.ai home page" width="100%">
</picture>
<br>
<em>Figure 2: Nine routing recipes in five categories, for the harnesses your team already uses.</em>
</p>

## Every Recipe Page Is Ready to Run

Each recipe has its own page, and the page shows the recipe at work. **How it routes** follows the recipe's example prompts from the agent's turns through its decisions to the levels and models they start on. Hover a decision to see its rule, its step and its models.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/routing-diagram.png" alt="The Software Engineering routing diagram with the plan-hard decision highlighted: its rule, its step (Strong, high effort) and its models" width="100%">
</picture>
<br>
<em>Figure 3: How Software Engineering routes. Hover a decision for its rule, its step and its models.</em>
</p>

**Choose your setup** takes your style, your hardware, a decision model and your harness. The decision model list holds every model that fits your hardware, with vela3.1-fast the default on a CPU and d3-flash on a GPU. **Run it** then writes the commands for your choices, for Docker or Kubernetes, and the recipe's `config.yaml` is one click away.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/setup.png" alt="A recipe page's Choose your setup: the Open Weights, Closed Models and Hybrid AI styles, hardware from a CPU to AMD Instinct and NVIDIA GPUs, and the decision models that fit it, with the CPU and GPU defaults marked" width="100%">
</picture>
<br>
<em>Figure 4: Pick a style and your hardware, then any decision model that fits.</em>
</p>

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/run-it.png" alt="A recipe page's Run it steps: install vllm-sr, then start the recipe with vllm-sr serve --recipe" width="100%">
</picture>
<br>
<em>Figure 5: The page writes the commands for your choices.</em>
</p>

## From One Command to a Routed Agent

Start a recipe by its id:

```bash
vllm-sr serve --recipe software-engineering
```

Or paste the link from a recipe page, and `--recipe` starts the recipe with every choice you made there. The Router comes up with the recipe and its decision model, and the Dashboard opens on the recipe's setup:

1. **Overview:** the recipe, its decision model, and its levels with the vendors the style recommends.
2. **Connections:** add each source of models once: a vendor's API, an OpenAI-compatible gateway, or vLLM and Ollama on your own machines. Keys stay in your instance.
3. **Models:** every level starts with the style's picks. Keep them or choose others, and each gets a real test call.
4. **Try routing:** see the decision and step a prompt gets, with no model calls.
5. **Activate** once every decision has a model that answers, then **connect your agent**.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/dashboard.png" alt="The Dashboard's recipe setup for Software Engineering: its decision model, the recommended vendors and the levels from the cheapest to the strongest, with the Open Weights, Closed Models and Hybrid AI styles" width="100%">
</picture>
<br>
<em>Figure 6: The Dashboard opens on the recipe's setup.</em>
</p>

Then point your agent at the Router:

```bash
vllm-sr connect claude-code --check
```

`--check` runs Claude Code itself through the Router, end to end. The same recipe deploys to Kubernetes, and `connect` can also start a one-off session or undo every change; [the docs](https://vllm-sr.ai/docs/installation/agent-harness#start-from-a-recipe) cover each option.

## Seven Harnesses, One Contract

One configuration of a recipe serves every harness. Supporting a harness is one contract of twelve checks: it connects in one command and checks itself, the Router knows its sessions, subagents and housekeeping calls, its API reaches any backend, and every recipe passes with it. Each check names its evidence: a test, a docs section and the versions tested.

All seven harnesses are **Supported**: Claude Code, Codex, OpenCode, OpenClaw, Antigravity, DeepSeek Harness and Pi. Every routing recipe, in every style, passes connect's configuration check with each of them: 189 of 189.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/harnesses.png" alt="The harness support page: Claude Code, Codex CLI, OpenCode, DeepSeek Harness, OpenClaw, Antigravity and Pi, each Supported, with every check that applies done" width="100%">
</picture>
<br>
<em>Figure 7: Seven harnesses, all Supported on one contract of twelve checks.</em>
</p>

## Engine Mode: A Decision Model for Any App

Not every app needs a router. Engine mode serves one decision model on its own, with open weights at a pinned revision and no credentials:

```bash
vllm-sr serve vllm-sr/vela3.1-fast -e --platform cpu
```

Any app or gateway can then ask it for labels, yes-or-no answers, scores and spans through the System One API. Five ready-made judgment sets give you the request in curl, Python and TypeScript:

- **Agent turn reading:** what an agent's instruction asks for, in one call.
- **Guardrails:** a jailbreak check, a safety check and personal-data spans.
- **Image and video moderation:** whether a picture or a clip is safe to show, and what it shows.
- **Request intent:** the kind of work a request asks for and how much reasoning it needs.
- **Answer scoring:** how well an answer serves its request, on a four-level scale.

The hub opens with vLLM Semantic Router's 18 open decision models, the Decision 3.x and Vela 3.x families, filed by provider and built for other providers' models to join. Filter by family, size, what a model reads and hardware, or search.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/engine-hub.png" alt="The Engine mode hub: browse decision models by provider, or start from one of five judgment sets" width="100%">
</picture>
<br>
<em>Figure 8: Browse decision models by provider, or start from a judgment set.</em>
</p>

Every model page shows where the model runs across CPU, AMD Instinct and NVIDIA: **Verified**, **Not yet verified**, or **Not supported** with the reason. Pick your hardware, and the page writes the command for it.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/hardware.png" alt="A decision model page's hardware picker: each CPU and GPU marked Verified, Not yet verified, or Not supported with the reason" width="100%">
</picture>
<br>
<em>Figure 9: Every decision model shows where it runs.</em>
</p>

## Open and Extensible

Everything on recipes.vllm-sr.ai is data in [`recipes/`](https://github.com/vllm-project/semantic-router/tree/main/recipes) in vllm-project/semantic-router: routing recipes, recommendation styles, decision models by provider, judgment sets and harnesses, each with a schema. The site, the CLI and the Dashboard read the same files, and CI checks every one of them. Adding yours is a pull request:

- **A routing recipe:** copy the closest one, write its decisions, bind each to a level, and add a probe for every decision, so CI checks that the recipe routes as designed.
- **A decision model:** file one the runtime serves under its provider, and it joins the hub.
- **A harness:** declare its twelve checks with their evidence, following the six steps in the docs.

## Get Started

```bash
# Install vllm-sr (either one)
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel dev
pip install --upgrade --pre vllm-sr

# Start a recipe, then connect your agent
vllm-sr serve --recipe software-engineering
vllm-sr connect claude-code --check
```

Then pick your scenario on [recipes.vllm-sr.ai](https://recipes.vllm-sr.ai), and read:

- [Connect an agent harness](https://vllm-sr.ai/docs/installation/agent-harness), for every harness and its settings.
- [Agent harness support](https://vllm-sr.ai/docs/installation/agent-harness-support), for the twelve checks and how to add a harness.
- [System One](https://vllm-sr.ai/docs/system-one/overview), for the decision models and their questions.

## Join Us

Recipes grow best in the open: a recipe for your field, a decision model from your lab, a harness your team uses every day. [Join a Workgroup](https://vllm-sr.ai/blog/join-vllm-sr-workgroups), or talk to us:

- GitHub: [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router)
- Documentation: [vllm-sr.ai/docs](https://vllm-sr.ai/docs/intro)
- Community: the **#semantic-router** channel on [vLLM Slack](https://vllm-dev.slack.com/archives/C09CTGF8KCN)

A deeper post on agent-native routing, the design behind these recipes, is coming soon.
