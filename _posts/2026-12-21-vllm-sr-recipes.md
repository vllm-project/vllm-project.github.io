---
layout: post
title: "Introducing vLLM Semantic Router Recipes: Every Agent Turn on the Right Model, in One Command"
author: "Xunzhuo Liu and the vLLM Semantic Router Team"
summary: "Introducing vLLM Semantic Router Recipes at recipes.vllm-sr.ai: open routing recipes for agents in nine scenarios, models from any vendor, seven agent harnesses and 18 open decision models, each started with one command."
image: /assets/figures/2026-12-21-vllm-sr-recipes/hero.png
social_image: /assets/figures/2026-12-21-vllm-sr-recipes/hero.png
read_time_minutes: 6
tags:
  - ecosystem
  - semantic-router
  - agentic-routing
---

Today we're launching **[vLLM Semantic Router Recipes](https://recipes.vllm-sr.ai)**, ready-to-run routing for AI agents. Pick the scenario your agents work in, such as Software Engineering, Research or a Private Assistant, and one command starts [vLLM Semantic Router](https://github.com/vllm-project/semantic-router) with a routing recipe built for it, the decision model that reads your agent's instructions, and the Dashboard. You bind models from any vendor, connect Claude Code, Codex or one of five other agent harnesses, and every turn your agent sends reaches the right model.

> **Every agent turn, on the right model.**

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel dev
vllm-sr serve --recipe software-engineering
```

[recipes.vllm.ai](https://recipes.vllm.ai) shows how to serve a model with vLLM on your hardware. [recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) does the same for routing: which model each turn of an agent's session should reach, how hard it should think, and how the agent connects. Everything on it is open data in the vLLM Semantic Router repository, and CI checks all of it.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/hero.png" alt="The Software Engineering recipe page on recipes.vllm-sr.ai, with a diagram of how the recipe routes an agent's turns through its decisions to five levels of models" width="100%">
</picture>
<br>
<em>Figure 1: Every recipe page opens on how it routes an agent's turns.</em>
</p>

## What's New

- **Routing recipes for nine scenarios.** Each one routes an agent's turns across five levels of models, from Free to Max, with 21 to 23 decisions that tell a plan from a quick question and a failed answer from an approval.
- **One command to a running Router.** `vllm-sr serve --recipe` starts the Router, the decision model and the Dashboard with no credentials, and the Dashboard walks you through binding models from any vendor.
- **Seven agent harnesses, one contract.** Claude Code, Codex, OpenCode, OpenClaw, Antigravity, DeepSeek Harness and Pi pass every support check that applies to them, and `vllm-sr connect` points each one at the Router.
- **Engine mode.** Serve one of 18 open decision models on its own, for guardrails, moderation, intent or answer scoring in any app or gateway.
- **Open and extensible.** Recipes, decision models and harnesses are YAML files with a schema, so adding one is a pull request.

## Router Mode: A Recipe for Every Scenario

The nine routing recipes, by category:

| Category | Routing recipes |
|---|---|
| Engineering | Software Engineering, Hardware Engineering, IT |
| Knowledge work | Research |
| Business | Business, Sales & Marketing, Solutions & Field |
| Operations | Operations |
| Personal and on-prem | Private Assistant |

Each recipe is written for an agent's session, not for a single prompt. In Software Engineering, plans and reviews go to a strong model, implementation to a general one, and quick questions to the fast or free level. A failed answer moves one step up the recipe's ladder, effort first, an approval keeps the step, and a tool loop keeps its instruction's model. The harness's own calls, such as session titles and compactions, go to cheap models and never move the session's step.

A recipe's models are levels: Free, Fast, General, Strong and Max. A recommendation style fills them, and you keep or replace any of its picks:

- **Open Weights**, the default: open models served by vLLM on your own GPUs, from a small Gemma to Kimi K3.
- **Closed Models**: Anthropic, OpenAI and Google models through their own APIs.
- **Hybrid AI**: local models for everyday work, Claude and GPT in the cloud for hard work.

**Private Assistant** is built for personal AI and on-prem teams. Everyday and private work stays on the local levels, and only hard or failed work climbs to the strong ones. A private instruction, or one that follows a private one, never leaves the lower levels.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/recipes.png" alt="Featured recipes, the nine routing recipes in five categories, and the seven agent harnesses they work with, on the recipes.vllm-sr.ai home page" width="100%">
</picture>
<br>
<em>Figure 2: Nine routing recipes in five categories, and the seven harnesses they work with.</em>
</p>

## Every Recipe Page Shows How It Routes

Each recipe has a page, and the page is the recipe at work:

- **A routing diagram** follows the recipe's example prompts from the agent's turns through its decisions, grouped by role (plan, review, implement and ask, for example), to the levels and models of the style you chose. Hover a decision to see its rule, its step and its models.
- **Pickers** for the style, the hardware, the decision model and the harness. The decision model list holds every model that fits the hardware you pick: vela3.1-fast is the default on a CPU, and d3-flash on a GPU.
- **Generated commands** for Docker, installed with curl or pip, and for Kubernetes, plus a link that carries your choices and the recipe's `config.yaml` to download.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/routing-diagram.png" alt="The routing diagram with the plan-hard decision highlighted: its rule, its step (Strong, high effort) and its models" width="100%">
</picture>
<br>
<em>Figure 3: Hover a decision for its rule, its step and its models.</em>
</p>

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/setup.png" alt="A recipe page's pickers: the Open Weights, Closed Models and Hybrid AI styles, and hardware from a CPU to AMD Instinct and NVIDIA GPUs" width="100%">
</picture>
<br>
<em>Figure 4: Pick a style and your hardware; the decision models that fit and the commands follow.</em>
</p>

## From One Command to a Routed Agent

Copy the link from any recipe page, or use the recipe's id:

```bash
vllm-sr serve --recipe 'https://recipes.vllm-sr.ai/r/software-engineering?style=open-weights&decision_model=vela3.1-fast&hardware=cpu&v=1.0.0&harness=claude-code'
```

The Router starts with the recipe and its decision model, waits for the recipe's models, and prints the Dashboard's address. The Dashboard opens on the recipe's setup:

1. **Connections.** Add each source of models once: Anthropic, OpenAI, an OpenAI-compatible gateway, or vLLM and Ollama on your own machines. Credentials stay in your instance.
2. **Models.** Every step of the recipe starts with the style's recommended models. Keep them or pick others from your connections, and each choice gets a real test call.
3. **Try routing.** See the decision and step that sample prompts get, with no model calls.
4. **Activate.** Once every decision has a model that answers, the recipe goes live.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/run-it.png" alt="A recipe page's generated steps: install vllm-sr with curl or pip, then start the recipe with vllm-sr serve --recipe and its link" width="100%">
</picture>
<br>
<em>Figure 5: Every recipe page generates its own commands, for Docker and Kubernetes.</em>
</p>

Then connect your agent:

```bash
vllm-sr connect claude-code --check
```

`--check` tests the whole path end to end, running Claude Code itself on the settings connect wrote. `--launch` starts Claude Code on the Router for one session without changing its settings, and `--undo` restores them exactly. On Kubernetes, `vllm-sr recipe export` writes the recipe's config with a placeholder for each provider's secret, and `vllm-sr serve --target kubernetes` deploys it.

## Seven Harnesses, One Contract

One configuration of a recipe serves every harness the Router reads. Supporting a harness is one contract of twelve checks: it connects in one command and checks itself, the Router knows its sessions, subagents and housekeeping calls, its API reaches any backend, and every recipe passes with it. Each check names its evidence: a test, a docs section and the versions tested.

All seven harnesses are **Supported**: Claude Code, Codex, OpenCode, OpenClaw, Antigravity, DeepSeek Harness and Pi. Every routing recipe, in every style, passes connect's configuration check for each of them, 189 of 189. The [agent harness support](https://vllm-sr.ai/docs/installation/agent-harness-support) docs define the checks and the six steps to add a harness.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/harnesses.png" alt="The harness support page: Claude Code, Codex CLI, OpenCode, DeepSeek Harness, OpenClaw, Antigravity and Pi, each Supported, and the twelve checks" width="100%">
</picture>
<br>
<em>Figure 6: Seven harnesses, each Supported on one contract of twelve checks.</em>
</p>

## Engine Mode: Judgments From One Open Model

Not every app needs a router. Engine mode serves one decision model as an inference engine, with open weights at a pinned revision and no credentials:

```bash
vllm-sr serve vllm-sr/vela3.1-fast -e --platform cpu
```

On a GPU, `--platform rocm` or `--platform cuda` runs it on AMD Instinct or NVIDIA, `-dp` adds replicas, and `--dashboard` adds a playground. The Engine serves the native System One API (`POST /v1/systemone`), so any app or gateway can ask it for labels, yes-or-no answers, scores and spans. Five ready-made judgment sets give you the request in curl, Python and TypeScript:

- **Agent turn reading:** what an agent's instruction asks for, in one call: its role, complexity, relation to the session, feedback on the last answer, pace and task type.
- **Guardrails:** a jailbreak check, a safety check and personal-data spans.
- **Image and video moderation:** whether a picture or a clip is safe to show, and what kind of content it is.
- **Request intent:** the kind of work a request asks for and how much reasoning it needs.
- **Answer scoring:** how well an answer serves its request, on a four-level scale.

The model hub is organized by provider. It opens with vLLM Semantic Router's 18 open decision models, the Decision 3.x and Vela 3.x families, and it's built for other providers' open decision models to join them. Filter by family, size, what a model reads (text, images and video) and hardware, or search. Every model shows where it runs across CPU, AMD Instinct and NVIDIA: **Verified**, **Not yet verified**, or **Not supported** with the reason, such as a model that needs more memory than one GPU has.

<p align="center">
<picture>
<img src="/assets/figures/2026-12-21-vllm-sr-recipes/engine-hub.png" alt="The Engine mode hub: browse decision models by provider, or start from one of five judgment sets" width="100%">
</picture>
<br>
<em>Figure 7: Browse decision models by provider, or start from a judgment set.</em>
</p>

## Open and Extensible

Everything on recipes.vllm-sr.ai is data in [`recipes/`](https://github.com/vllm-project/semantic-router/tree/main/recipes) in vllm-project/semantic-router: routing recipes, recommendation styles, decision models filed by provider, judgment sets and harnesses, each with a schema. The site, the CLI and the Dashboard read the same files. CI validates every recipe with every style it supports, runs connect's check for every harness, and scans every file for addresses and credentials.

Adding to it is a pull request:

- **A routing recipe:** copy the closest one, write its decisions, bind each to a level, add a probe for every decision so CI checks that the recipe routes as designed, and fill in its model card.
- **A decision model:** file a model the runtime serves under its provider, as `decision-models/<provider>/<model>.yaml`. A new provider adds its directory, its logo and its families, and its models join the hub.
- **A harness:** declare its twelve checks with their evidence, following the six steps in the docs.

```bash
python3 recipes/tools/check.py   # schemas, cross-references, compositions and leaks
```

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
