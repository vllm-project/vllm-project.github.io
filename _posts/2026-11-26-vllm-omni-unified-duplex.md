---
layout: post
title: "Full-Duplex Conversations with vLLM-Omni"
author: "natureofnature, Sy0307, amy-why-3459, chickeyton, linyueqian"
summary: "How vLLM-Omni serves live voice and video conversations with a unified duplex session runtime, model-specific execution, streaming audio optimizations, and interaction-aware evaluation."
image: /assets/figures/2026-10-12-vllm-omni-unified-duplex/unified-duplex-architecture.png
social_image: /assets/figures/2026-10-12-vllm-omni-unified-duplex/unified-duplex-architecture.png
read_time_minutes: 12
tags:
  - vllm-omni
  - multimodal
  - realtime
---

Imagine asking a voice assistant to explain what it sees through your camera. Halfway through its answer, you point to a different object and say, “Actually, I meant this one.” To follow that correction, the system needs to keep receiving your voice and camera frames, preserve the conversation state, and let the new information shape its reply.

In a half-duplex interaction, listening and speaking happen in turns. Full duplex allows them to overlap: you can clarify a question while the assistant is speaking, and it can use that input to adjust its reply or yield the floor.

## TL;DR

- With MiniCPM-o 4.5, keep microphone and camera input flowing while the assistant replies over one WebSocket session, using `/v1/realtime?duplex=1` or `/v1/duplex`.
- Native duplex models incorporate new input into ongoing computation. Turn-based models build each response from committed input and history. With Server VAD, Qwen3-Omni cancels its current response when the user starts speaking.
- Try both execution modes on two GPUs with the [MiniCPM-o 4.5 and Qwen3-Omni quickstarts](#try-minicpm-o-45-and-qwen3-omni), using the same web client.

**In this post:** [Interaction modes](#from-streaming-replies-to-continuous-interaction) · [Architecture](#session-runtime-architecture) · [Interruptions](#when-the-user-speaks-during-a-reply) · [Model paths](#model-specific-execution-and-retained-state) · [Optimization and metrics](#optimizing-the-live-audio-path) · [Quickstart](#try-minicpm-o-45-and-qwen3-omni) · [What’s next](#whats-next)

## From streaming replies to continuous interaction

vLLM-Omni serves these conversations through a live session, with two ways to run the model: native duplex and turn-based execution.

**Native duplex** incorporates new input into ongoing model computation. MiniCPM-o 4.5 processes audio and video while producing its reply; Haru-4B does this with audio. Continuing input can change what the model says next or when it stops speaking. [Nemotron VoiceChat](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/nemotron_voicechat/duplex/capabilities.py) also uses native duplex execution, processing 80 ms audio frames with tool-call and session-resume support.

**Turn-based execution** starts a separate inference request for each committed turn. In a Qwen3-Omni session, microphone audio continues arriving during playback. With Server VAD, speech onset cancels the current response; once the new turn is committed, the model can start the next reply. Both execution modes use the same duplex session interface.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/interfaces.html" title="Interfaces, interaction modes and model execution: request-response and duplex session paths" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 1000px; border: 0; overflow: hidden;"></iframe>

*Figure 1. Interfaces, interaction modes, and model execution are separate layers. Select a branch to highlight its model profiles. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/interfaces.html).*

The duplex protocol builds on OpenAI Realtime event names and adds video input, session recovery, and playback reporting. Each model advertises its available operations in [`session.capabilities`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md).

## Session runtime architecture

Consider how MiniCPM-o 4.5 handles the camera conversation above. When the user points to another object and corrects the question, the new camera frame and speech pass through the API Server to the session runtime, which orders them alongside model outputs. MiniCPM processes the correction with its retained context while the client plays the audio already received.

MiniCPM, AURA, and Qwen3-Omni divide generation into serving stages. The **Thinker** interprets the input and generates the response content. The **Talker** generates speech tokens, and **Code2Wav** decodes them into PCM audio samples. Each stage can contain several neural modules. Haru-4B combines its backbone, audio head, and codec in one serving stage.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/architecture.html" title="Inside a live duplex session: communication, session coordination, and model execution" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 960px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Step through the input and output paths, or click a component to explore its role. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/architecture.html).*

| Component | Responsibility |
|---|---|
| **API Server** | Read and validate WebSocket messages, translate them into commands, render outgoing events, and manage connection attachment and replay information. |
| **EngineClient** | Expose session handles to the application, coordinate open/close/resume operations, submit commands, and deliver each session's events to its consumer. |
| **Duplex Orchestrator** | Admit sessions, order session work, coordinate responses and playback state, and submit model work through the stage machinery. |
| **Model plugin** | Prepare model inputs, declare capabilities, and interpret model outputs, such as MiniCPM’s `LISTEN` / `SPEAK` decisions. |
| **Model stages** | Encode inputs, run generation, retain model computation state where supported, and produce text, codec tokens, or PCM audio. |

The [framework’s separation of responsibilities](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md#architecture) lets each model supply its input preparation and speech decisions while the session runtime handles command ordering and playback progress. In the camera example, MiniCPM’s plugin interprets its listening decision; the runtime tracks which response is active and how much audio has played.

The API and orchestrator share a frontend process, with the orchestrator on its own thread and event loop. Stage engines and GPU workers run in separate processes. [Replica placement](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#duplex-replica-placement) can assign a session to stages on other hosts. The `least_sessions` policy reserves a replica group when the session opens, and that assignment lasts for the session’s lifetime. Replica failure requires a new session.

Each session also has a bounded output buffer. A slow consumer that exceeds its limit causes that response to fail and that session to close. The client then opens a new session.

## When the user speaks during a reply

In the camera conversation, the user might add “the one on the left” while the assistant is still explaining. MiniCPM can use that clarification to adjust the explanation or stop speaking. If the user presses Stop, or a configured VAD policy triggers an interruption, the application needs to stop the current response and handle the audio waiting to play. These actions involve the model, the client player, and the serving runtime:

| Mechanism | What changes | Example |
|---|---|---|
| **Model-driven speech** | The model responds to continuing input and determines its subsequent speech or silence. | MiniCPM `LISTEN` / `SPEAK`; Haru speech output. |
| **Local playback stop** | The client stops playing queued audio. Inference can continue unless separately cancelled. | Holding the talk button in the AURA demo. |
| **Server cancellation** | The serving runtime cancels the active generation. The client must also stop playback and clear queued audio for that response. | Qwen3-Omni with Server VAD. |

In the MiniCPM web client, [`response.listen` updates the listening state without clearing the playback queue](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/app/static/app.js#L746-L750), so previously buffered audio can continue playing. Stopping that audio requires a separate client playback action.

**Server VAD** uses Silero to detect speech activity and applies a configurable silence policy to determine when to commit a turn. In Qwen3-Omni duplex sessions, detected speech onset cancels an active response.

**Semantic VAD** builds on that Silero-based detection path, adding [Smart Turn v3.2](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md#semantic-vad-silero--smart-turn) to predict turn completion at candidate pauses. If the prediction is incomplete, the session continues buffering the same turn. A completion prediction or the silence timeout commits the turn through the existing session and response-handling flow.

In the duplex runtime, both Server VAD and Semantic VAD require `interrupt_response=true`. `create_response` controls whether a detector-triggered commit also starts a response. Semantic VAD is available for turn-based sessions; native auto-responding sessions reject `semantic_vad`.

Session resume differs by model. MiniCPM-o 4.5, AURA, Qwen3-Omni, JoyAI, and Nemotron VoiceChat can reattach a client while the original session is alive and its events remain available for replay. Haru requires a new session after disconnect. If the engine or frontend restarts, the client opens a new session. The [session capabilities](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md) describe these model-specific limits.

### Shared tool-call lifecycle

Adapters with tool support send a call to the client, which executes it and returns a `function_call_output`. Input can continue while the tool runs. The runtime matches results to calls and rejects duplicate or late results. Applications can use [`DuplexToolRunner`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/clients/tool_calls.py) to dispatch registered functions.

Clients can cancel a pending call with `function_call.cancel`. Qwen receives cancellation and timeout notices as tool messages in a later prompt. The [tool-call protocol](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#tool-calls-results-deadlines-and-cancellation) specifies delivery and retry rules for each model.

## Model-specific execution and retained state

MiniCPM-o 4.5, Haru-4B, AURA, and Qwen3-Omni arrange their encoders, language models, and audio generation differently. Figure 3 shows the modules in each serving stage and the state carried into the next input.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/models.html" title="Speech execution and state: compare MiniCPM-o 4.5, Haru-4B, AURA, and Qwen3-Omni" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 1000px; border: 0; overflow: hidden;"></iframe>

*Figure 3. Switch models and step through their encoders, autoregressive modules, waveform decoders, and retained state. Brackets group neural modules into serving stages. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/models.html).*

### MiniCPM-o 4.5: the model decides when to speak

MiniCPM makes its own `LISTEN` / `SPEAK` decisions as audio and video arrive. Its Thinker combines input encoding with language-model computation at a one-second input cadence (`chunk_period_ms=1000`). `LISTEN` keeps the session listening. `SPEAK` passes text and model features to the Talker for speech generation.

The [three-stage pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) reuses language-model and audio-processing state across input chunks. The Thinker’s context follows the per-session [`extra_body.sliding_window_mode`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#L648-L659) setting, which defaults to `basic`.

### Haru-4B: audio generation inside one stage

Haru generates audio within the language-model processing loop. Its Qwen3.5 backbone, MeanFlow audio head, and VibeVoice codec run in [one serving stage](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/haru/pipeline.py), and each generated audio latent feeds the next frame.

Haru processes 24 kHz audio in 3,200-sample frames, about 133 ms each, retaining one engine request as frames arrive. The server buffers smaller packets into frames. The [serving recipe](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/recipes/higurashi-ai/Haru-4B-H200.md) specifies packet sizing and pacing. Reconnecting after a disconnect requires a new public session.

### AURA and Qwen3-Omni: each response starts from history

AURA and Qwen3-Omni build each response from the current committed input and retained conversation history. The session stays open across these inference requests. Committing input and requesting a response can be separate operations.

[AURA](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/aura_omni/pipeline.py) follows **ASR → Thinker → Talker → Code2Wav**. It requires video, with optional speech input converted to text by automatic speech recognition (ASR). Its history retains transcripts, video clips, and assistant text.

[Qwen3-Omni](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/qwen3_omni/duplex/plugin.py) feeds audio-encoder features and visual features directly into its Thinker. Its default `full_history` policy keeps effective original messages and media. A request that exceeds the deployed context or media limits returns `input_capacity_exceeded`; the adapter does not silently drop old turns.

### JoyAI: memory of what the model has seen

JoyAI carries visual memory into later observations. Background requests to its vision-language model summarize older frame chunks and consolidate them into longer-term memory. Conversation text can also be summarized during idle time. Each request combines the current observation, recent conversation, and available memory, within the limits set by the [JoyAI memory policy](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#joyai-visual-and-conversation-memory).

JoyAI accepts text and video, with an ASR stage in its audio-enabled pipeline. The [duplex profile](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/deploy/joyai_vl_interaction_duplex.yaml) streams output between the vision-language model, speech-token generation, and waveform decoding. Its `delegate` function lets an application handle a question outside the model and return the result with a later observation.

### Context selection and background summaries

Qwen also offers [two experimental history policies](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md#experimental-qwen-history-policy) alongside `full_history` and the `recent` window. `bounded_recent` selects complete recent turns within a context and media budget. `incremental` combines uncompressed turns with summaries, folding older text and audio into bounded text memory and images into visual memory. Both experimental policies reject tool calls.

JoyAI and Qwen’s `incremental` policy use `SessionMemoryRuntime` to run and cancel background summary requests and release their resources. Summaries retain links to their source messages, so edits or deletions invalidate affected summaries. Prompt budgets and source-retention limits are configured separately.

## Optimizing the live audio path

MiniCPM-o 4.5 batches work from active sessions through its Thinker, Talker, and Code2Wav stages, with separate state for each conversation. Its [execution profiles](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/minicpm_o45_mrv2_performance.md) apply several optimizations along this path:

- **Code2Wav graphs and fusion.** Conditional flow matching (CFM) and the HiFT vocoder use CUDA Graphs. The flow-matching model’s Diffusion Transformer (DiT) has a fused implementation. Codec chunks include left context to preserve audio continuity. A graph cache reuses captured execution shapes across compatible chunks.
- **Multi-frame Talker.** The CUDA settings in `minicpmo_4_5.yaml` enable several codec frames per step. These multi-frame (K-step) batches replay a CUDA graph for compatible sampling settings. Mixed prefill/decode uses the single-frame path. The `minicpmo_4_5_2gpu.yaml` quickstart below uses the single-frame Talker.
- **Streaming between stages.** Async chunks let downstream stages begin work as upstream results arrive. Chunk length controls delivery cadence, and left context supplies the decoder’s history at each boundary.

[Engineering TTS Inference in vLLM-Omni](https://vllm-project.github.io/2026/06/23/vllm-omni-tts.html) explains the chunking and decoder-context trade-offs behind this audio path.

### Latency, continuity, and conversation quality

For a live conversation, measure time to first audio, gaps during playback, and behavior as session count and duration grow. Generation **RTF = generation time / generated audio duration**; below one means faster-than-playback generation. Report input-pacing time separately when a benchmark streams its inputs in real time.

[OmniInteract](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/benchmarks/omniinteract.py) and [Omni-DuplexEval](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/tests/e2e/accuracy/omni_duplex_eval/README.md) evaluate understanding and conversational behavior with streamed inputs. The Omni-DuplexEval guide includes a MiniCPM evaluation path.

## Try MiniCPM-o 4.5 and Qwen3-Omni

These examples use the same realtime web client to explore two execution modes. Use a [v0.34.0 checkout](https://github.com/vllm-project/vllm-omni/tree/06a28821a7f72bdb436c3df656b10f67fded0846) and matching installation, following the [installation guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/getting_started/installation/README.md). Run the commands from that checkout. The deploy profiles below use two GPUs: the Thinker runs on GPU 0, while Talker and Code2Wav share GPU 1. Run one backend at a time and select a deployment profile that fits your GPU memory.

### MiniCPM-o 4.5: native audio-video interaction

The Code2Wav path uses `step-audio2==1.0.0`, which is included in the repository's [development dependencies](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/pyproject.toml#L93-L95). If your serving environment does not already include it, install it first:

```bash
pip install step-audio2==1.0.0
```

Start the backend:

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_2gpu.yaml \
  --port 8099
```

Once the backend is ready, start the web client in another terminal:

```bash
curl --fail http://127.0.0.1:8099/health
python -m examples.online_serving.realtime_web --profile minicpm-native \
  --backend ws://127.0.0.1:8099 --port 7862
```

Open `http://localhost:7862`, start a session, and enable **Camera**. Ask about an object, then add information while the assistant is speaking. The client keeps sending microphone audio and camera frames; the model controls `LISTEN` / `SPEAK` without client commits or Server VAD. The event log exposes those decisions alongside streaming output. Previously buffered audio may continue playing when the model yields, as discussed above.

The backend uses the model-bundled reference voice by default; add `--ref-audio /path/to/reference.wav` to the client command to choose another. See the [MiniCPM serving guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/minicpmo/README.md) for other GPU layouts and the [shared UI guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md) for remote access. Browser microphone and camera capture require localhost or HTTPS.

### Qwen3-Omni: automatic turns with Server VAD

This example keeps a live session while each committed utterance starts a new Thinker → Talker → Code2Wav request. v0.34 requires [Model Runner V2](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#stage-level-runner-selection) for stage execution, so use `qwen3_omni_duplex_mrv2.yaml` as the base profile below.

Install ONNX Runtime and obtain the pinned Silero v6.2 ONNX artifact from `istupakov/silero-vad-onnx`, as described in the [Server VAD prerequisites](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md#L138-L146). Create `qwen3_vad.yaml`, replacing both paths with absolute paths on the backend host:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex_mrv2.yaml
duplex_session:
  server_vad_model_path: /path/to/silero_vad.onnx
  model_custom_options:
    history_policy: recent
```

Talker and Code2Wav share GPU 1, so the profile recommends [NVIDIA MPS](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#experimental-mps-deployment) for colocated execution.

The example selects `recent` to trim older turns as the conversation grows. The v0.34 default, `full_history`, preserves original inputs and reports `input_capacity_exceeded` when they exceed the request limits. This profile allows four audio inputs and eight images per request, so full history can exhaust the audio allowance on the fifth spoken turn. The web client’s [Camera track](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/app/static/profiles/qwen3_turn.js#L53-L70) keeps up to eight images, deleting the oldest before adding another. `recent` keeps a limited conversation window; it does not summarize discarded context.

Start the backend:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config qwen3_vad.yaml --port 8091
```

Once it is ready, start the same web client with the Qwen profile:

```bash
curl --fail http://127.0.0.1:8091/health
python -m examples.online_serving.realtime_web --profile qwen3-turn \
  --backend ws://127.0.0.1:8091 --vad --port 7863
```

Open `http://localhost:7863`. Speak and pause to let Server VAD commit a turn, then speak during the answer to exercise cancellation and the next response. Enable **Camera** to include sampled frames with spoken turns.

The camera correction makes the difference between the demos visible. MiniCPM incorporates it into ongoing computation and decides how to continue. With Qwen and Server VAD, the new speech cancels the current response, and the next reply uses the updated conversation history. Both interactions run through the same session interface and web client.

## What’s next

[Multi-frontend routing](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#multiple-frontends) currently accepts non-resumable plugins. Extending it to reconnect clients to existing sessions is the next step for shared frontend deployments.

## References

- [Full-Duplex Serving Roadmap and PR Status — RFC #6494](https://github.com/vllm-project/vllm-omni/issues/6494): the roadmap and development history behind the duplex serving work.
- [Design of Unified Full-duplex Framework — RFC #7181](https://github.com/vllm-project/vllm-omni/issues/7181): the motivation for separating communication, session coordination, and model execution.
- [Full-duplex framework design](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md): session ownership, command ordering, cancellation, and stage coordination in the implementation discussed here.
- [Realtime and Duplex API guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md): endpoints, messages, model capabilities, playback feedback, and session recovery.
- [Haru pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/haru/pipeline.py) and [serving recipe](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/recipes/higurashi-ai/Haru-4B-H200.md): single-stage audio generation, frame buffering, and per-conversation state.
- [MiniCPM-o 4.5 pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) and [execution and performance design](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/minicpm_o45_mrv2_performance.md): model stages, retained state, and implementation-specific optimization.
- [AURA integration — PR #7633](https://github.com/vllm-project/vllm-omni/pull/7633) and [AURA pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/aura_omni/pipeline.py): the ASR–Thinker–Talker–Code2Wav path and its duplex integration.
- [Qwen3-Omni duplex adapter](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/qwen3_omni/duplex/plugin.py): turn-based execution and input/history preparation within a duplex session.
- [OmniInteract implementation](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/benchmarks/omniinteract.py) and [Omni-DuplexEval integration guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/tests/e2e/accuracy/omni_duplex_eval/README.md): evaluation of streamed multimodal inputs and conversational behavior.
- [Silero VAD](https://github.com/snakers4/silero-vad): acoustic speech-activity detection.
- [Pipecat Smart Turn](https://github.com/pipecat-ai/smart-turn) and [LiveKit turn detection](https://docs.livekit.io/agents/logic/turns/turn-detector/): turn-completion detection and its combination with acoustic VAD.
- [vLLM Office Hours #57 — vLLM-Omni Project Update & Demos](https://docs.google.com/presentation/d/1L84FWrGAI-fns6TaR0Q8R6I9CvbrWQvbVbGl_KtXhy8/edit): the September 2026 presentation, including the v0.28 duplex update on slide 19.
- [Streaming Requests & Realtime API in vLLM](https://vllm-project.github.io/2026/01/31/streaming-realtime.html): incremental input processing and the Realtime transport foundation.
- [Engineering TTS Inference in vLLM-Omni](https://vllm-project.github.io/2026/06/23/vllm-omni-tts.html): staged speech generation, batching, CUDA Graphs, and model-specific kernels.
- [Experience and Lessons Learned from Serving Multi-Stage Qwen3-Omni in vLLM-Omni](https://vllm-project.github.io/2026/07/01/qwen3-omni-optimization.html): stage-level optimization methods and performance measurement.
- [Announcing vLLM-Omni](https://vllm-project.github.io/2025/11/30/vllm-omni.html): the project's original multimodal and multi-stage serving architecture.

<script>
(function () {
  window.addEventListener('message', function (event) {
    var data = event.data;
    if (event.origin !== window.location.origin || !data || data.type !== 'vllm-embed-resize' || !Number.isFinite(data.height)) return;
    document.querySelectorAll('iframe.vllm-embed').forEach(function (frame) {
      if (frame.contentWindow === event.source) {
        frame.style.height = Math.max(400, Math.min(2400, Math.ceil(data.height))) + 'px';
      }
    });
  });
})();
</script>
