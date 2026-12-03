---
layout: post
title: "Full-Duplex Conversations with vLLM-Omni"
author: "natureofnature, Sy0307, amy-why-3459, chickeyton, linyueqian, psv666, NumberWan"
summary: "How vLLM-Omni serves live voice and video conversations: session architecture, model-specific execution, Thinker and speech-generation performance, and native duplex benchmarks."
image: /assets/figures/2026-10-12-vllm-omni-unified-duplex/unified-duplex-architecture.png
social_image: /assets/figures/2026-10-12-vllm-omni-unified-duplex/unified-duplex-architecture.png
read_time_minutes: 18
tags:
  - vllm-omni
  - multimodal
  - realtime
---

Imagine asking a voice assistant to explain what it sees through your camera. A plane and a bird are both in view. “What’s that up there?” you ask. The assistant starts describing the plane. Halfway through its answer, you say, “I meant the bird on the left. Is that a hawk?”

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/interaction.html" title="A camera correction in Chat Completions, turn-based execution, and native duplex" scrolling="no" style="display: block; width: 100%; height: 650px; border: 0; overflow: hidden;"></iframe>

*Figure 1. Chat Completions receives the correction in a second request. The two duplex timelines show how Qwen3-Omni and MiniCPM handle the same correction mid-answer. [Open the comparison](/assets/interactive_pages/vllm-omni-duplex/interaction.html).*

In a half-duplex voice interaction, the two sides take turns speaking. A full-duplex connection lets the client send your correction while the answer about the plane is still playing. A turn-based model can use that same connection and take the correction into account when it starts its next response.

## TL;DR

- With MiniCPM-o 4.5, you can keep talking and pointing the camera while the assistant answers. The model decides whether to continue speaking or listen.
- Native duplex models incorporate new input into ongoing computation. Turn-based models build each response from committed input and history. In the Qwen3-Omni quickstart, the web client stops playback when Server VAD detects that you’re speaking again.
- Try both execution modes with the [MiniCPM-o 4.5 and Qwen3-Omni quickstarts](#try-minicpm-o-45-and-qwen3-omni), using the same web client.

**In this post:** [Interaction modes](#from-streaming-replies-to-continuous-interaction) · [Architecture](#session-runtime-architecture) · [Interruptions](#when-the-user-speaks-during-a-reply) · [Model paths](#model-specific-execution-and-retained-state) · [Pipeline performance](#optimizing-the-live-audio-path) · [Quickstart](#try-minicpm-o-45-and-qwen3-omni) · [What’s next](#whats-next)

## From streaming replies to continuous interaction

With **Chat Completions**, the input for the current reply was fixed when the client sent `POST /v1/chat/completions`. Setting `stream: true` lets you hear that reply as it is generated. To tell the model which object you meant, the client can send a second request while the first reply is still playing. That request carries the new frame, your correction, and any earlier messages the model needs.

A **duplex session** keeps both directions open on one WebSocket. While audio comes back from the server, the client keeps sending camera frames and microphone audio. The camera keeps streaming as your question about the bird arrives in the same session. What happens next depends on how the model runs.

**Turn-based execution.** When Server VAD detects your voice, the Qwen3-Omni web client stops playing the answer about the plane. After you pause, the server commits your turn and starts a new inference request with your correction and the conversation history. The client stays in the same session throughout.

**Native duplex.** MiniCPM-o 4.5 processes the new camera frame and your voice while it is still generating speech. That input can change its next words or prompt it to pause and listen. Haru-4B also processes incoming audio while generating its own. [Nemotron VoiceChat](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/nemotron_voicechat/duplex/capabilities.py) processes 80 ms audio frames and supports tool calls and session resume.

<iframe id="interfaces-and-model-support" class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/interfaces.html" title="Interfaces, interaction modes and model execution: request-response and duplex session paths" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 1000px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Interfaces, interaction modes, and model execution are separate layers. Select a branch to highlight its model profiles. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/interfaces.html).*

Clients connect over WebSocket through `/v1/realtime?duplex=1` or its `/v1/duplex` alias. The duplex protocol builds on OpenAI Realtime event names and adds video input, session recovery, and playback reporting. Each model advertises its available operations in [`session.capabilities`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md).

## Session runtime architecture

Consider how MiniCPM-o 4.5 handles the camera conversation above. When the user asks about the bird, the new camera frame and speech pass through the API Server to the session runtime, which orders them alongside model outputs. MiniCPM processes the correction with its retained context while the client plays the audio already received.

MiniCPM, AURA, and Qwen3-Omni divide generation into serving stages. The **Thinker** interprets the input and generates the response content. The **Talker** generates speech tokens, and **Code2Wav** decodes them into PCM audio samples. Each stage can contain several neural modules. Haru-4B combines its backbone, audio head, and codec in one serving stage.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/architecture.html" title="Inside a live duplex session: communication, session coordination, and model execution" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 960px; border: 0; overflow: hidden;"></iframe>

*Figure 3. Step through the input and output paths, or click a component to explore its role. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/architecture.html).*

| Component | Responsibility |
|---|---|
| **API Server** | Read and validate WebSocket messages, translate them into commands, render outgoing events, and manage connection attachment and replay information. |
| **EngineClient** | Expose session handles to the application, coordinate open/close/resume operations, submit commands, and deliver each session's events to its consumer. |
| **Duplex Orchestrator** | Admit sessions, order session work, coordinate responses and playback state, and submit model work through the stage machinery. |
| **Model plugin** | Prepare model inputs, declare capabilities, and interpret model outputs, such as MiniCPM’s `LISTEN` / `SPEAK` decisions. |
| **Model stages** | Encode inputs, run generation, retain model computation state where supported, and produce text, codec tokens, or PCM audio. |

The [framework’s separation of responsibilities](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md#architecture) lets each model supply its input preparation and speech decisions while the session runtime handles command ordering and playback progress. In the camera example, MiniCPM’s plugin interprets its listening decision; the runtime tracks which response is active and how much audio has played.

The API and orchestrator share a frontend process, with the orchestrator on its own thread and event loop. Stage engines and GPU workers run in separate processes. [Replica placement](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#duplex-replica-placement) can assign a session to stages on other hosts. With `replica_policy: least_sessions`, the manager reserves a replica group when the session opens. That assignment lasts for the session’s lifetime. Replica failure requires a new session.

Each session also has a bounded output buffer. A slow consumer that exceeds its limit causes that response to fail and that session to close. The client then opens a new session.

## When the user speaks during a reply

In the camera conversation, the user might add “the one on the left” while the assistant is still explaining. MiniCPM can use that clarification to adjust the explanation or stop speaking. If the application cancels the response, explicitly or through a configured VAD policy, it must also handle the audio waiting to play. These actions involve the model, the client player, and the serving runtime:

| Mechanism | What changes | Example |
|---|---|---|
| **Model-driven speech** | The model responds to continuing input and determines its subsequent speech or silence. | MiniCPM `LISTEN` / `SPEAK`; Haru speech output. |
| **Local playback stop** | The client stops playing queued audio. Inference can continue unless separately cancelled. | Holding the talk button in the AURA demo. |
| **Server cancellation** | The runtime cancels any generation still in progress. Audio already queued in the browser can outlast generation. | On speech onset, the Qwen3-Omni web client also clears queued playback. |

In the MiniCPM web client, [`response.listen` updates the listening state without clearing the playback queue](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/app/static/app.js#L746-L750), so previously buffered audio can continue playing. Stopping that audio requires a separate client playback action.

**Server VAD** uses Silero to detect speech activity and applies a configurable silence policy to determine when to commit a turn, reusing the existing session buffering and commit/response flow. Silero provides acoustic cues; deciding whether the user has finished their thought or intends to interrupt also requires conversational context.

**Semantic VAD** builds on that Silero-based detection path, adding [Smart Turn v3.2](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md#semantic-vad-silero--smart-turn) to predict turn completion at candidate pauses. If the prediction is incomplete, the session continues buffering the same turn. A completion prediction or the silence timeout commits the turn through the existing session and response-handling flow.

In the duplex runtime, both Server VAD and Semantic VAD require `interrupt_response=true`. `create_response` controls whether a detector-triggered commit also starts a response. Semantic VAD is available for turn-based sessions; native auto-responding sessions reject `semantic_vad`.

Session resume differs by model. MiniCPM-o 4.5, AURA, Qwen3-Omni, JoyAI, and Nemotron VoiceChat can reattach a client while the original session is alive and its events remain available for replay. Haru requires a new session after disconnect. If the engine or frontend restarts, the client opens a new session. The [session capabilities](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md) describe these model-specific limits.

### Shared tool-call lifecycle

Adapters with tool support send a call to the client, which executes it and returns a `function_call_output`. Input can continue while the tool runs. The runtime matches results to calls and rejects duplicate or late results. Applications can use [`DuplexToolRunner`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/clients/tool_calls.py) to dispatch registered functions.

Clients can cancel a pending call with `function_call.cancel`. Qwen receives cancellation and timeout notices as tool messages in a later prompt. The [tool-call protocol](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#tool-calls-results-deadlines-and-cancellation) specifies delivery and retry rules for each model.

## Model-specific execution and retained state

MiniCPM-o 4.5, Haru-4B, AURA v2, and Qwen3-Omni arrange their encoders, language models, and audio generation differently. Figure 4 shows the modules in each serving stage and the state carried into the next input.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/models.html" title="Speech execution and state: compare MiniCPM-o 4.5, Haru-4B, AURA v2, and Qwen3-Omni" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 1000px; border: 0; overflow: hidden;"></iframe>

*Figure 4. Switch models and step through their encoders, autoregressive modules, waveform decoders, and retained state. Brackets group neural modules into serving stages. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/models.html).*

### MiniCPM-o 4.5: the model decides when to speak

MiniCPM makes its own `LISTEN` / `SPEAK` decisions as audio and video arrive. Its Thinker combines input encoding with language-model computation at a one-second input cadence (`chunk_period_ms=1000`). A standalone `LISTEN` keeps the session listening. `SPEAK` passes text and model features to the Talker for speech generation.

MiniCPM reuses language-model and audio-encoder state across input chunks. In long conversations, the Thinker’s language model uses a sliding window (`basic` by default). When the window fills, it can free whole blocks of older KV entries and update the rotary position encoding of the retained keys in place. This lets it reuse the retained context on the next chunk without running prefill over it again. [Three-stage pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) · [Session window setting](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md?plain=1#L648-L659) · [KV window implementation](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/duplex/window_kv.py#L8-L28)

### Haru-4B: audio generation inside one stage

Haru generates audio within the language-model processing loop. Its Qwen3.5 backbone, MeanFlow audio head, and VibeVoice codec run in [one serving stage](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/haru/pipeline.py), and each generated audio latent feeds the next frame.

Haru processes 24 kHz audio in 3,200-sample frames, about 133 ms each, retaining one engine request as frames arrive. The server buffers smaller packets into frames. The [serving recipe](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/recipes/higurashi-ai/Haru-4B-H200.md) specifies packet sizing and pacing. Reconnecting after a disconnect requires a new session.

### AURA v2 and Qwen3-Omni: each response starts from history

AURA v2 and Qwen3-Omni build each response from the current committed input and retained conversation history. The session stays open across these inference requests.

AURA v2 support [merged after v0.34.0](https://github.com/vllm-project/vllm-omni/pull/10552) and shares the four-stage pipeline used by AURA v1. Each camera turn includes video frames. If the user also speaks, Qwen3-ASR transcribes the audio. The Qwen3.5 Thinker reads the frames, any transcript, and the session history. Its first token selects `<|silent|>` to end the turn quietly or `<|respond|>` to generate a reply. For a spoken reply, the Qwen3-TTS Talker converts the completed text to codec tokens, and Code2Wav decodes them into 24 kHz audio. [AURA v2 execution path](https://github.com/vllm-project/vllm-omni/blob/4a11d2ad952be4e8fded10ae2449cb17b2bd524d/docs/design/aura_v2_duplex.md)

[Qwen3-Omni](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/qwen3_omni/duplex/plugin.py) feeds audio-encoder features and visual features directly into its Thinker. Its default `full_history` policy preserves the original messages and media in the current conversation history. A request that exceeds the deployed context or media limits returns `input_capacity_exceeded`; the adapter does not silently drop old turns.

### JoyAI: memory of what the model has seen

JoyAI uses turn-based execution and carries visual memory into later observations. Background requests to its vision-language model summarize older frame chunks and consolidate them into longer-term memory. Conversation text can also be summarized during idle time. Each request combines the current observation, recent conversation, and available memory, within the limits set by the [JoyAI memory policy](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#joyai-visual-and-conversation-memory).

JoyAI accepts text and video, with an ASR stage in its audio-enabled pipeline. The [duplex profile](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/deploy/joyai_vl_interaction_duplex.yaml) streams output between the vision-language model, speech-token generation, and waveform decoding. Its `delegate` function lets an application handle a question outside the model and return the result with a later observation.

### Context selection and background summaries

Qwen also offers [two experimental history policies](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md#experimental-qwen-history-policy) alongside `full_history` and the `recent` window. `bounded_recent` selects complete recent turns within a context and media budget. `incremental` combines uncompressed turns with summaries, folding older text and audio into bounded text memory and images into visual memory. Both experimental policies reject tool calls.

JoyAI and Qwen’s `incremental` policy use `SessionMemoryRuntime` to run and cancel background summary requests and release their resources. Summaries retain links to their source messages, so edits or deletions invalidate affected summaries.

### Native and turn-based duplex in action
{: #camera-demos}

<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 19rem), 1fr)); gap: 1.25rem; align-items: start; margin: 0.75rem 0 1.5rem;">
  <figure style="margin: 0; min-width: 0;">
    <strong style="display: block; margin-bottom: 0.45rem;">MiniCPM-o 4.5 · Native duplex</strong>
    <video id="minicpm-camera-demo" aria-label="MiniCPM recalls a charging case seen earlier. Mandarin audio with English subtitles." controls playsinline preload="none" width="960" height="620" style="display: block; width: 100%; height: auto;" poster="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-remember-the-case.jpg">
      <source src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-remember-the-case.mp4" type="video/mp4">
      <a href="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-remember-the-case.mp4">Watch the charging case demo</a>
    </video>
    <figcaption style="margin-top: 0.45rem;">MiniCPM keeps listening and watching while it speaks. Later in the same session, the user asks about a charging case he has put away. MiniCPM recalls the little pig on the case.</figcaption>
  </figure>
  <figure style="margin: 0; min-width: 0;">
    <strong style="display: block; margin-bottom: 0.45rem;">AURA v2 · Push-to-talk</strong>
    <video id="aura-camera-demo" aria-label="AURA v2 push-to-talk demo. The user holds the talk button to ask a question and releases it to send the turn. Mandarin audio with English subtitles." controls playsinline preload="none" width="960" height="620" style="display: block; width: 100%; height: auto;" poster="/assets/figures/2026-10-12-vllm-omni-unified-duplex/aura-v2-circle-to-ask.jpg">
      <source src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/aura-v2-circle-to-ask.mp4" type="video/mp4">
      <a href="/assets/figures/2026-10-12-vllm-omni-unified-duplex/aura-v2-circle-to-ask.mp4">Watch the AURA v2 push-to-talk demo</a>
    </video>
    <figcaption style="margin-top: 0.45rem;">The camera stays on between turns. The user holds the talk button to ask about the vending machine and releases it to send the question. On the next turn, AURA v2 identifies the wet-floor sign.</figcaption>
  </figure>
</div>

## Optimizing MiniCPM from live input to speech
{: #optimizing-the-live-audio-path}

In a live MiniCPM-o 4.5 conversation, the user sets the pace and the model decides when to speak. To measure how quickly MiniCPM can produce speech once the input is ready, we start with English Seed-TTS over Chat Completions. Each request supplies the text to speak and a reference recording up front. This gives us a repeatable way to time the same Thinker, Talker, and Code2Wav stages that produce speech in a duplex session.

On one H100, mean audio real-time factor (RTF) fell **from 0.341 to 0.065 with one request at a time** and **from 1.540 to 0.150 with eight concurrent requests** between September 1 and November 20. RTF divides the time from request submission to the last audio packet by the duration of the generated speech. At eight concurrent requests, the first packet arrived in **324 ms** on average, down from **4.14 seconds**. Starting November 12, the benchmark skips empty audio packets when it records the first packet for latency and the last packet for RTF. [Benchmark timing change](https://github.com/vllm-project/vllm-omni/pull/10001)

A [native duplex replay](#listening-and-responding-in-a-live-session) measures how long the first audio packet takes to reach the client while recorded speech and video stream into the session.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-seed-tts-h100-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-seed-tts-h100.png" width="100%" alt="Mean Seed-TTS audio RTF on one H100 from September 1 to November 20, on a shared log scale. The eight-request curve falls from 1.540 to 0.150, with drops around decoder fusion, cross-voice batching and the five-step solver. The single-request curve falls from 0.341 to 0.065, with its sharpest drop on November 6, when the Talker used up to eight frames per step.">
</picture>

*Figure 5. Nightly H100 Seed-TTS measurements from September 1 to November 20, with 32 prompts at concurrency 1 and 128 at concurrency 8. The lines bridge two gaps in the measurements (September 16–17 and November 18–19). Labels mark optimizations in use on the dates shown. Vertical dashed lines pair the two concurrency measurements on October 21 and November 6. [Benchmark configuration](https://github.com/vllm-project/vllm-omni/blob/dee0da70d548420436ffea43ab53b65ee142b3e5/tests/dfx/perf/tests/test_minicpmo_4_5.json)*

On October 21, with cross-voice batching in use, eight-request RTF was 21% lower than the day before. Single-request RTF stayed near 0.15. On November 6, single-request RTF fell from 0.144 to 0.090 while eight-request RTF rose from 0.237 to 0.248. The H100 configuration that day included an early CUDA implementation that let the Talker generate up to eight frames per step. Figure 7 tests that choice separately on L20X with Model Runner V2. [Early multi-frame Talker](https://github.com/vllm-project/vllm-omni/pull/9733)

Figure 6 shows how paged KV caching and CUDA Graph replay speed up the Thinker’s streaming audio encoder. Figures 7–10 examine four of Figure 5’s eight milestones along the speech output path, from multi-frame Talker decoding to waveform generation. The experiments span H100, H800, and L20X GPUs, with hardware and workload held fixed within each comparison.

### The Thinker reads incoming speech and video

While MiniCPM is speaking, its Thinker keeps listening. The v0.34 H200 duplex profile enables incremental feature extraction before audio reaches the GPU. As each microphone chunk arrives, the CPU reuses power spectra for overlapping frames and computes spectra for new audio and frames at the window edges. [H200 duplex profile](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/deploy/minicpmo_4_5_duplex_h200.yaml#L22-L27)

On the GPU, the audio encoder keeps each session’s attention history in a paged KV cache and batches incoming chunks from several sessions. On one H100, paged KV storage and CUDA Graph replay together reduced the time to encode eight chunks from **11.88 ms to 3.69 ms**. The camera path also replays the vision encoder for matching image shapes. In a separate single-image test with 1,024 image tokens, encoding took **2.52 ms**, down from **8.34 ms**.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-thinker-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-thinker-ab.png" width="100%" alt="On one H100 with 201 frames of history per stream, encoding eight audio chunks takes 11.88 ms in eager execution and 3.69 ms with paged KV storage and CUDA Graphs. At sixteen chunks the same times are 17.13 and 5.35 ms.">
</picture>

*Figure 6. Thinker audio-encoder time on one H100. Each stream contributes one new chunk, with 201 frames of audio history. [Audio and vision encoder benchmarks](https://github.com/vllm-project/vllm-omni/pull/8430)*

After encoding, the Thinker can choose to keep listening or start a reply. Its native duplex sampler selects tokens on the GPU and defers the CPU update to each session’s token history. With the full set of Stage 0 changes and eight concurrent sessions on one H100, the median time from audio commit to the first audio packet at the client fell from **245.8 ms to 121.2 ms**. [Client first-audio benchmark](https://github.com/vllm-project/vllm-omni/pull/8430)

Ordinary chat requests on the same CUDA deployment can use n-gram speculative decoding to draft up to seven text tokens. The scheduler skips drafting whenever a batch contains a native duplex request. [Thinker decoding in v0.34](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/minicpm_o45_mrv2_performance.md#thinker-speculative-decoding)

### The Talker generates several frames per step

The Talker can generate several codec frames before handing control back to the scheduler. In a paired test of **up to eight sequential frames per scheduler step versus one**, the largest gain came with a single request, where mean RTF fell from **0.1125 to 0.0792**. At four concurrent requests it fell 12.8%. At 8, 16, and 32 requests, the single-frame configuration was faster. The largest difference in its favor was 6.0% at concurrency 16.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-talker-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-talker-ab.png" width="100%" alt="With eight codec frames per Talker step, mean RTF relative to single-frame decode changes by minus 29.6%, minus 12.8%, plus 1.5%, plus 6.0%, and plus 2.5% at 1, 4, 8, 16, and 32 concurrent requests.">
</picture>

*Figure 7. Change in mean audio RTF relative to single-frame decode. Below zero favors eight frames per step. Both runs used Model Runner V2 and CUDA MPS on the same L20X with the same turn-based serving profile (`d5ac14675`). [Paired Talker benchmark](https://github.com/vllm-project/vllm-omni/pull/10288)*

### Code2Wav decodes speech in chunks

For each chunk of speech tokens from the Talker, Code2Wav generates a mel spectrogram. Its model is trained with conditional flow matching (CFM) to predict how the current estimate should change. During inference, an Euler solver applies those updates one step at a time. In the September 18 build, the decoder grouped chunks of similar mel lengths into buckets so the solver could reuse a CUDA Graph across chunks. [Decoder graph bucketing](https://github.com/vllm-project/vllm-omni/pull/7416)

With the original ten-step solver, the CPU launched a CUDA Graph for each step. By September 29, the *Whole-Euler* optimization captured the entire loop for the current chunk or batch in a single graph. One replay runs all ten steps in order. HiFT then converts the finished spectrogram into playable audio. By October 9, the decoder also pre-captured HiFT graphs for the continuation and final chunks of a single stream. [Whole-Euler graph](https://github.com/vllm-project/vllm-omni/pull/8007) · [Single-stream HiFT graphs](https://github.com/vllm-project/vllm-omni/pull/8515)

Figure 8 measures how long Code2Wav spends decoding the next chunk for each stream in a batch. On one H100, a batch of eight 78-token chunks took **183 ms** with the optimizations switched off. Fusing operations inside the solver’s diffusion transformer (DiT) reduced the number of GPU kernel launches and brought the time to **169 ms**. The combined configuration added a slot pool that reuses GPU memory for attention across chunks and pre-captured CUDA Graphs for common chunk shapes. It took **157 ms**. The largest saving came from extending TensorFloat-32 (TF32), already used in fused attention, to the solver’s dense matrix multiplications. The same batch then took **73 ms**, about **60% less GPU time** than the baseline. [DiT fusion on CUDA](https://github.com/vllm-project/vllm-omni/pull/8557)

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-decoder-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-decoder-ab.png" width="100%" alt="For a batch of eight continuation chunks on one H100, DiT fusion cuts GPU decode time by 7.5%, the combined optimizations by 13.9%, and the combination with dense TF32 by 60.3%. All three use the same baseline.">
</picture>

*Figure 8. Median GPU time to decode a batch of continuation chunks, measured over five repetitions after three warmups. At each batch size, zero is the baseline with the optimizations switched off. A value of −60% means the GPU finishes the batch in 40% of the baseline time. [Decoder benchmark](https://github.com/vllm-project/vllm-omni/pull/8443)*

#### Batching requests with different voices

The CUDA decoder used to group continuation chunks by reference voice. Its Whole-Euler graph now accepts chunks with different voice references and different lengths of attention history in one batch. Each request keeps its own voice conditioning and history. With one request on an H800, mean RTF barely moved (0.128 to 0.127). At **eight concurrent requests**, it fell **from 0.569 to 0.422** even as median time to first audio rose from 1.03 to 1.08 seconds.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-voice-batching-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-voice-batching-ab.png" width="100%" alt="On one H800, cross-voice batching barely changes single-request RTF. At eight concurrent requests, mean RTF falls from 0.569 to 0.422.">
</picture>

*Figure 9. Mean audio RTF on one H800, averaged over five streaming runs per point. The two configurations completed 3,840 requests. The new decoder emitted 4.7% more audio at concurrency 8 and about 6% less at 4 and 16. [Paired benchmark](https://github.com/vllm-project/vllm-omni/pull/9159)*

#### Five solver steps per chunk

Graph replay makes each solve cheaper. Reducing the number of iterations removes work from every chunk. The deployment changed the default from ten steps to five. At eight concurrent Seed-TTS requests on one L20X, mean audio RTF fell **from 0.2746 to 0.2008**. In a separate quality check on 1,088 utterances, word error rate was **2.32%** with ten steps and **2.22%** with five. Both settings generated 4.48 seconds of audio per request on average in that check.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-solver-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-solver-ab.png" width="100%" alt="Five solver steps produce lower mean audio RTF than ten steps at every tested concurrency. At eight concurrent requests the two results are 0.2008 and 0.2746.">
</picture>

*Figure 10. Ten and five solver steps on the same L20X, with 32 to 512 English Seed-TTS prompts per concurrency level. Each configuration completed 992 measured requests. [Solver sweep and speech-quality results](https://github.com/vllm-project/vllm-omni/pull/9872)*

### Running the three stages on one GPU

The v0.34 CUDA profile allows up to **16 frames per Talker step**. Batches that mix prefill and decode still use one frame per step. Two Code2Wav replicas share the GPU and run flow matching in FP16. The runtime also batches reference-audio preparation.

Both runs of the turn-based English Seed-TTS benchmark used one L20X and 25-frame Code2Wav chunks. At 32 concurrent requests, the updated runtime and deployment profile reduced mean RTF from **0.655 to 0.323** and p95 time to first audio from **2,253 ms to 790 ms**. [Serving profile and benchmark](https://github.com/vllm-project/vllm-omni/pull/10331)

#### Listening and responding in a live session

On November 20, Omni-DuplexEval replayed recorded video and audio through native duplex sessions, with up to eight sessions at once. MiniCPM ran on one H100 and the evaluation judge used a second GPU. All **66 sessions** completed, with **110 timed responses across 50 sessions**.

From the last audio append before `response.created`, the client received the first audio packet in **579 ms on average** and **896 ms at p99**. Mean response RTF was **0.929**. For **30 of the 110 responses**, the time from that same append to the final packet exceeded the duration of the audio received (RTF > 1). [Timing definitions](https://github.com/vllm-project/vllm-omni/blob/dee0da70d548420436ffea43ab53b65ee142b3e5/docs/cli/bench/serve.md)

## Try MiniCPM-o 4.5 and Qwen3-Omni

Install vLLM-Omni from the [v0.34.0 checkout](https://github.com/vllm-project/vllm-omni/tree/06a28821a7f72bdb436c3df656b10f67fded0846) using the [installation guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/getting_started/installation/README.md), then run the commands below from that checkout. Run one backend at a time.

Both quickstarts use the [realtime web client](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md). Browser microphone and camera access require localhost or HTTPS.

### MiniCPM-o 4.5: native audio-video interaction

The profile below runs all three stages on a single NVIDIA H100 80 GB.

`step-audio2` and `stepaudio2-minicpmo` both install the `stepaudio2` Python module. For v0.34.0, install only the package pinned below in the serving environment.

```bash
pip install step-audio2==1.0.0
```

Start the backend:

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml \
  --port 8099
```

Once the backend is ready, start the web client in another terminal:

```bash
curl --fail http://127.0.0.1:8099/health
python -m examples.online_serving.realtime_web --profile minicpm-native \
  --backend ws://127.0.0.1:8099 --port 7862
```

Open `http://localhost:7862`, start a session, and enable **Camera**. Ask about an object, then point to another while the assistant is speaking. Audio and video keep arriving, and the model decides whether to continue speaking or listen. The serving guide lists [alternative GPU layouts](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/minicpmo/README.md?plain=1#L36-L41) and explains how to [choose a reference voice](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/minicpmo/README.md#shared-realtime-ui-implementation).

### Qwen3-Omni: automatic turns with Server VAD

This profile uses two GPUs: Thinker on GPU 0, Talker and Code2Wav on GPU 1. Plan for two 80 GB GPUs, such as H100s.

On the backend host, install ONNX Runtime and download the Silero v6.2 file that v0.34.0 checks by SHA-256.

```bash
python -m pip install onnxruntime
hf download istupakov/silero-vad-onnx silero_vad.onnx \
  --revision 8b14476858ef240c50b3884bb38cc67290c1cc70 \
  --local-dir ./silero
```

Save the overlay below as `qwen3_vad.yaml`, using absolute paths for both files. v0.34.0 rejects the V1 profile in the [upstream setup guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md?plain=1#L138-L153), so use `qwen3_omni_duplex_mrv2.yaml` as the base.

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex_mrv2.yaml
duplex_session:
  server_vad_model_path: /path/to/silero/silero_vad.onnx
  model_custom_options:
    history_policy: recent
```

`recent` trims older turns without summarizing them. The default `full_history` can exceed this profile’s four-audio-input limit on the fifth spoken turn. [NVIDIA MPS](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#experimental-mps-deployment) is optional and off by default.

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

Open `http://localhost:7863`. Enable **Camera** if you want to include video. Ask a question, pause for the answer, then speak again while you can still hear it. The browser clears queued audio on `input_audio_buffer.speech_started`, and the server cancels any generation still in progress. After you pause, Qwen starts a new response using your correction. With this profile, a partially played assistant reply contributes no transcript text to the next prompt. [Interrupted-reply history](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#optional-history-calibration-for-interrupted-qwen3-omni-replies)

## Back to the camera conversation

Try the same correction with MiniCPM and Qwen3-Omni. When you say “the bird on the left,” MiniCPM hears you as it speaks and can change its explanation or pause to listen. With Qwen3-Omni and Server VAD, your voice cuts off playback. After you pause, Qwen receives your clarification and the latest camera frame together in its next request.

## What’s next

Next, we’re extending context compression to native duplex models, preserving tool results during compression, and improving conversation history after interruptions. We’re also extending speculative decoding across duplex models and improving prefix-cache reuse across GPU and host memory. Long-context and multi-speaker benchmarks will track what models remember, when they respond, and how performance holds up as more sessions run concurrently.

## References

- [Full-Duplex Serving Roadmap and PR Status — RFC #6494](https://github.com/vllm-project/vllm-omni/issues/6494): the roadmap and development history behind the duplex serving work.
- [Design of Unified Full-duplex Framework — RFC #7181](https://github.com/vllm-project/vllm-omni/issues/7181): the motivation for separating communication, session coordination, and model execution.
- [Full-duplex framework design](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md): session ownership, command ordering, cancellation, and stage coordination in the implementation discussed here.
- [Realtime and Duplex API guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md): endpoints, messages, model capabilities, playback feedback, and session recovery.
- [Haru pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/haru/pipeline.py) and [serving recipe](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/recipes/higurashi-ai/Haru-4B-H200.md): single-stage audio generation, frame buffering, and per-conversation state.
- [MiniCPM-o 4.5 pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) and [execution and performance design](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/minicpm_o45_mrv2_performance.md): model stages, retained state, and implementation-specific optimization.
- [AURA v1 integration](https://github.com/vllm-project/vllm-omni/pull/7633), [AURA v2 integration](https://github.com/vllm-project/vllm-omni/pull/10552), and [AURA v2 serving recipe](https://github.com/vllm-project/vllm-omni/blob/4a11d2ad952be4e8fded10ae2449cb17b2bd524d/recipes/AURA/AURA_v2-H200.md).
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
