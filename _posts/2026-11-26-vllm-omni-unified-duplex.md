---
layout: post
title: "Full-Duplex Conversations with vLLM-Omni"
author: "natureofnature, Sy0307, amy-why-3459, chickeyton, linyueqian, psv666, NumberWan"
summary: "How vLLM-Omni serves live voice and video conversations, handles interruptions, and speeds up audio encoding and speech generation for MiniCPM-o 4.5."
image: /assets/figures/2026-10-12-vllm-omni-unified-duplex/unified-duplex-architecture.png
social_image: /assets/figures/2026-10-12-vllm-omni-unified-duplex/unified-duplex-architecture.png
read_time_minutes: 18
tags:
  - vllm-omni
  - multimodal
  - realtime
---

Imagine asking a voice assistant to explain what it sees through your camera. A plane and a bird are both in view. “What’s that up there?” you ask. The assistant starts describing the plane. Halfway through its answer, you say, “I meant the bird on the left. Is that a hawk?”

In a half-duplex voice interaction, you and the assistant take turns speaking. A full-duplex connection lets your correction reach the server while the answer about the plane is still playing. In vLLM-Omni, a turn-based model like Qwen3-Omni uses that correction in its next response. A native duplex model like MiniCPM-o 4.5 can process it mid-answer and switch to the bird or pause to listen.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/interaction.html" title="A camera correction in Chat Completions, turn-based execution, and native duplex" scrolling="no" style="display: block; width: 100%; height: 650px; border: 0; overflow: hidden;"></iframe>

*Figure 1. Chat Completions receives the correction in a second request. The two duplex timelines show how Qwen3-Omni and MiniCPM handle the same correction mid-answer. [Open the comparison](/assets/interactive_pages/vllm-omni-duplex/interaction.html).*

## TL;DR

- With MiniCPM-o 4.5, you can keep talking and pointing the camera while the assistant answers. The model decides whether to continue speaking or listen.
- Native duplex models incorporate new input into ongoing computation. Turn-based models build each response from committed input and history. In the Qwen3-Omni quickstart, the web client stops playback when Server VAD detects that you’re speaking again.
- Try both execution modes with the [MiniCPM-o 4.5 and Qwen3-Omni quickstarts](#try-minicpm-o-45-and-qwen3-omni), using the same web client.

**In this post:** [Interaction modes](#from-streaming-replies-to-continuous-interaction) · [Architecture](#session-runtime-architecture) · [Interruptions](#when-the-user-speaks-during-a-reply) · [Model paths](#model-specific-execution-and-retained-state) · [Pipeline performance](#optimizing-the-live-audio-path) · [Quickstart](#try-minicpm-o-45-and-qwen3-omni) · [What’s next](#whats-next)

## From streaming replies to continuous interaction

With **Chat Completions**, each `POST /v1/chat/completions` request fixes the input for that reply. Setting `stream: true` lets you hear that reply as it is generated. To tell the model which object you meant, the client can send a second request while the first reply is still playing. That request carries the new frame, your correction, and any earlier messages the model needs.

A **duplex session** keeps both directions open on one WebSocket. While audio comes back from the server, the client keeps sending camera frames and microphone audio.

**Turn-based execution.** When Server VAD detects your voice, the Qwen3-Omni web client stops playing the answer about the plane. After you pause, the server commits your turn and starts a new inference request with your correction and the conversation history. The client stays in the same session throughout.

**Native duplex.** MiniCPM-o 4.5 processes the new camera frame and your voice while it is still generating speech. Haru, Nemotron VoiceChat, and PersonaPlex also process incoming audio while generating their own.

<iframe id="interfaces-and-model-support" class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/interfaces.html" title="Interfaces, interaction modes and model execution: request-response and duplex session paths" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 1000px; border: 0; overflow: hidden;"></iframe>

*Figure 2. Interfaces, interaction modes, and model execution are separate layers. Select a branch to highlight its model profiles. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/interfaces.html).*

Clients connect over WebSocket through `/v1/realtime?duplex=1` or its `/v1/duplex` alias. The duplex protocol builds on OpenAI Realtime event names and adds video input, session recovery, and playback reporting. Each model advertises its available operations in [`session.capabilities`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md).

## Session runtime architecture

The API Server forwards incoming camera frames and microphone audio to the session runtime, which orders them alongside model outputs.

MiniCPM, AURA, and Qwen3-Omni divide generation into serving stages. The **Thinker** interprets the input and generates the response content. The **Talker** generates speech tokens, and **Code2Wav** decodes them into PCM audio samples. AURA v2 runs Qwen3-ASR before the Thinker. Haru combines its backbone, audio head, and codec in one serving stage.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/architecture.html" title="Inside a live duplex session: communication, session coordination, and model execution" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 960px; border: 0; overflow: hidden;"></iframe>

*Figure 3. Follow the input and output paths, or select a component to see what it does. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/architecture.html).*

| Component | Responsibility |
|---|---|
| **API Server** | Read and validate WebSocket messages, translate them into commands, render outgoing events, and manage connection attachment and replay information. |
| **EngineClient** | Expose session handles to the application, coordinate open/close/resume operations, submit commands, and deliver each session's events to its consumer. |
| **[Duplex Orchestrator](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md#architecture)** | Admit sessions, order session work, coordinate responses and playback state, and submit model work through the stage machinery. |
| **Model plugin** | Prepare model inputs, declare capabilities, and interpret model outputs, such as MiniCPM’s `LISTEN` / `SPEAK` decisions. |
| **Model stages** | Encode inputs, run generation, retain model computation state where supported, and produce text, codec tokens, or PCM audio. |

The API and orchestrator share a frontend process, with the orchestrator on its own thread and event loop. Stage engines and GPU workers run in separate processes. [Replica placement](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#duplex-replica-placement) can assign a session to stages on other hosts. With `replica_policy: least_sessions`, the manager reserves a replica group when the session opens. That assignment lasts for the session’s lifetime. Replica failure requires a new session.

Each session also has a bounded output buffer. If a slow client exceeds it, the response fails and the session closes; the client then opens a new session.

## When the user speaks during a reply

When you speak over the assistant, some of its reply may already be queued in the browser. Even if the model falls silent or the server cancels generation, the client still controls whether you hear that audio.

| Mechanism | What changes | Example |
|---|---|---|
| **Model-driven speech** | The model responds to continuing input and determines its subsequent speech or silence. | MiniCPM chooses `LISTEN` or `SPEAK`. Haru generates speech or silence one 133 ms frame at a time. |
| **Local playback stop** | The client stops playing queued audio. Inference can continue unless separately cancelled. | In the vLLM-Omni web client’s `aura-ptt` profile, pressing the talk button stops local playback. |
| **Server cancellation** | The runtime cancels any generation still in progress. | With Qwen3-Omni, Server VAD cancels the active response when the user starts speaking. |

In the MiniCPM web client, [`response.listen` updates the listening state without clearing the playback queue](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/app/static/app.js#L746-L750), so previously buffered audio can continue playing. Stopping that audio requires a separate client playback action.

**Server VAD** uses [Silero](https://github.com/snakers4/silero-vad) to detect speech. The session buffers the audio and commits the turn once silence lasts for the configured interval. A speaker who pauses to think can reach that threshold mid-sentence.

**[Semantic VAD](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md#semantic-vad-silero--smart-turn)** uses [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) at those pauses. The classifier scores up to the last eight seconds of audio from the current turn. If it predicts that the speaker has finished, the session commits the turn. Otherwise the session keeps buffering until a later completion prediction or the silence timeout.

In the duplex runtime, both Server VAD and Semantic VAD require `interrupt_response=true`. `create_response` controls whether a detector-triggered commit also starts a response. Semantic VAD is available for turn-based sessions; native auto-responding sessions reject `semantic_vad`.

Session resume differs by model. MiniCPM-o 4.5, AURA, Qwen3-Omni, JoyAI, and Nemotron VoiceChat can reattach a client while the original session is alive and its events remain available for replay. Haru and PersonaPlex require a new session after disconnect. If the engine or frontend restarts, the client opens a new session. The [session capabilities](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md) describe these model-specific limits.

### Shared tool-call lifecycle

Adapters with tool support send a call to the client, which executes it and returns a `function_call_output`. Input can continue while the tool runs. The runtime matches results to calls and rejects duplicate or late results. Applications can use [`DuplexToolRunner`](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/clients/tool_calls.py) to dispatch registered functions.

Clients can cancel a pending call with `function_call.cancel`. Qwen receives cancellation and timeout notices as tool messages in a later prompt. The [tool-call protocol](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#tool-calls-results-deadlines-and-cancellation) specifies delivery and retry rules for each model.

## Model-specific execution and retained state

MiniCPM-o 4.5, Haru, Nemotron VoiceChat, PersonaPlex, AURA v2, and Qwen3-Omni arrange their encoders, language models, and audio generation differently. Figure 4 shows the modules in each serving stage and the state carried into the next input.

<iframe class="vllm-embed" src="/assets/interactive_pages/vllm-omni-duplex/models.html" title="Speech execution and state: compare MiniCPM-o 4.5, Haru, Nemotron VoiceChat, PersonaPlex, AURA v2, and Qwen3-Omni" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 1000px; border: 0; overflow: hidden;"></iframe>

*Figure 4. Switch models and step through their encoders, autoregressive modules, waveform decoders, and retained state. Brackets group neural modules into serving stages. [Open the interactive diagram](/assets/interactive_pages/vllm-omni-duplex/models.html).*

### MiniCPM-o 4.5: the model decides when to speak

MiniCPM makes its own `LISTEN` / `SPEAK` decisions as audio and video arrive. Its Thinker combines input encoding with language-model computation at a one-second input cadence (`chunk_period_ms=1000`). A standalone `LISTEN` keeps the session listening. `SPEAK` passes text and model features to the Talker for speech generation.

MiniCPM reuses language-model and audio-encoder state across input chunks. In long conversations, the Thinker’s language model uses a sliding window (`basic` by default). When the window fills, it can free whole blocks of older KV entries and update the rotary position encoding of the retained keys in place. This lets it reuse the retained context on the next chunk without running prefill over it again. [Three-stage pipeline](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) · [Session window setting](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md?plain=1#L648-L659) · [KV window implementation](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/minicpmo_4_5/duplex/window_kv.py#L8-L28)

### Haru: audio generation inside one stage

Haru generates audio inside the language-model loop. Haru-4B uses a dense Qwen3.5 backbone, and Haru-122B-A10B uses a mixture-of-experts backbone. Both run the backbone, a MeanFlow audio head, and a VibeVoice codec in [one serving stage](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/haru/pipeline.py), and each generated audio latent feeds the next frame.

Haru processes 24 kHz audio in 3,200-sample frames, about 133 ms each, retaining one engine request as frames arrive. The server buffers smaller packets into frames. The [Haru-4B serving recipe](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/recipes/higurashi-ai/Haru-4B-H200.md) specifies packet sizing and pacing.

Support for [Haru-122B-A10B-Preview](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview) [merged after v0.34.0](https://github.com/vllm-project/vllm-omni/pull/11685). Its backbone routes each token to 8 of 256 experts. The [NVFP4 profile](https://github.com/vllm-project/vllm-omni/blob/f2fd25ed47e3fff321b753a221d4f2cf4ba28965/vllm_omni/deploy/haru_122b_nvfp4.yaml) runs the [NVFP4 checkpoint](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-NVFP4) on one 96 GB Blackwell GPU. The [BF16 profile](https://github.com/vllm-project/vllm-omni/blob/f2fd25ed47e3fff321b753a221d4f2cf4ba28965/vllm_omni/deploy/haru_122b.yaml) splits the model across four GPUs with tensor parallelism.

### Nemotron VoiceChat and PersonaPlex

Nemotron VoiceChat processes one 80 ms microphone frame at a time. Its Thinker carries state across frames, while the Talker and codec generate audio for playback. Its experimental duplex profile in v0.34.0 supports tool calls.

PersonaPlex takes a voice prompt and a text description of its role. It listens and speaks in 80 ms steps, using the Mimi codec to encode incoming audio and decode its speech. Its duplex support on Model Runner V2 arrived after v0.34.0.

### AURA v2 and Qwen3-Omni: each response starts from history

AURA v2 and Qwen3-Omni build each response from the current committed input and retained conversation history.

AURA v2 support [merged after v0.34.0](https://github.com/vllm-project/vllm-omni/pull/10552) and shares the [four-stage pipeline](https://github.com/vllm-project/vllm-omni/blob/4a11d2ad952be4e8fded10ae2449cb17b2bd524d/docs/design/aura_v2_duplex.md) used by AURA v1. The Qwen3.5 Thinker reads the camera frames and session history, plus the ASR transcript when the user speaks. Its first token selects `<|silent|>` to end the turn quietly or `<|respond|>` to generate a reply. For a spoken reply, the Qwen3-TTS Talker converts the completed text to codec tokens, and Code2Wav decodes them into 24 kHz audio. [AURA v2 serving recipe for H200](https://github.com/vllm-project/vllm-omni/blob/4a11d2ad952be4e8fded10ae2449cb17b2bd524d/recipes/AURA/AURA_v2-H200.md)

[Qwen3-Omni](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/model_executor/models/qwen3_omni/duplex/plugin.py) feeds audio-encoder features and visual features directly into its Thinker. Its default `full_history` policy keeps the original messages and media. A request that exceeds the deployed context or media limits returns `input_capacity_exceeded`; the adapter does not silently drop old turns.

### JoyAI: memory of what the model has seen

JoyAI uses turn-based execution and carries visual memory into later observations. Background requests to its vision-language model summarize older frame chunks and consolidate them into longer-term memory. Conversation text can also be summarized during idle time. Each request combines the current observation, recent conversation, and available memory, within the limits set by the [JoyAI memory policy](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md#joyai-visual-and-conversation-memory).

JoyAI accepts text and video, with an ASR stage in its audio-enabled pipeline. The [duplex profile](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/deploy/joyai_vl_interaction_duplex.yaml) streams output between the vision-language model, speech-token generation, and waveform decoding. Its `delegate` function lets an application handle a question outside the model and return the result with a later observation.

### Context selection and background summaries

Qwen also offers [two experimental history policies](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md#experimental-qwen-history-policy) alongside `full_history` and `recent`. `bounded_recent` selects complete recent turns within a context and media budget. `incremental` combines uncompressed turns with summaries, folding older text and audio into bounded text memory and images into visual memory. Both experimental policies reject tool calls.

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
    <figcaption style="margin-top: 0.45rem;">MiniCPM keeps listening and watching while it speaks. The user puts a charging case away and asks about it later in the same session. MiniCPM recalls the little pig on the case.</figcaption>
  </figure>
  <figure style="margin: 0; min-width: 0;">
    <strong style="display: block; margin-bottom: 0.45rem;">AURA v2 · Push-to-talk</strong>
    <video id="aura-camera-demo" aria-label="AURA v2 push-to-talk demo. The user circles a vending machine and then a wet-floor sign, asking about each. Mandarin audio with English subtitles." controls playsinline preload="none" width="960" height="620" style="display: block; width: 100%; height: auto;" poster="/assets/figures/2026-10-12-vllm-omni-unified-duplex/aura-v2-circle-to-ask.jpg">
      <source src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/aura-v2-circle-to-ask.mp4" type="video/mp4">
      <a href="/assets/figures/2026-10-12-vllm-omni-unified-duplex/aura-v2-circle-to-ask.mp4">Watch the AURA v2 push-to-talk demo</a>
    </video>
    <figcaption style="margin-top: 0.45rem;">The user circles a vending machine and holds the talk button to ask, “What’s this?” Then they circle a sign on the floor and ask, “What about this one?” AURA v2 reads the wet-floor warning aloud.</figcaption>
  </figure>
</div>

## Optimizing MiniCPM from live input to speech
{: #optimizing-the-live-audio-path}

To measure MiniCPM-o 4.5’s speech pipeline independently of the pauses in a live conversation, we run the [English Seed-TTS workload](https://github.com/vllm-project/vllm-omni/blob/dee0da70d548420436ffea43ab53b65ee142b3e5/tests/dfx/perf/tests/test_minicpmo_4_5.json#L27-L50) over Chat Completions. Each request supplies the text and a reference recording up front and runs through the same Thinker, Talker, and Code2Wav stages used in duplex sessions. For chat requests, the v0.34 CUDA Thinker can use n-gram speculation to draft [up to seven text tokens](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/deploy/minicpmo_4_5.yaml#L201-L208). A batch containing a native duplex request [drops its drafts](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/minicpm_o45_mrv2_performance.md#thinker-speculative-decoding) before the scheduler counts the tokens.

On one H100, mean audio real-time factor (RTF) fell **from 0.341 to 0.065 with one request at a time** and **from 1.540 to 0.150 with eight concurrent requests** over the period shown in Figure 5. RTF divides the time from request submission to the last audio packet by the duration of the generated speech. With eight concurrent Seed-TTS requests, mean time to first audio was 4.14 seconds at the start of the series and 324 ms at the end. From November 12, the client timed only packets carrying audio. On the same stream, excluding empty packets at the start can raise the measured first-audio time, while excluding them at the end can lower the measured RTF. [Client timing code](https://github.com/vllm-project/vllm-omni/blob/e7c72b87a761ab7786bfb3a4f4af1531d604bf8e/vllm_omni/benchmarks/patch/patch.py#L2253-L2257)

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-seed-tts-h100-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-seed-tts-h100.png" width="100%" alt="Mean Seed-TTS audio RTF on one H100 from September 1 to November 20, on a shared log scale. The eight-request curve falls from 1.540 to 0.150, over a period that includes Code2Wav TF32 and fused DiT becoming defaults on October 6–7, cross-voice batching, and a five-step solver. The single-request curve falls from 0.341 to 0.065, with its sharpest drop on November 6, when the Talker used up to eight frames per step.">
</picture>

*Figure 5. Nightly H100 Seed-TTS measurements from September 1 to November 20, with 32 prompts at concurrency 1 and 128 at concurrency 8. Lines bridge gaps on September 16–17 and November 18–19. Labels mark when optimizations reached the measured builds. The October 6 H100 build used TF32 by default in Code2Wav. From October 7 onward, the builds also enabled fused DiT by default. Vertical guides compare the two concurrency levels at the cross-voice batching and multi-frame Talker milestones.*

At the cross-voice batching milestone, eight-request RTF was 21% lower than in the preceding measurement, while single-request RTF stayed near 0.15. At the early multi-frame Talker milestone, the two curves moved in opposite directions. Single-request RTF fell from 0.144 to 0.090 while eight-request RTF rose from 0.237 to 0.248. The H100 configuration included a [CUDA Talker that could generate up to eight frames per step](https://github.com/vllm-project/vllm-omni/pull/9733). Figure 7 isolates the effect of eight-frame steps in a separate L20X experiment with Model Runner V2.

Figure 6 shows how paged KV caching and CUDA Graph replay speed up the Thinker’s streaming audio encoder. Figures 7–10 examine four of Figure 5’s eight milestones along the speech output path, from multi-frame Talker decoding to waveform generation. The experiments span H100, H800, and L20X GPUs, with hardware and workload held fixed within each comparison.

### The Thinker reads incoming speech and video

The v0.34 H200 duplex profile enables incremental feature extraction before audio reaches the GPU. As each microphone chunk arrives, the CPU reuses power spectra for overlapping frames and computes spectra for new audio and frames at the window edges. [H200 duplex profile](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/deploy/minicpmo_4_5_duplex_h200.yaml#L22-L27)

On the GPU, the audio encoder keeps each session’s attention history in a paged KV cache and batches incoming chunks from several sessions. On one H100, paged KV storage and CUDA Graph replay together reduced the time to encode eight chunks from **11.88 ms to 3.69 ms**. The standard SigLIP vision encoder can also replay graphs for matching image shapes. The H200 duplex profile enables a packed vision path. In a separate test of that path, graph replay cut the time to encode one image with 1,024 tokens from **8.34 ms to 2.52 ms**.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-thinker-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-thinker-ab.png" width="100%" alt="On one H100 with 201 frames of history per stream, encoding eight audio chunks takes 11.88 ms in eager execution and 3.69 ms with paged KV storage and CUDA Graphs. At sixteen chunks the same times are 17.13 and 5.35 ms.">
</picture>

*Figure 6. Thinker audio-encoder time on one H100. Each stream contributes one new chunk, with 201 frames of audio history. [Audio and vision encoder benchmarks](https://github.com/vllm-project/vllm-omni/pull/8430)*

After encoding, the Thinker can choose to keep listening or start a reply. Its native duplex sampler selects tokens on the GPU. The CPU updates each session’s token history afterward. With the full set of Stage 0 changes and eight concurrent sessions on one H100, the median time from audio commit to the first audio packet at the client fell from **245.8 ms to 121.2 ms**. [Client first-audio benchmark](https://github.com/vllm-project/vllm-omni/pull/8430)

### The Talker generates several frames per step

The Talker can generate several codec frames before handing control back to the scheduler. In a paired test of **up to eight sequential frames per scheduler step versus one**, the largest gain came with a single request, where mean RTF fell from **0.1125 to 0.0792**. At four concurrent requests it fell 12.8%. At 8, 16, and 32 requests, the single-frame configuration was faster. The largest difference in its favor was 6.0% at concurrency 16.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-talker-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-talker-ab.png" width="100%" alt="With eight codec frames per Talker step, mean RTF relative to single-frame decode changes by minus 29.6%, minus 12.8%, plus 1.5%, plus 6.0%, and plus 2.5% at 1, 4, 8, 16, and 32 concurrent requests.">
</picture>

*Figure 7. Change in mean audio RTF relative to single-frame decode. Below zero favors eight frames per step. Both runs used Model Runner V2 and CUDA MPS on the same L20X with the same turn-based serving profile (`d5ac14675`). [Paired Talker benchmark](https://github.com/vllm-project/vllm-omni/pull/10288)*

### Code2Wav decodes speech in chunks

For each chunk of speech tokens from the Talker, Code2Wav generates a mel spectrogram. Its model is trained with conditional flow matching (CFM) to predict how the current estimate should change. During inference, an Euler solver applies those updates one step at a time. An early decoder optimization [grouped chunks with similar mel lengths](https://github.com/vllm-project/vllm-omni/pull/7416) so the solver could replay the same CUDA Graph across chunks.

The original solver launched a CUDA Graph for each Euler step. The [whole-solver CUDA Graph](https://github.com/vllm-project/vllm-omni/pull/8007) ran all ten steps for the current chunk or batch in one replay. HiFT then converts the mel spectrogram into audio. When a decoder batch contains a single stream, the decoder can use [pre-captured batch-1 HiFT graphs](https://github.com/vllm-project/vllm-omni/pull/8515) for continuation and final chunks.

On one H100, Code2Wav took **183 ms** to decode a batch of eight 78-token continuation chunks with the optimizations off. The slot pool keeps attention state in preallocated GPU memory. Enabling it alone left decode time essentially unchanged. Fusing operations in the solver’s diffusion transformer (DiT) cut kernel launches and brought the time to **169 ms**. This fusion [became the default on CUDA](https://github.com/vllm-project/vllm-omni/pull/8557). The combined configuration, including fusion, the slot pool, and pre-captured CUDA Graphs, took **157 ms**. With Code2Wav’s [default TensorFloat-32 (TF32) mode](https://github.com/vllm-project/vllm-omni/blob/79562e97ad8e08a3f9d9480ed99cc9abee69b98a/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_code2wav.py#L53-L73) enabled for dense projections and tiled attention, the same batch took **73 ms**, about **60% less GPU time** than the baseline.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-decoder-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-decoder-ab.png" width="100%" alt="For a batch of eight continuation chunks on one H100, DiT fusion alone cuts GPU decode time by 7.5% from baseline. The combined optimizations cut it by 13.9%, or 60.3% with TF32.">
</picture>

*Figure 8. Median GPU time to decode a batch of continuation chunks, measured over five repetitions after three warmups. At each batch size, zero is the baseline with the optimizations switched off. A value of −60% means the GPU finishes the batch in 40% of the baseline time. [Decoder benchmark](https://github.com/vllm-project/vllm-omni/pull/8443)*

#### Batching requests with different voices

The CUDA decoder used to group continuation chunks by reference voice. Its whole-solver CUDA Graph now accepts chunks with different voice references and different lengths of attention history in one batch. Each request keeps its own voice conditioning and history. With one request on an H800, mean RTF barely moved (0.128 to 0.127). At **eight concurrent requests**, it fell **from 0.569 to 0.422** even as median time to first audio rose from 1.03 to 1.08 seconds.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-voice-batching-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-voice-batching-ab.png" width="100%" alt="On one H800, cross-voice batching barely changes single-request RTF. At eight concurrent requests, mean RTF falls from 0.569 to 0.422.">
</picture>

*Figure 9. Mean audio RTF on one H800, averaged over five streaming runs per point. Generated audio duration, the denominator in RTF, rose 4.7% at concurrency 8 and fell 6.3% at concurrency 4 and 6.5% at 16. [Paired benchmark](https://github.com/vllm-project/vllm-omni/pull/9159)*

#### Five solver steps per chunk

The default profile cuts the number of Euler steps per chunk from ten to five. At eight concurrent Seed-TTS requests on one L20X, mean audio RTF fell **from 0.2746 to 0.2008**. In a separate quality check on 1,088 utterances, word error rate was **2.32%** with ten steps and **2.22%** with five. Both settings generated 4.48 seconds of audio per request on average in that check.

<picture>
  <source media="(max-width: 580px)" srcset="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-solver-ab-mobile.png">
  <img src="/assets/figures/2026-10-12-vllm-omni-unified-duplex/minicpm-solver-ab.png" width="100%" alt="Five solver steps produce lower mean audio RTF than ten steps at every tested concurrency. At eight concurrent requests the two results are 0.2008 and 0.2746.">
</picture>

*Figure 10. Ten and five solver steps on the same L20X, with 32 to 512 English Seed-TTS prompts per concurrency level. [Solver sweep and speech-quality results](https://github.com/vllm-project/vllm-omni/pull/9872)*

### Running the three stages on one GPU

The v0.34 CUDA profile allows up to **16 frames per Talker step**. Batches that mix prefill and decode still use one frame per step. Two Code2Wav replicas share the GPU and run flow matching in FP16. The runtime also batches reference-audio preparation.

The turn-based English Seed-TTS benchmark tested the 16-frame Talker setting only as part of the full serving profile. Both runs used one L20X and 25-frame Code2Wav chunks. At 32 concurrent requests, mean RTF fell from **0.655 to 0.323** and p95 time to first audio fell from **2,253 ms to 790 ms**. [Serving profile and benchmark](https://github.com/vllm-project/vllm-omni/pull/10331)

## Try MiniCPM-o 4.5 and Qwen3-Omni

Install vLLM-Omni from the [v0.34.0 checkout](https://github.com/vllm-project/vllm-omni/tree/06a28821a7f72bdb436c3df656b10f67fded0846) using the [installation guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/getting_started/installation/README.md), then run the commands below from that checkout. Run one backend at a time.

Both quickstarts use the [realtime web client](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/examples/online_serving/realtime_web/README.md). Browser microphone and camera access require localhost or HTTPS.

### MiniCPM-o 4.5: native audio-video interaction

This profile runs all three stages on one 80 GB NVIDIA H100. On CUDA, it enables [NVIDIA MPS](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/configuration/stage_configs.md#experimental-mps-deployment) so kernels from different stages can run concurrently on the GPU. If the MPS daemon is unavailable, the server can still start.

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

Open `http://localhost:7862`, start a session, and enable **Camera**. Ask about one object. While MiniCPM is answering, point to a second object and say which one you mean. Listen for a change in its description or a pause for you to continue. The serving guide lists [alternative GPU layouts](https://github.com/vllm-project/vllm-omni/blob/21f420241e39a9497daef941172bc989a2d6d035/examples/online_serving/minicpmo/README.md?plain=1#L38-L43) and explains how to [choose a reference voice](https://github.com/vllm-project/vllm-omni/blob/21f420241e39a9497daef941172bc989a2d6d035/examples/online_serving/minicpmo/README.md#shared-realtime-ui-implementation).

### Qwen3-Omni: automatic turns with Server VAD

Use two 80 GB GPUs, such as H100s. The Thinker runs on GPU 0. The Talker and Code2Wav share GPU 1. MPS is recommended for these two stages and is off by default in this profile. Without an MPS server, the backend may warn at startup and continue.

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

`recent` trims older turns without summarizing them. The default `full_history` can exceed this profile’s four-audio-input limit on the fifth spoken turn.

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

## What’s next

We’re extending context compression to native duplex models, preserving tool results during compression, and improving conversation history after interruptions. We’re also extending speculative decoding across duplex models and improving prefix-cache reuse across GPU and host memory. Long-context tests will check whether a model recalls details from earlier turns after compression. Multi-speaker tests will measure response timing as speakers take turns and more sessions run concurrently. A planned VAD option for AURA’s web client would submit each spoken turn after a pause, making the talk button optional.

## Acknowledgements

We thank StormMelody, Gaohan123, and hsliuustc0106 for their work on the first duplex runtime and MiniCPM-o demo. NickCao generalized the turn-based Realtime handler, and LHXuuu added Server VAD. ZhengWG added incremental prefill for live video, and QianCyrus implemented session placement across replicas. NolenLiang bounded each session’s output buffer and handled timeouts and cancellation for pending tool calls.

tc-mb brought MiniCPM-o 4.5 to vLLM-Omni, and forty-thousand-wasps connected Qwen3-Omni to the duplex Realtime API. yuekaizhang ported Nemotron VoiceChat for offline inference and later optimized its live audio path. sphinxkkkbc ported the PersonaPlex Talker to Model Runner V2. For JoyAI, wuli666 enabled streaming speech output and kunkunblueberry added tool delegation.

Thanks also to R2-Y for adding accuracy and performance tests for MiniCPM-o 4.5. BeatSeat optimized its sliding KV window, input encoders, and audio decoder. y-null brought multi-frame Talker decoding to CUDA.

## References

- [Full-duplex serving roadmap (RFC #6494)](https://github.com/vllm-project/vllm-omni/issues/6494)
- [Unified full-duplex framework proposal (RFC #7181)](https://github.com/vllm-project/vllm-omni/issues/7181)
- [Duplex session runtime design](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/fullduplex.md)
- [Realtime and Duplex API guide](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/serving/realtime_duplex_api.md)
- [MiniCPM-o 4.5 execution and performance design](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/design/minicpm_o45_mrv2_performance.md)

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
