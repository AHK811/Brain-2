# Brain-2 Multimodal Architecture and Training Research Plan

**Research snapshot:** 25 December 2026  
**Status:** architecture rationale and staged implementation plan. The original baseline audit below is historical; current code status and verification are summarized in the repository README. No trained multimodal weights or validated multimodal capabilities are claimed by this document.  
**Repository:** `AHK811/Brain-LAB-`

## Executive decision

Build Brain-2 as a **shared text-and-reasoning backbone with modality-specific input encoders and lightweight learned adapters**. Do not try to train one giant end-to-end vision/audio/text model from scratch on a single Colab T4.

The proposed first multimodal system is:

- **Text:** the existing Brain-2 language model and tokenizer.
- **Vision input:** a frozen, compact SigLIP 2 image encoder followed by a visual token resampler and projector into Brain-2's 1,024-dimensional hidden space.
- **Speech input:** a frozen multilingual Whisper-Tiny encoder/ASR path with an audio resampler/projector. Begin with speech understanding, not arbitrary environmental-audio understanding.
- **Voice output:** initially a separately loaded TTS component. Later, if the project obtains materially more compute and high-quality speech data, train a Brain Talker that predicts codec tokens and a codec decoder produces waveform chunks.
- **Thinking option:** a controllable reasoning policy over the same backbone, with fast/direct, brief-think, deep-think, and eventually auto-selected effort. Do not create an untrained “reasoning head” and assume that it produces reasoning.

This is a modular, staged design. It gives Brain-2 a single chat interface and shared language core while allowing modality-specific components to be trained and benchmarked independently.

---

## 1. CI failure: exact root cause

The GitHub commits were successfully pushed to `main`; the failure was in the subsequent GitHub Actions `verify` workflow.

The latest workflow for commit `af91854ab08dc09a414482a6b9e6aa46afd4373d` completed with failure at **`cargo fmt --all -- --check`**. The log identifies six files:

1. `rust/crates/infer-cpu/src/attention.rs` — one extra blank line at end of file.
2. `rust/crates/infer-cpu/src/model.rs` — one extra blank line at end of file.
3. `rust/crates/infer-gpu/src/bin/brainlab-gpu.rs` — a duplicate blank line between imports and the first declaration.
4. `rust/crates/infer-gpu/src/lib.rs` — same duplicate blank line after imports.
5. `rust/crates/infer-gpu/tests/parity.rs` — same duplicate blank line after imports.
6. `rust/crates/tokenizer/src/vocab.rs` — same duplicate blank line after imports.

This is confirmed by the Git history: commit `4d0ffee64d`, titled “Format Rust accelerator and normalize existing Rust files”, had already formatted these files. Later commits titled “Initial Commit” re-added the six files with the extra blank lines. The later file commits therefore reintroduced the exact formatting that the earlier cleanup had removed.

**Consequence:** because the CI workflow stops at the formatting step, Clippy, Rust tests, and pytest are marked skipped. It is therefore inaccurate to say the model logic itself failed those tests; they were not reached.

**Prevention rule:** run the repository-pinned formatter before every push, then run the entire local verification sequence. CI must remain the final gate. Avoid re-uploading entire Rust source files from stale copies after a formatting-only fix.

---

## 2. Audit of the present Brain-2 implementation

### 2.1 Current language model

The active `spec/model_config.toml` selects `brain2_moe_640m`:

| Property | Existing candidate |
|---|---:|
| Total parameters | 637,699,072 (about 638M) |
| Active parameters per token | about 241.3M |
| Transformer blocks | 16 |
| Hidden width | 1,024 |
| Query / KV heads | 16 / 4 |
| Head dimension | 64 |
| Vocabulary | 32,768 |
| Context | 4,096 |
| MoE | 8 experts, top-2 |
| Expert MLP | SwiGLU, hidden width 1,344 |
| Compute / master precision | FP16 autocast / FP32 |

The base Brain-2 checkpoint remains a **text-token model**: it does not encode raw images or audio itself. The current optional Python path adds `forward_embeddings`, image/audio feature resamplers, and a multimodal wrapper around the unchanged language backbone. Frozen SigLIP 2 and Whisper encoders can precompute media features, but no trained Brain multimodal adapter weights are shipped.

The active attention implementation in `python/brainlab/model/layers.py` already has useful foundations: fused QKV projection, grouped-query attention, RoPE, and PyTorch scaled-dot-product attention. Keep these as the reference until measured ablations prove a better design.

The current MoE implementation dispatches selected token rows through a Python loop over experts and uses per-expert indexing and `index_add_`. This is correct as a reference implementation but a likely optimization target: profile router, gather/scatter, and expert GEMM time separately before replacing it with grouped/batched expert dispatch.

### 2.2 Existing multimodal and reasoning groundwork

- `spec/tokenizer_spec.md` already reserves image boundary tokens, as well as thought and tool/chat control tokens. It does not define an audio-token protocol.
- `python/brainlab/train/objective.py` already supports thought-span weighting.
- `python/brainlab/data/sft.py` currently accepts typed `text` and `thought` assistant content. It does not accept media references or image/audio feature records.
- At the time of the original baseline audit, the model forward path had no `inputs_embeds` or multimodal segment interface. The implementation now has a Python embedding-forward path and projected-media adapters, plus Rust/C++ assembly APIs for already projected hidden-space features.
- The notebook `notebooks/kaggle_train.ipynb` still labels itself Brain-1 and sets `REPO_URL = https://github.com/AHK811/Brain-1.git`. This must be corrected before it can be considered a Brain-2 training entry point.
- The notebook defaults to synthetic data and a char-level fallback when no trained tokenizer is provided. Those are smoke-test settings, not a real Brain-2 training recipe.

### 2.3 Parameter and memory reality

The MoE's 241M active parameters do **not** mean that only 241M parameters need to be stored during training. All eight experts' weights, gradients, optimizer state, and relevant activations still matter. The 638M total-parameter count is a more important starting point for memory budgeting.

Do not add a 90M vision encoder, 39M speech encoder, and 82M TTS model to the training graph simultaneously and expect the T4 to handle full end-to-end training. Use frozen encoders, adapters, staged loading, and a measured memory preflight.

---

## 3. Proposed Brain-2 architecture

### 3.1 Shared multimodal Thinker

Use one shared Transformer to reason over a sequence containing text tokens and projected modality embeddings.

```text
Text prompt ───────────────► Brain tokenizer ─► text embeddings ───┐
                                                                  │
Image ─► SigLIP 2 encoder ─► visual resampler ─► image projector ─┤
                                                                  ├─► shared Brain-2
Speech ─► Whisper encoder ─► audio resampler ─► audio projector ──┘    Thinker / MoE
                                                                         │
                                                   ┌─────────────────────┴────────────┐
                                                   ▼                                  ▼
                                             text logits                      hidden reasoning
                                                   │                                  │
                                                   └──────────────► final answer ◄────┘
                                                                         │
                                                               optional TTS / Talker
                                                                         │
                                                                     waveform
```

The Thinker should accept interleaved text and media segments. The encoders should not independently answer questions; they should provide features to the shared language core so that image/audio information can be combined with text, instructions, and code.

### 3.2 Vision input: compact encoder + token compression

**Recommended first experiment:** Google SigLIP 2 Base, `google/siglip2-base-patch16-512-jax`, or a compatible supported implementation of the same checkpoint.

The public model card identifies the checkpoint as Apache-2.0 and positions SigLIP 2 as a vision encoder for VLMs. The paper reports a family including an 86M-parameter ViT-B variant. This is a reasonable starting scale for an adapter experiment, not evidence that the complete Brain-2 vision system has been trained. See [SigLIP 2 paper](https://arxiv.org/abs/2502.14786) and [checkpoint card](https://huggingface.co/google/siglip2-base-patch16-512-jax).

Proposed path:

1. Decode images into a documented RGB format and preserve original dimensions/aspect ratio.
2. Run a frozen SigLIP 2 Base vision encoder.
3. Compress patch features through a Perceiver-style resampler or learned visual token pooling.
4. Project the compressed features to Brain-2's 1,024-dimensional hidden size.
5. Insert those embeddings into the shared sequence between image boundary markers.
6. Train the projector first; optionally unfreeze the last vision blocks only after the adapter baseline is stable.

Start with a **64–128 visual-token budget per ordinary image** as an experiment. Add a higher-resolution/crop path with a larger token budget for screenshots, diagrams, and document OCR. These are proposed budget values and must be benchmarked against image quality and context consumption.

Why compression matters: SmolVLM's small-model work compared a 93M SigLIP Base encoder with a 400M alternative and selected the smaller encoder because the larger one brought only marginal improvement in their experiments. It also used more aggressive visual token compression and adjusted its data mixture toward document understanding, captioning, charts, and visual reasoning. This is evidence for testing a small encoder plus a good resampler rather than blindly selecting the largest available vision backbone. See [SmolVLM 256M/500M design notes](https://huggingface.co/blog/smolervlm).

**First visual task set:** screenshot understanding, diagrams, document/PDF page questions, chart and table comprehension, OCR-grounded QA, image captioning, and visual instruction following. For Brægn/Brain-2's software focus, screenshots of IDE errors, UI bugs, and architecture diagrams are particularly relevant.

### 3.3 Speech input: speech understanding first

**Recommended baseline:** multilingual Whisper-Tiny (39M parameters) as a frozen ASR/encoder component. The official model card describes Whisper as a multilingual speech recognition/translation model and lists Tiny at 39M parameters. See [OpenAI Whisper model card](https://github.com/openai/whisper/blob/main/model-card.md).

Implement this in two steps:

**Step A — reliable speech-to-text path**
- Convert incoming speech to the exact audio format expected by the selected checkpoint.
- Use Whisper-Tiny to transcribe.
- Pass the transcript, language metadata, and optional timestamps to Brain-2.
- Evaluate transcription independently using WER/CER, including noisy audio and technical vocabulary.

**Step B — direct audio feature input**
- Expose Whisper encoder hidden states.
- Compress the temporal sequence with an audio resampler.
- Project the features into Brain-2's 1,024-dimensional space.
- Insert them as typed audio segments so the language model can answer questions grounded in acoustic input rather than relying only on the transcript.
- Train on transcription, speech translation, spoken instructions, and audio-grounded QA. Keep text transcripts as an auxiliary target.

Start with speech, not all audio. Sound-event understanding, music understanding, speaker diarization, emotion inference, and real-time duplex audio are separate capabilities and require their own datasets and evaluation.

For Pakistani use, evaluate English and Urdu speech separately. A multilingual model's language list does not prove strong Urdu accuracy; measure it. Do not claim an Urdu capability based only on the word “multilingual”.

### 3.4 Voice output: separate the renderer from the Thinker

Voice output is a separate problem from speech recognition. A model that transcribes audio does not thereby know how to generate natural speech.

**Phase 1 — use a separate TTS renderer.** Kokoro-82M is a possible English voice-output prototype: its public model card lists 82M parameters and Apache-2.0 weights, and gives a Colab usage example. Its supported languages and voices must be checked before selecting it for any language beyond the verified checkpoint. See [Kokoro-82M model card](https://huggingface.co/hexgrad/Kokoro-82M).

This enables a functional text-and-voice product without training a Brain speech decoder at the same time as the language model.

**Phase 2 — native Brain Talker.** If Brain-2 later has additional compute and licensed speech data, add a separate autoregressive Talker conditioned on the Thinker's output. The Talker predicts discrete neural audio-codec tokens; a codec decoder converts those tokens into waveform chunks. Qwen3-Omni demonstrates the Thinker → Talker → waveform-decoder pattern. Moshi/Mimi is another reference for streaming speech tokens and a neural audio codec. These are architecture references, not training targets for a T4: Moshi's published temporal Transformer is 7B parameters and its documented PyTorch path requires substantially more GPU memory than a T4. See [Qwen3-Omni report](https://arxiv.org/abs/2509.17765) and [Moshi repository](https://github.com/kyutai-labs/moshi).

Do not attempt full-duplex audio generation in the first Brain-2 multimodal release.

### 3.5 Head and attention engineering

Keep the current GQA baseline—16 query heads, 4 KV heads, 64 dimensions per head—until an ablation proves otherwise. The repository already includes a 32-query/8-KV/32-dimension experiment; use it as the controlled alternative.

For each configuration measure:

- Validation loss and task-level accuracy, not just throughput.
- Per-head attention entropy, contribution/ablation sensitivity, and attention output norms.
- KV-cache bytes, prompt-prefill latency, and decode tokens/second at multiple context lengths.
- Peak VRAM and training-step time.
- Numerical parity against the PyTorch reference.

Optimization order:

1. Verify the scaled-dot-product attention backend actually selected on the T4.
2. Profile attention separately from projections, routing, and expert GEMMs.
3. Optimize MoE dispatch with grouped/batched expert GEMMs and fewer small kernel launches.
4. Fuse the operations that profiling shows are bottlenecks.
5. Preserve deterministic top-k tie-breaking and parity tests.

Do not add more heads just to increase the count. Head count, head dimension, KV grouping, and model width are coupled design choices. A head is useful only if it improves the capability/quality/latency trade-off.

---

## 4. Thinking option: one model, controllable reasoning effort

Do not create a separate reasoning head as a cosmetic feature. Add an explicit **reasoning-effort control** to the prompt/template and generation runtime.

Proposed user-facing modes:

| Mode | Intended behavior | Initial generation policy |
|---|---|---|
| Fast | Direct answer, no deliberate reasoning trace | No explicit think span; low output budget |
| Think | Work through non-trivial tasks before answering | Short bounded internal reasoning budget |
| Deep Think | More deliberate multi-step analysis and verification | Larger bounded budget; optionally run tools/tests |
| Auto | Select effort based on task difficulty and uncertainty | Add only after trained and calibrated |

Use the existing thought-start/end controls and thought-span loss machinery where appropriate. Extend the chat template and SFT record format with explicit `reasoning_effort` metadata. The inference API should accept a budget/cap as well as the mode, so a malformed or difficult prompt cannot trigger unbounded generation.

Train paired examples of the same task in direct and thinking modes. Thinking-mode examples should be high-quality, verified, and bounded; direct-mode examples should show how to answer correctly without unnecessary intermediate content. Include code tasks where the model must run tests or inspect errors before concluding.

SmolLM3 documents a dual-mode chat template controlled by `/think` and `/no_think`, with non-thinking mode prefilled to avoid unnecessary reasoning text. That supports the idea that this is a training and chat-template behaviour—not a new neural head. See [SmolLM3 reasoning and post-training recipe](https://github.com/huggingface/blog/blob/main/smollm3.md).

**Important policy for Brain responses:** the Think option should provide better problem solving and a concise explanation/verification summary. It should not promise to reveal every private internal reasoning token. Expose useful conclusions, assumptions, calculations, and checks.

Start with Fast and Think. Add Deep after budget control and evaluation work. Add Auto only after it can be shown to route easy tasks to short budgets and hard tasks to longer ones without reducing accuracy.

---

## 5. Training curriculum

### Stage 0 — repository and model integrity

- Apply the pinned Rust formatter and rerun CI all the way through Clippy, Rust tests, and pytest.
- Fix the Kaggle notebook to clone `AHK811/Brain-LAB-`, not the old Brain-1 repository.
- Make the canonical spec and notebook configuration agree.
- Verify the Brain-2 checkpoint state. If a real checkpoint already exists, record its exact tokenizer/spec hashes before any vocab or embedding change.
- Add peak-memory and step-time telemetry, router expert counts, skipped-update counts, data wait time, and checkpoint-size metrics.

**Gate:** a reproducible text-only baseline exists, the training entry point uses the correct repository, and the complete CI workflow passes.

### Stage 1 — text/code base training

- Keep text/code pretraining as the foundation of Brain-2.
- Prove the configured 50M-token pilot with real, permitted data.
- Measure stable tokens/second and peak memory, not first-step throughput.
- Scale to 262M tokens, then larger budgets only when runtime, data, and validation justify them.
- Preserve text-only replay data for all later multimodal stages.

**Gate:** loss trends down on held-out code, documentation, and general-text sets; training resume is reliable; no optimizer partial-step or silent skip defects remain.

### Stage 2 — vision alignment

- Freeze the SigLIP 2 encoder.
- Train the visual resampler/projector on image-caption, image-QA, OCR/document, screenshot, chart, and diagram examples.
- Fine-tune only selected upper language layers or LoRA adapters if projector-only alignment saturates.
- Mix text-only replay batches into vision training.
- Measure visual QA and text/code regression independently.

**Gate:** vision gains are measurable and the text/code baseline does not materially regress.

### Stage 3 — speech alignment

- Begin with Whisper-Tiny-based speech recognition and speech-to-text.
- Train the audio projector/resampler on paired audio/text and spoken instruction tasks.
- Add direct audio-feature-to-Thinker tasks only after ASR works reliably.
- Mix text and vision replay batches to preserve prior skills.
- Track English and Urdu separately when both have enough clean data.

**Gate:** audio input improves spoken-task success and transcription quality, with no unacceptable degradation in text/code/vision.

### Stage 4 — joint multimodal instruction tuning

Train mixed conversations with text, one or more images, and audio inputs. The model should learn to ground answers in the supplied media, request clarification when the media is unclear, and distinguish observed details from guesses.

Use assistant-only labels and explicit loss masks. Balance task sampling rather than letting the largest dataset dominate. Retain modality-specific validation sets and a text-only regression suite.

### Stage 5 — reasoning and tool-use alignment

- Add Fast/Think supervised examples.
- Add Deep Think only when longer budgets produce measurable gains.
- Use correct/incorrect patch pairs, compiler/test feedback, and repository repair traces.
- Keep tool-use claims tied to the actual runtime tools.
- Prefer supervised distillation and preference optimisation only after stable pairwise data exists. Do not begin with expensive GRPO/RL on the T4.

### Stage 6 — voice output

- Integrate a TTS renderer as an optional output backend.
- Evaluate pronunciation, intelligibility, latency, voice consistency, and language coverage.
- Only then prototype a learned Talker + codec output head as a separate training project.

---

## 6. Training data and batch representation

Do not write raw image/audio bytes into the existing `uint16` token shards.

Introduce a multimodal example manifest that stores:
- Text/chat messages and task metadata.
- Media type, content hash, relative asset URI, format, dimensions or duration, sampling rate, and timestamps where relevant.
- Train/validation split by source/repository/speaker/recording lineage.
- License, source, collection date, and preprocessing version.
- Assistant target tokens and per-token loss masks.

Store images and audio as separately hashed assets. Load/transform media lazily. Keep text token packing as an independent path. This avoids corrupting the existing packed-token format and makes the dataset auditable and resumable.

Proposed joint objective:

```text
L = L_text
  + λ_vision  L_visual_instruction
  + λ_asr     L_speech_transcription
  + λ_audioQA L_audio_grounded_answer
  + λ_reason  L_reasoning
  + λ_speech  L_audio_codec   # only after the Talker exists
```

Only include losses for tasks supported by the current training stage. Initially, visual and audio inputs can be supervised by the text answer/transcript objective while their pretrained encoders remain frozen. Add separate contrastive or codec losses only when the target capability requires them and the data supports them.

### Data controls

- Verify dataset and model-weight licenses separately.
- Deduplicate at source/project and content level.
- Exclude credentials, API keys, private data, and unsafe media.
- Keep benchmark tasks and repository versions held out.
- Preserve source lineage so near-duplicate images, audio segments, or code repositories do not leak across splits.
- Track language, accent, recording conditions, image resolution, OCR density, and task type in the evaluation slices.

---

## 7. Evaluation gates

| Capability | Required evaluation |
|---|---|
| Text/code | Held-out loss; compile/test success; pass@1; debugging and patch repair |
| Vision | Image QA; DocVQA; chart/table and diagram QA; screenshot issue diagnosis |
| Speech input | WER/CER; language ID; spoken instruction following; noisy-audio robustness |
| Direct audio understanding | Audio-grounded QA; verify answer uses audio, not just transcript |
| Voice output | Intelligibility, pronunciation, latency, language coverage, subjective listening |
| Thinking | Accuracy versus reasoning budget; unnecessary-thought rate; overthinking rate |
| Multimodal integration | Mixed image/text/audio conversations and cross-modal grounding |
| Regression | Text-only and code-only performance before versus after each stage |
| Runtime | Peak VRAM, prefill latency, decode speed, media preprocessing time |

Report model-only scores separately from model-plus-tools/scaffold scores. Keep fixed validation sets and a private holdout. Record timeouts, malformed outputs, and infrastructure errors; do not silently remove failed cases.

---

## 8. Delivery roadmap and priority

| Priority | Work | Deliverable |
|---:|---|---|
| P0 | Fix Rust formatting and make CI fully green | Trustworthy repository baseline |
| P0 | Correct Kaggle notebook repository URL and synchronize Brain-2 settings | Correct training entry point |
| P1 | Add experiment hashes, memory/throughput/router telemetry | Reliable training diagnostics |
| P1 | Add multimodal manifest and `inputs_embeds`/segment interface | Model can accept typed image/audio embeddings |
| P2 | Implement frozen SigLIP 2 + vision resampler/projector | Brain-2 Vision prototype |
| P3 | Implement Whisper Tiny audio input and audio adapter | Brain-2 Voice Input prototype |
| P4 | Add Fast/Think modes with bounded budgets and dual-mode SFT | Brain-2 Think |
| P5 | Add optional TTS output | Brain-2 Voice Output prototype |
| P6 | Joint multimodal tuning and regression evaluation | Brain-2 Multimodal candidate |
| P7 | Evaluate native Talker/codecs when additional compute is available | Research-grade native speech generation |

### What should not be built yet

- No end-to-end vision encoder training from scratch.
- No end-to-end audio encoder training from scratch.
- No large native speech-codec Talker on a free T4.
- No video encoder in the first multimodal release.
- No expansion of the attention head count without a measured ablation.
- No separate reasoning head without a proven objective and evaluation.
- No 2.5B-token run until data quality, checkpoint recovery, and actual throughput are verified.

---

## 9. Research references

1. **Qwen3-Omni Technical Report** — Thinker–Talker, multimodal perception, speech-codec generation, and cross-modal reasoning: https://arxiv.org/abs/2509.17765
2. **SmolVLM 256M/500M design notes** — compact SigLIP encoder choice, image-token compression, and document/visual data mixture: https://huggingface.co/blog/smolervlm
3. **SigLIP 2** — multilingual vision-language encoder family and model checkpoints: https://arxiv.org/abs/2502.14786
4. **SigLIP 2 Base checkpoint** — Apache-2.0 model card and supported VLM use: https://huggingface.co/google/siglip2-base-patch16-512-jax
5. **OpenAI Whisper model card** — multilingual speech recognition and model-size trade-offs: https://github.com/openai/whisper/blob/main/model-card.md
6. **Kokoro-82M** — compact TTS prototype with Apache-2.0 weights; language coverage must be validated: https://huggingface.co/hexgrad/Kokoro-82M
7. **Moshi/Mimi** — streaming speech-text model and neural audio codec design: https://github.com/kyutai-labs/moshi
8. **SmolLM3 training notes** — think/no_think mode control and staged reasoning post-training: https://github.com/huggingface/blog/blob/main/smollm3.md

---

## Final design rule

Brain-2 should become multimodal by **adding aligned, measurable capabilities to a reliable language core**. Build and validate one modality at a time; retain text/code quality after every stage; keep reasoning effort bounded; and treat speech generation as its own model subsystem. The model's claims must be earned by evaluation, not by the number of modalities listed in its README.
