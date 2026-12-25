# Brain-2: Baby-Frontier Model Build Plan

**Plan date:** 2026-12-25  
**Status:** Proposed engineering roadmap; no new model weights are implied by this document.  
**Canonical repository:** `AHK811/Brain-LAB-`  
**Primary goal:** Build a compact, research-grade coding model with frontier-inspired training, evaluation, and systems discipline—not claim frontier-level general intelligence.

---

## 1. The objective: define “baby frontier” precisely

For Brain-2, “baby frontier” should mean **a small model that is unusually capable and reliable for its size on a tightly defined set of software-engineering tasks**. It does not mean a miniature copy of a frontier lab's model, nor does parameter count alone establish capability.

The first product target is a **code-first engineering language model** that can:

1. Understand programming language syntax, common libraries, build systems, and technical documentation.
2. Explain and modify code across multiple files.
3. Generate patches that compile and pass tests in a bounded execution environment.
4. Diagnose test failures and make a second, evidence-driven repair attempt.
5. Follow structured instructions and emit valid tool-call formats when the surrounding runtime provides tools.

The model must be measured separately from its runtime/agent scaffold. A model that succeeds only because retrieval, a large teacher model, or a sophisticated scaffold supplied the answer must not be reported as a standalone Brain-2 capability.

### Non-goals for the first release

- Competing with frontier general-purpose assistants across every domain.
- Training a 7B+ dense model on a single free T4.
- Building multimodality, voice, image understanding, or a full autonomous agent in the first training cycle.
- Adding complex architecture features solely because they sound advanced.
- Publishing a quality claim based on training loss, synthetic smoke tests, or a handful of cherry-picked generations.

---

## 2. Repository baseline: what exists now

The active canonical configuration in `spec/model_config.toml` selects `brain2_moe_640m`. The frozen generation file is `spec/generations/brain2_moe_640m.toml`.

| Property | Current Brain-2 candidate |
|---|---:|
| Total parameters | 637,699,072 (about 638M) |
| Active parameters per token | about 241.3M |
| Transformer blocks | 16 |
| Model width | 1,024 |
| Attention | GQA: 16 query heads / 4 KV heads |
| Head dimension | 64 |
| Vocabulary | 32,768 |
| Declared context | 4,096 tokens |
| Feed-forward | SwiGLU, hidden width 1,344 per expert |
| MoE | 8 experts, top-2 routing |
| Normalization / position | Pre-norm RMSNorm / RoPE |
| Embeddings | Untied input and output embeddings |
| Compute policy | FP16 autocast, FP32 master parameters |
| Optimizers | Muon for matrix groups; AdamW for embeddings/router/norms |

**Important distinction:** MoE reduces the expert computation used for a token; it does not remove the inactive experts from model storage. All expert weights still have to be stored and made available to the runtime. The 638M total-parameter footprint, optimizer state, gradients, activations, and temporary optimizer buffers—not just the 241M active count—determine whether this fits on a T4.

The currently checked-in training schedule is:

- Sequence length: 1,024
- Micro-batch: 1
- Gradient accumulation: 32
- Tokens per optimizer step: 32,768
- Total steps: 8,000
- Configured token budget: **262,144,000 tokens (about 262M)**

That is the configured schedule, not evidence of a completed run. The training code has gradient-checkpointing support, but actual peak VRAM, stable tokens/second, total run time, and long-run convergence on a T4 remain to be established.

There is already a second architecture candidate at `spec/experiments/brain2_moe_640m_h32.toml`. It changes the attention layout to 32 query heads / 8 KV heads / 32 dimensions per head while holding the general width, depth, and MoE design. Treat it as an ablation candidate, not as a proven improvement.

### Immediate repository hygiene

The active spec now describes Brain-2, but parts of `README.md` and `docs/model_audit_report.md` still describe older Brain-1 / 105M / 33M experiments. They must be reconciled before a public Brain-2 release. The latest CI run generated golden tensors successfully but stopped at `cargo fmt --all -- --check`; Clippy, Rust tests, and pytest were skipped. Do not treat that commit as a fully green verification point.

---

## 3. Architecture strategy: benchmark before redesign

### Candidate A — existing 638M sparse MoE

Keep the present 16-layer, width-1024, 8-expert top-2 design as the main candidate. Its advantages are a clear model specification, existing PyTorch implementation, Rust inference path, tokenizer/data contracts, and shared golden/parity infrastructure.

Before changing it, instrument the model to record:

- Per-expert token counts and utilization by layer.
- Router entropy, top-1/top-2 selection rates, and load imbalance.
- Auxiliary routing loss separately from language-model loss.
- Activation and parameter memory, peak allocated VRAM, and optimizer-step time.
- Training throughput with and without gradient checkpointing.

A low auxiliary loss alone is not enough. The model could still route most tokens to a small subset of experts or have experts that contribute little useful specialization.

### Candidate B — a dense control near 300M parameters

Create a clean dense control using the same tokenizer, data order, training objective, sequence lengths, evaluation sets, and approximately matched per-token training compute. A reasonable first shape to calculate and validate is width 1,024, 16 layers, GQA, and a wider dense SwiGLU feed-forward block. Freeze the exact parameter count in its own experiment spec before running it.

Why this comparison matters: a dense control may be materially easier to train and serve because it does not carry seven inactive expert matrices for every token. The MoE candidate should earn its larger storage and systems complexity through measured gains.

### Candidate C — existing 32-dimensional-head ablation

Run the existing 32-head / 8-KV-head configuration only after Candidate A has a reproducible baseline. Keep all other variables constant. Compare validation loss, code-task scores, memory, tokens/second, and generation latency. Do not combine this with a tokenizer, data-mixture, or optimizer change.

### Architecture features to defer

Do not immediately add shared experts, sliding-window attention, hybrid NoPE layers, YaRN, multi-token prediction, recurrent memory, or extra router losses. Some may be worthwhile, but every additional feature increases implementation and debugging risk. Add one feature at a time, with a written hypothesis and an ablation against the frozen baseline.

**Architecture decision gate:** Keep MoE only if it provides a meaningful capability or quality-per-compute advantage over the dense control, without unacceptable instability or runtime cost. If the dense control wins, choose the dense model. The project goal is the best model that can actually be trained and validated—not defending an architecture choice.

---

## 4. Data strategy: quality, rights, and coverage

For a coding model, raw code volume is not a substitute for data quality. Build an auditable corpus pipeline with immutable manifests and source-level provenance.

### Data categories to evaluate

1. **Source code:** diverse, well-maintained repositories across Python, JavaScript/TypeScript, Rust, C/C++, Java, Go, and other languages justified by the target users.
2. **Technical prose:** API documentation, design notes, specifications, tutorials, build/configuration documentation, and explanations of algorithms.
3. **General language:** enough high-quality natural language for instruction understanding, explanations, and coherent conversation.
4. **Verified problem-solving traces:** tasks with input state, attempted patch, test output, corrected patch, and final verification. These belong in carefully controlled post-training as well as selected pretraining experiments.

Start with a small mixture grid rather than asserting one universal ratio. Evaluate code-heavy and balanced mixtures on separate held-out code, documentation, general-language, and reasoning validation sets. Preserve source family and repository boundaries in the split.

### Mandatory data controls

- Record dataset name, version/revision, download date, license/usage terms, source URL, and preprocessing version.
- Filter repositories and files whose rights do not permit the intended training and distribution use. Do not assume that public availability means permission to redistribute.
- Remove exact duplicates and near-duplicates; deduplicate at repository, file, and content-window levels where practical.
- Detect generated files, vendored dependencies, minified assets, binaries, lockfiles, and low-information repetition.
- Scan for secrets, credentials, access tokens, private keys, and personal information; exclude or sanitize before packing.
- Split by repository/project and source lineage before creating training windows. Never let adjacent chunks from one file leak across train and validation.
- Keep benchmark repositories, benchmark statements, patches, and hidden tests out of training where they can be identified.
- Train the tokenizer only on the permitted training partition; freeze its files and fingerprint before packing the final shards.
- Store checksums and per-shard manifests; make preparation idempotent and resume-safe.

The 2.5B-token code corpus discussed in the earlier Brain work can be treated as a **candidate data tranche only after its exact identity, coverage, license policy, deduplication, and split are confirmed**. Do not assume that a prior token count proves that the current Brain-2 shards are ready.

### Token budget

The current configuration covers about 262M tokens. At 32,768 tokens per optimizer step:

| Target tokens | Approximate optimizer steps |
|---:|---:|
| 50M pilot | 1,526 |
| 262M (current config) | 8,000 |
| 500M | 15,259 |
| 1B | 30,518 |
| 2.5B | 76,294 |

These are arithmetic conversions, not training-time promises. A 2.5B-token run is a useful first serious target if the corpus is clean and compute allows it, but it is not automatically enough to fully train a 638M-total-parameter model. Track tokens against both total and active parameter counts; do not apply dense-model scaling rules to sparse MoE without stating the convention.

---

## 5. Training plan: prove the machine, then scale the run

### Stage 0 — establish a trustworthy baseline

- Restore a green CI run: format, Clippy, Rust tests, Python tests, parity, and notebook validation.
- Reconcile Brain-1 versus Brain-2 names, parameter counts, training claims, and hardware claims across README, specs, experiment logs, and model cards.
- Add a machine-readable experiment manifest binding the model spec, tokenizer hash, dataset/shard manifest hashes, code commit, seed, precision, optimizer, and token budget.
- Verify exact parameter count and active parameter count directly from the instantiated model; compare those values to the spec.
- Validate checkpoint save/resume equivalence, optimizer state restoration, RNG/data-order restoration, and interrupted-run recovery.

**Exit gate:** A clean clone can reproduce the CPU smoke test, golden/parity gates, data checks, and a deterministic short training/resume test.

### Stage 1 — 50M-token hardware and learning pilot

Run a capped experiment on the actual available accelerator (Colab T4 if that is the only available device). Begin with a conservative configuration and the existing gradient-checkpointing path.

Measure and retain:

- Peak VRAM and reserved VRAM.
- Average and p50/p95 step time after warm-up.
- Tokens/second and GPU utilization.
- Data-loader wait, forward/backward time, optimizer time, evaluation time, and checkpoint time separately.
- Loss scale changes, skipped steps, gradient norm, non-finite updates, and per-expert routing.
- Checkpoint size and the storage growth per save.

Estimate the full run only after measuring stable throughput. Include evaluation, checkpointing, interruptions, and an overhead margin. Do not extrapolate from the first few fast steps.

**Storage rule:** write active training state to local runtime storage first; copy only verified recovery checkpoints to persistent storage. Keep a small rotating set of resumable checkpoints. Export inference weights separately from optimizer/RNG state. Audit every directory before and after a run—do not let repeated full optimizer checkpoints silently consume hundreds of gigabytes.

**Exit gate:** 50M tokens complete without loss-scale collapse, persistent expert collapse, silent optimizer skips, data leakage, or unrecoverable checkpoint errors; held-out loss trends downward; measured throughput and storage make the next budget feasible.

### Stage 2 — controlled architecture and data ablations

Run one-variable experiments:

- Existing MoE versus dense control.
- 64-dimensional versus 32-dimensional attention heads.
- Two or three predeclared data mixtures.
- Sequence length 1,024 versus 2,048 after the baseline is stable.

Use the same tokenizer, data split, token budget, seed policy, and evaluation harness wherever possible. Do not rank runs by training loss alone. Preserve every config and report tokens seen, wall time, compute, peak memory, and evaluation scores.

**Exit gate:** Select one architecture and one data recipe based on validation and task performance per unit of compute.

### Stage 3 — first full base-model pretraining run

Scale in steps rather than jumping directly to a long run:

1. 262M-token reproducibility run using the current schedule.
2. 500M–1B tokens if the pilot's measured throughput and checkpoint reliability justify it.
3. Up to 2.5B tokens as the first larger pretraining target, provided the corpus and compute budget remain valid.

Use a token-based learning-rate schedule, a documented warm-up and decay, gradient clipping, deterministic data order, and regular held-out evaluation. Do not silently change the tokenizer, model specification, sequence length, data mixture, or optimizer midway through a run. Any intentional change creates a new experiment or a documented compatible continuation.

For T4, keep FP16 as the expected compute path unless runtime evidence proves another precision works. Do not assume BF16 tensor-core performance on a T4. Profile Muon/AdamW separately and fix optimizer atomicity: a skipped/non-finite update must not leave one optimizer advanced while the other is skipped.

**Exit gate:** The final checkpoint is the best validated checkpoint, not merely the latest checkpoint. It must load, resume where applicable, export, and generate under the recorded inference runtime.

### Stage 4 — coding and instruction post-training

Pretraining alone will not create a reliable repository engineer. After the base model clears its gates:

- Build a supervised fine-tuning (SFT) dataset of high-quality coding instructions and multi-turn repair tasks.
- Include complete task context, relevant files, proposed edits, command outputs, test failures, and verified successful fixes.
- Include structured tool-use examples only for tools that the Brain runtime can really execute.
- Use a mixture of code generation, code explanation, debugging, refactoring, test writing, and repository navigation.
- Keep held-out task families and repository projects out of SFT.
- Use filtered teacher-generated examples only when their source, license, correctness, and contamination risk are understood.
- Consider preference optimization only after a trustworthy pairwise dataset and an evaluation improvement target exist. Do not start with expensive RL/GRPO on the T4.

**Exit gate:** SFT improves instruction following and task success without materially damaging base code completion, language modeling, or output-format reliability.

### Stage 5 — inference and engineering runtime

Make the reference PyTorch path the correctness anchor. Require Rust/Python parity before performance claims.

Measure separately:

- Prompt prefill latency and time to first generated token.
- Cached decode tokens/second at short, medium, and long contexts.
- Peak memory and maximum practical batch size.
- Quantized versus unquantized quality and speed, if quantization is implemented.
- Tool-call JSON validity, patch formatting, and recovery behavior after a failed command.

Keep the serving scaffold deterministic and versioned. Report model-only scores separately from model-plus-scaffold scores.

### Stage 6 — release

Publish only after all release gates pass. The release bundle should include:

- Model weights and canonical model config.
- Exact tokenizer files and fingerprints.
- Training/data provenance summary and usage/license notes.
- Evaluation report with all prompts, seeds, harness versions, and result files needed for reproduction, subject to benchmark rules.
- Inference instructions, context limits, precision/quantization notes, and known limitations.
- A clear distinction between base and instruction-tuned checkpoints.

Do not publish private dataset contents, secrets, restricted benchmark material, or unsupported performance claims.

---

## 6. Evaluation scorecard

A useful evaluation suite must test more than next-token prediction.

| Area | What to measure | Minimum evidence |
|---|---|---|
| Language modeling | Held-out loss and perplexity | Separate code, docs, and general-language splits |
| Code generation | Compile/test success, pass@1 and pass@k | Fixed language/runtime versions and reproducible seeds |
| Contest-style coding | Fresh problem-solving performance | LiveCodeBench date windows and task-category breakdown |
| Repository engineering | Issue-to-patch success, regression tests | SWE-bench Pro where practical plus a private, newly authored holdout |
| Debugging | Correct diagnosis and repair after test failure | Hidden tests and multi-turn repair traces |
| Instruction following | Format adherence and constraint satisfaction | Held-out instruction set; malformed-output rate |
| Reasoning/math | Accuracy on held-out reasoning tasks | Report separately; do not infer it from code performance |
| Runtime | Prefill, decode, throughput, memory | Exact device, precision, batch, and context |

**Benchmark warning:** Do not use SWE-bench Verified as the headline measure. OpenAI's February 23, 2026 audit reported substantial contamination and test-quality concerns and recommended SWE-bench Pro instead. Use LiveCodeBench for fresh contest problems and retain a private, newly authored repository-task set. Public benchmark scores should always include contamination caveats and scaffold details.

For each benchmark, publish both the raw model result and the model-plus-agent result when an agent scaffold is used. Record failed cases, timeouts, invalid patches, and infrastructure errors; do not discard them from the denominator without an explicit rule.

---

## 7. Decision rules and stop conditions

Change direction when the evidence says to:

- **T4 memory does not fit:** reduce micro-batch/sequence length, use activation checkpointing, and profile optimizer state. If the complete training step still does not fit reliably, run the dense control or reduce model size; do not hide OOMs behind retries.
- **Throughput is too low for the planned token budget:** reduce scope or obtain more compute. Do not describe a 262M-token run as equivalent to a 2.5B-token run.
- **MoE routing collapses or experts are unused:** diagnose data, router initialization, balance loss, and dispatch before adding more experts.
- **Dense control matches or beats MoE:** choose dense. A larger total parameter count is not a success metric.
- **Loss improves but task scores do not:** inspect data mixture, tokenizer fertility, instruction tuning, and benchmark leakage before scaling compute.
- **Public benchmark gains disappear on the private holdout:** treat the public score as contaminated or overfit; do not claim general capability gains.
- **Checkpoint storage grows unexpectedly:** stop the run and audit checkpoint rotation, optimizer-state duplication, and Drive synchronization.

---

## 8. Prioritized execution order

| Priority | Work item | Deliverable |
|---:|---|---|
| P0 | Green CI and reconcile stale docs | Trustworthy repository baseline |
| P1 | Add exact model/runtime/data provenance and routing metrics | Observable experiment system |
| P2 | Prove 50M-token run on actual T4 | Real memory, speed, convergence, storage measurements |
| P3 | Build dense control and run matched ablations | Evidence-based architecture choice |
| P4 | Validate data rights, deduplication, split, and 2.5B candidate corpus | Frozen train/validation data |
| P5 | Run 262M → 500M/1B → up to 2.5B token stages | Reproducible base checkpoint |
| P6 | SFT for coding and repository repair | Brain-2-Instruct candidate |
| P7 | Benchmark, optimize inference, and release | Verifiable model release |

### First concrete engineering sprint

1. Fix the current formatting failure and rerun the complete CI workflow.
2. Reconcile README and audit report against the active Brain-2 specification.
3. Add router utilization, peak-memory, throughput, and optimizer-step telemetry.
4. Add a dense-control experiment spec and validate its exact parameter count.
5. Run a 50M-token pilot only after the data manifest and T4 preflight pass.

No long training run should start until steps 1–4 are merged and step 5 has a clean, measured preflight.

---

## 9. External references informing the plan

- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) — includes dense and MoE models down to the 0.6B scale; a useful small-model reference point, not a promise that Brain-2 can reproduce its results.
- [SmolLM3 engineering blueprint](https://github.com/huggingface/blog/blob/main/smollm3.md) — documents a multi-stage data/training recipe and architecture ablations at 3B scale. Its reported 11T-token training budget is far beyond a single free T4 and should be treated as a research reference, not a direct compute target.
- [OpenAI: Why SWE-bench Verified no longer measures frontier coding capabilities](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) — published February 23, 2026; motivates using less contaminated evaluation and reporting scaffold details.
- [LiveCodeBench](https://github.com/livecodebench/livecodebench) — evolving coding problems and date-filtered evaluation to reduce contamination risk.
- [SWE-bench](https://github.com/swe-bench/SWE-bench) — benchmark tooling and the SWE-bench Pro direction.

---

**Final principle:** Brain-2 becomes “baby frontier” through demonstrated capability per unit of compute, strong evaluation hygiene, robust training, and a reproducible engineering stack. It does not become advanced merely by increasing parameter count or adding architectural novelty.
