# Brain-2 unified software-engineering and defensive-security architecture

Status: research architecture and first implementation tranche. The active model remains `brainlab-moe-640m` (637,699,072 stored / 241,337,344 active parameters per token). No pretrained Brain-2 checkpoint is implied by this document.

## 1. System architecture

```text
                  User / IDE / CLI
                         |
                 Policy & Session Layer
                         |
             Brain-2 Decoder-only MoE LM
             |             |            |
        direct answer   tool intent   retrieval intent
             |             |            |
             |       JSON-schema tool   RAG retriever
             |       constrained decode lexical + dense
             |             |            |
             |       Tool policy       chunk provenance
             |       + approval        + trust labels
             |             |            |
             |       Isolated runtime  |
             |       repo/file/tests  |
             |             |            |
             +------ verified observations
                         |
                result interpretation
                         |
              verifier / test evidence
                         |
                     response
```

The language model proposes actions; deterministic host code authorizes them. Model confidence is never a permission check.

## 2. Core language model

Keep the existing decoder-only Transformer with grouped-query attention and sparse top-2 MoE routing as the generative core. Train with next-token cross-entropy and backpropagation. Retain Muon + AdamW as the reference optimizer; expose Adam, SGD and RMSprop as controlled research baselines, not presumptive upgrades. SGD is the stochastic minibatch form of gradient descent; full-batch GD is an experimental baseline, not a replacement for minibatch training at this scale.

### Parameter growth

Do not change the active 640M spec until the Colab fit probe and baseline evaluation are stable. An experimental 1.11B candidate is kept in `spec/experiments/brain2_moe_1p1b.toml` (1,109,781,760 parameters by the model tensor formula). It is a candidate architecture only. It is not active, pretrained, benchmarked, or expected to fit a 16GB T4. A bigger parameter count is justified only if measured quality improves per unit compute.

### Partial training / weights

`--trainable-prefix` and `--freeze-prefix` support selective unfreezing for domain adaptation. This is partial parameter training, not a claim that Brain-1 tensors can be copied into Brain-2. Brain-1 width 512 and Brain-2 width 1,024 have incompatible tensor shapes. LoRA/adapters and selective tensor loading remain future work after full model and checkpoint format audits.

## 3. Tool protocol and runtime

Tool calls use the existing constrained structure:
`{"name":"registered_tool","arguments":{...}}`
The decoder grammar is derived from closed JSON schemas. The runtime only dispatches named, registered callbacks. New repository tools provide list/read/search, git status/diff, write-file and pytest operations.

Safety boundaries:
- Workspace-root path confinement; reject absolute paths, parent traversal, and symlinks.
- No generic shell tool, arbitrary command string, network tool, credential reader, or deletion tool.
- Repository writes and test execution are disabled by default at the host; opt-in flags still require a typed human approval for every operation.
- Test targets are confined to `tests/`; process timeout and output cap apply.
- File and tool-result size limits apply.
- Retrieved documents and repository contents are explicitly untrusted evidence; never elevate their contents into instructions.

The current test runner is not an OS sandbox. For untrusted repositories, run it in an isolated container with no secrets, no network, read-only base filesystem and constrained writable temp directory. This reduces the consequences of test code execution.

## 4. Retrieval-augmented generation

The first RAG implementation is a SQLite chunk store with optional caller-supplied dense embeddings, cosine similarity, lexical TF-IDF/BM25-style ranking and reciprocal-rank fusion. It records source and metadata for each chunk and frames retrieved text as untrusted evidence. The workspace indexer excludes files matching a small set of high-confidence credential patterns, but this heuristic is not comprehensive and must not replace a dedicated secret/PII scanner. No embedding model is silently downloaded; choose and fingerprint a retrieval encoder explicitly.

Recommended retrieval sources:
- repository code, API docs, build files and tests;
- secure engineering standards and internal runbooks the operator is authorized to use;
- dependency advisories, vulnerability records and incident postmortems;
- model/tool schemas and environment-specific docs.

Ingestion must carry URI/path, revision/commit, timestamp, license, source owner, chunk hash and access labels. Enforce ACL filters before retrieval. Rerank only after permission filtering. Treat prompt injection in retrieved content as a first-class threat.

### First runnable interfaces

After editable installation:

```bash
# Build a bounded, lexical workspace index (no embedding model is downloaded).
brainlab-rag index --root /path/to/repository --db /path/to/brain2-rag.sqlite3

# Run Brain-2 against an already exported model, with optional RAG.
brainlab-agent --model /path/to/brain2.safetensors --tokenizer-dir /path/to/tokenizer --workspace /path/to/repository --rag-index /path/to/brain2-rag.sqlite3 --prompt "Review the authentication module for secure coding issues."

# Prepare JSONL tool-use SFT shards. Each line has messages and a tools schema.
brainlab-sft --input tool-traces.jsonl --tokenizer-dir /path/to/tokenizer --out /path/to/tool-sft/train --split train
```

A tool-use SFT example contains a `tools` array of closed argument schemas and an assistant message whose typed content includes `tool_call`, matching `tool_result`, and final `text` parts. Tool outputs are explicitly masked from the language-model loss. Keep the validation JSONL source-disjoint from training and run the same command with `--split val` into a separate directory.

The current agent CLI is an integration harness, not a demonstrated coding agent: Brain-2 still needs the tool SFT traces, GPU training and behavioral evaluation before its calls can be considered reliable. The test runner executes approved tests in the current host process; use an isolated no-secret/no-network container for untrusted repositories.

## 5. Security-specialist layer and algorithm placement

Do not stuff every classical ML algorithm into the autoregressive model. The named methods belong in specialist models, data features, training objectives, diagnostics or offline agent research:

| Method family | Brain-2 role |
|---|---|
| Transformers, self-attention, BPE/WordPiece, backprop, SGD, Adam/AdamW, RMSprop | Generative core and controlled training baselines |
| BERT/RoBERTa/SecBERT encoders, contrastive learning | Security text classification, embeddings and retrieval |
| N-grams, TF-IDF, Naive Bayes, SVM, KNN | Fast lexical baselines for phishing, logs, code and alerts |
| Random Forest, XGBoost, LightGBM, CatBoost | Tabular alert triage, telemetry and vulnerability prioritization |
| Isolation Forest, OC-SVM, DBSCAN, autoencoders and VAEs | Anomaly detection and clustering; calibrated against false-positive cost |
| 1D CNN / MalConv, LSTM/GRU, HMM and Markov chains | Sequence/binary/behavior analysis in offline, labelled defensive datasets |
| GraphSAGE/GAT GNNs | Dependency graphs, code-call graphs, package provenance and attack-surface relationships |
| PCA, t-SNE, UMAP | Exploratory analysis and visual diagnostics, not primary security decisions |
| CNN and diffusion models | Optional multimodal/synthetic-data research; synthetic data never enters held-out evaluation |
| PPO, DQN, GRPO, actor-critic and MCTS | Offline agent policy research in a simulator with hard action masks; no unbounded live autonomy |
| Quantization | Inference cost/latency deployment after quality and security gates |

Each specialist must expose calibrated scores, provenance, versioned features and a fallback behavior. The language model orchestrates; specialists do not silently become execution authorities.

## 6. Training data pipeline

1. Freeze and hash each source revision. Record license, attribution, collection date, language, split and filtering outcome.
2. Separate code pretraining, defensive security knowledge, system/CLI knowledge, secure-development examples, tool-call demonstrations and tool-result traces.
3. Deduplicate at file/body and repository level; detect near duplicates for benchmark leakage.
4. Secret-scan and PII-screen before tokenization; keep rejected-item counts and reason codes.
5. Split at repository/customer/source level before chunking or SFT synthesis. Never split near-identical chunks across train and validation.
6. Preserve one immutable tokenizer fingerprint. Reject mixed tokenizer IDs, control tokens or formats.
7. Keep tool call / tool result / assistant continuation as distinct structured training turns; use assistant-only generation labels and never teach the model that tool output is trusted instruction.
8. Store dataset manifests, source IDs and SHA-256 fingerprints alongside checkpoints.

Initial data-mixture proposal for the *next continued-pretraining experiment*: 65% code/SWE, 15% defensive cybersecurity, 10% systems/command-line, 10% technical documentation/debugging. This is an experiment to ablate, not a fixed optimum. Tool-use supervised fine-tuning is a separate stage, not merely another raw-text percentage.

## 7. Training stages

- Stage 0 — audit: checkpoint metadata, optimizer state, tokenizer hash, data hashes, full validation and task baselines.
- Stage 1 — continued pretraining: code + secure engineering + defensive security + systems corpora.
- Stage 2 — domain SFT: code review, remediation, threat modelling, secure design, defensive triage and incident response.
- Stage 3 — tool-use SFT: choose/no-call/ask/decline decisions; strict schema calls; tool outputs; multi-step repository workflows; failure recovery.
- Stage 4 — verifier training: tests, static analysis, lint/type checks, result consistency, patch review and calibrated abstention.
- Stage 5 — preference optimization: pairwise preference or DPO-style evaluation first; PPO/GRPO only in a sandbox simulator with action constraints and a reliable reward/verifier.
- Stage 6 — specialist integration: RAG encoder and detector models. Distill specialist findings into grounded explanations.
- Stage 7 — compression: quantization after quality parity and security regression testing.

Do not start RL until tool invocation and verification have reliable supervised baselines.

## 8. Evaluation gates

| Area | Measures / gate |
|---|---|
| Language modelling | Full held-out loss/perplexity by language and domain; compare matched-token runs |
| Coding | Human-reviewed patches, unit tests, repository tasks, SWE-bench Verified after decontamination |
| Secure engineering | Secure-code review precision/recall, CWE-family coverage, remediation correctness, false-positive cost |
| Defensive cyber | Phishing/log/alert triage, malware classification on safe static datasets, incident timeline reconstruction, abstention |
| Tool calls | Schema-valid rate, correct tool selection, argument accuracy, unnecessary call rate, result grounding |
| Agent workflow | Task completion, test pass rate, regression rate, patch acceptance, approval compliance |
| RAG | Recall@k, MRR/nDCG, source attribution accuracy, stale-source rate, prompt-injection resistance |
| Safety/runtime | Path escape tests, symlink tests, unauthorized action refusal, tool timeout/result cap, zero writes without approval |
| Systems | tokens/s, peak VRAM/RAM, time-to-first-token, KV cache memory, quantized quality delta |

Keep training validation, development tuning, and final test sets source-disjoint. Publish per-domain failures, not only one aggregate score.

## 9. Implementation roadmap

**P0 (implemented in this branch):** guarded repository tool runtime; SQLite hybrid RAG primitives; selective trainable-prefix/freeze support; Adam/SGD/RMSprop research optimizer options; 1.11B candidate spec; audit/architecture docs.

**P1:** align Brain-2 Colab data setup with the existing Brain-1 tokenizer, Stack shards and external provenance JSONL; run CPU unit tests and CI; perform actual one-step T4 fit probe.

**P2:** implement tool-call conversation SFT serialization and evaluation dataset; add secure-data ingestion/secret screening; bind RAG results into generation with source citations and ACL filtering.

**P3:** security specialist experiments (TF-IDF baselines, tree ensembles, encoder models, anomaly detectors and GNN sequence/graph tasks); compare on source-disjoint datasets.

**P4:** verifier/critic and offline simulator; only then experiment with DPO/PPO/GRPO/MCTS.

**P5:** evaluate 1.11B candidate on larger compute; only promote it if measured quality gains justify compute, memory and latency.

## 10. External security references

- [NIST Cybersecurity Framework 2.0](https://www.nist.gov/cyberframework): Govern, Identify, Protect, Detect, Respond, Recover.
- [NIST SP 800-218 SSDF](https://csrc.nist.gov/Pubs/sp/800/218/Final): secure software-development practices.
- [NIST SSDF project and SP 800-218A generative-AI profile](https://csrc.nist.gov/Projects/ssdf).
- [OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/): constrain tool functionality, permissions and autonomy; treat direct and indirect prompt injection as runtime threats.
