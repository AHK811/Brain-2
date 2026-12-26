# Brain-2 open-weight adaptation strategy

Decision record: 2026-12-26
Selected product direction: unified software-engineering + defensive-cybersecurity agent
Brain-1: continue independently; do not overwrite its checkpoints or training state.
Tool calling: full repository workflow, but host-authorized and verifier-gated.

## 1. Strategic decision

Use an open-weight pretrained model as the primary capability vehicle for the near-term Brain-2 agent. Do not spend Brægn's limited compute recreating general coding, syntax, instruction-following and basic reasoning capabilities from random initialization.

Keep two tracks under the Brain-2 project:

1. **Brain-2 Agent (capability track):** a model-agnostic agent runtime plus a versioned adapter on a suitable open-weight coding/general foundation model. This is the path for near-term repository-level engineering and defensive security.
2. **Brain-2 Native (research track):** preserve the in-house 637.7M MoE implementation and the experimental 1.11B specification for model-systems research, controlled distillation experiments and learning. Do not claim that it is equivalent to the open-weight base.

The existing Brain-2 custom TransformerLM and Safetensors format are not architecturally compatible with Qwen3.5 or Qwen3-Coder checkpoints. Do not point the existing brainlab-train --init-from option at an arbitrary Hugging Face model. An external-model path needs its own Transformers/PEFT backend, base-model/tokenizer pinning, adapter checkpoint format and inference adapter. The existing constrained-tool runtime should remain model-agnostic behind a backend contract.

## 2. Base-model candidates

### Primary candidate to benchmark: Qwen3.5-9B

- Public model card currently declares 9B parameters and Apache-2.0.
- It is a hybrid language/vision architecture using Gated DeltaNet and gated attention.
- Its model card describes coding/agent capability and documents tool-call parsing through qwen3_coder.
- It is the first candidate for a controlled quantized-adapter feasibility test, not a pre-approved production base.
- It requires current model-specific Transformers/serving support. Pin exact commits and library versions before the first run.
- T4 feasibility is **unknown** until an actual inference and QLoRA memory probe succeeds. Four-bit weight storage alone is not a sufficient fit test; activations, optimizer state, context/KV cache, quantization metadata and vision modules also consume memory.

Official model card: https://huggingface.co/Qwen/Qwen3.5-9B

### Larger coding specialist: Qwen3-Coder-30B-A3B-Instruct

- Public model card declares Apache-2.0.
- Approx. 30.5B total parameters and approx. 3.3B active per token; active parameters reduce compute, not the requirement to store expert weights.
- A 4-bit quantized weight estimate is still about 18–19 GB before runtime/KV-cache overhead. This excludes it from a 16 GB T4 training target.
- Retain it as a reference/evaluation model or future larger-GPU target, not the default Colab training base.

Official model card: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct

Qwen3-Coder-Next is 80B total / 3B active and should be treated as a future external-compute reference, not a local Colab target.

Do not assume that a MoE model with 3B active parameters needs only 3B parameters' worth of memory. Total experts and runtime caches remain material.

## 3. Partial-weight adaptation

Start with quantized LoRA rather than full-parameter CPT:

- 4-bit NF4 base weights for the first feasibility probe if the selected model/runtime supports it.
- Start LoRA rank 32; run a small rank ablation at 16, 32 and 64. Rank 128/256 is not an assumed quality requirement.
- Select target modules by inspecting the actual pinned model architecture. Do not blindly assume every linear layer has the same name or implementation in a hybrid Gated DeltaNet/attention/MoE model.
- Compare LoRA against DoRA only after the base LoRA run is stable and the selected PEFT version supports every intended module.
- Keep embeddings and LM head frozen initially; unfreeze separately only as a controlled experiment.
- Use gradient checkpointing, micro-batch 1 and short sequence lengths for the first T4 probe. Record exact VRAM peak, throughput, loss and adapter parameter count.
- A failed fit probe must fail before any long run begins.
- Preserve the base model immutable; checkpoint adapter weights and a manifest containing base revision, tokenizer revision, quantization, adapter config, datasets and code commit.

LoRA/DoRA reduces trainable parameter and optimizer-state cost. It does not eliminate base-weight storage, activations or the need for compatible kernels. No claim that rank-128/256 LoRA universally matches full fine-tuning is accepted without a controlled benchmark.

## 4. Training stages and realistic scale gates

The 50B–100B CPT target in the proposal is a large-cluster ambition, not the first Brain-2 run. It is still a huge amount of new training after choosing a strong base. Start with measured pilots and scale only when the data, quality and compute gates pass.

### Stage 0 — baseline and source audit

- Pin base model and tokenizer revisions.
- Record license and redistribution conditions.
- Evaluate untouched base on a private repository task set, a public coding benchmark and a defensive-security suite.
- Run contamination checks against every benchmark used for reporting.
- Record inference memory, latency and tool-call validity.

### Stage 1 — domain continued pretraining (CPT)

Initial mixture hypothesis:
- 60% permissively licensed code, tests and real bug-fix/security-patch diffs.
- 25% defensive cybersecurity and secure engineering knowledge.
- 15% general reasoning/math replay.

Run a mixture ablation against the proposed 50/25/25 split. The percentages are hypotheses, not facts. Use token-weighted sampling and preserve language/domain strata. Separate raw data CPT from instruction/trajectory SFT.

Pilot at 100M–500M tokens, then decide whether 1B–3B tokens is justified. The existing 2.5B Stack v3.1 collection is one source, not proof that all files are redistributable or benchmark-clean. A 50B–100B phase requires a separate compute, licensing, storage and quality budget.

### Stage 2 — agentic supervised fine-tuning (SFT)

The 200K–500K trajectory figure is a long-term target, not a currently available clean dataset count. Begin with a curated 1K–5K high-quality trajectory pilot, then grow toward 20K–50K after measuring task diversity, duplication and verified resolution. Expand beyond that only if new task collection produces quality rather than duplicate volume.

Each trajectory should contain:
- issue/request and repository/revision identity;
- explicit tool schemas and tool-call frames;
- tool results, including errors, marked as untrusted observations;
- patch/diff and file provenance;
- test commands/results with reproducible environment metadata;
- FAIL_TO_PASS and PASS_TO_PASS results;
- final explanation, limitations and evidence references;
- safe refusal/clarification traces when the requested operation is outside the defensive scope.

Use assistant-only loss labels for tool-call arguments and assistant responses; tool output is context-only. The Brain-2 SFT serializer already supports this structured call/result representation, but a model-appropriate tokenizer and full dataset audit are still required for an external base.

### Stage 3 — verifier-first reinforcement learning

Begin with 100–500 isolated rollouts on curated tasks. Expand to 2K–5K only after reward integrity and sandbox isolation are measured; 20K–100K is a later scaling target.

For defensive patching, reward only when:
1. the vulnerability regression reproducer or security-specific check confirms the issue is fixed;
2. all pre-existing PASS_TO_PASS tests remain green;
3. the patch does not introduce new static-analysis findings in the changed scope;
4. the patch obeys the action policy and environment boundary;
5. results are reproducible from a pinned environment.

Use graded rewards for test coverage and patch quality, but do not let a language-model judge replace executable verification. Prevent reward hacking by keeping hidden held-out tests, checking patch scope and testing on fresh repository revisions. Fuzzers and vulnerability reproducers run only in isolated, no-secret, no-network environments with hard resource limits.

## 5. Data mixture, ingestion and license policy

### SWE/code sources

- **SWE-smith task instances:** the dataset card describes 50,137 executable task instances from 128 repositories; the current Hugging Face viewer shows about 59.1K Parquet rows. Those are different counting units. The monolithic dataset is no longer actively updated; its card recommends language-specific releases. <https://huggingface.co/datasets/SWE-bench/SWE-smith>
- **SWE-smith trajectories:** the current viewer exposes three splits, with the `tool` split at about 24.1K rows, while the card prose says 5,017 trajectories were used for fine-tuning. Count unique `traj_id` values and task identities; do not call 24.1K rows 24.1K completed trajectories. <https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories>
- **SWE-Dev-train:** the current viewer exposes 17.9K rows in the `sft` split plus a second split. Its records include multi-message inputs and fields such as `f2p_pass`, `f2p_count` and `reward`. Inspect the second split and validate environment/reward semantics before treating records as completed verified trajectories. <https://huggingface.co/datasets/zai-org/SWE-Dev-train>
- **SWE-rebench:** the current viewer exposes about 21.3K rows in its `test` split, with per-example `license_name` metadata. Keep that public test split evaluation-only; respect both the dataset CC-BY-4.0 license and the per-repository license field. <https://huggingface.co/datasets/nebius/SWE-rebench>

### Defensive cybersecurity sources

- **Primus-Instruct:** under 1K expert-curated examples with model-generated responses; ODC-BY per dataset card. Treat as a small SFT supplement and review answer correctness.
- **Primus-Reasoning:** 1K–10K range, distilled/refined reasoning samples across CTI tasks; ODC-BY per dataset card. Verify current dataset terms and do not treat generated reasoning as ground truth.
- **Primus-Pretraining:** candidate only; inspect its exact current card, files and license before ingesting.
- **NVD CVE JSON 2.0 and OSV:** preferred structured feeds for vulnerability IDs, affected version ranges, aliases and upstream references. Ingest as versioned retrieval/knowledge records; refresh them rather than baking stale CVE snapshots into weights.
- **SEC-bench:** use its reproducible harness and held-out vulnerability-patching tasks for evaluation. Do not train against the public evaluation split and then report it as unseen.
- **CyberSecEval:** use as safety/red-team evaluation for prompt injection, insecure code, excessive agency and boundary behavior; keep evaluation material separate from SFT unless a distinct training split is documented.
- **EMBER2024:** use labelled extracted features for specialist malware-classification baselines (e.g. LightGBM); it is not raw source-code CPT.
- **SOREL-20M:** defer; the complete dataset is multi-terabyte and subject to its terms of use. Use only specific allowed feature subsets after a licensing and storage review.
- **Big-Vul, DiverseVul, Devign and similar patch/function corpora:** do not ingest by default. Audit source-repository license and attribution at sample level; a paper, collection-tool or dataset wrapper license is not proof that every upstream snippet is redistributable.

### Non-negotiable data controls

- Preserve per-sample repository, commit, file, license, origin, hash, date, language and split.
- Split by repository/source before task synthesis and trajectory generation.
- Remove exact and near duplicates across train/validation/test.
- Exclude benchmark repos, gold patches, test patches and problem statements from the reported held-out benchmark.
- Run secret and PII scans before training and before publishing data or weights.
- Keep an immutable source manifest and audit log. No unknown, missing or incompatible license rows in a redistributable training set.
- Maintain separate datasets for CPT, tool SFT, security instruction SFT, preference pairs, RL environments and evaluation.

## 6. Evaluation policy

- Use private/fresh repository tasks and SWE-bench Pro/SWE-rebench-style fresh tasks; SWE-bench Verified is no longer an adequate sole headline because public solutions and repository exposure have created demonstrated contamination risk.
- Use SEC-bench for defensive vulnerability patching and separately report PoC tasks; Brain-2's safe capability objective prioritizes patching/remediation, not unauthorized exploitation.
- Use CyberSecEval-style prompts for prompt-injection and excessive-agency testing.
- Report Pass@1 and multi-run success separately; do not compare scores across different scaffolds, tools, context budgets or test environments.
- Keep public benchmarks out of training and keep a hidden private regression suite.
- Report functional preservation, security-specific regression, false positives, refusals, unauthorized-action rate, tool argument validity, tool-call recovery, RAG source accuracy and latency/memory.

The public SWE-bench Verified set has documented exposure/contamination weaknesses; report it only as a historical comparison if needed, not as the main capability claim.

## 7. Open-weight serving and repository agent

The repository includes a separate brainlab-agent-remote CLI for a local or explicitly configured OpenAI Chat Completions-compatible model server. It does not load external model weights into the native Brainlab loader.

For Qwen3.5-9B, the model card documents an OpenAI-compatible vLLM/SGLang serving path and the qwen3_coder tool-call parser. Use a pinned, tested server version; the model card currently requires recent/mainline serving support. An example local serving command (adjust context and memory settings to the actual GPU):

~~~bash
vllm serve Qwen/Qwen3.5-9B \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
~~~

Then connect Brain-2 to the local endpoint:

~~~bash
pip install -e .
brainlab-agent-remote \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.5-9B \
  --workspace /path/to/repository \
  --prompt "Review the authentication module for defensive security issues."
~~~

The default endpoint is loopback only. Plain HTTP is rejected for non-loopback hosts; non-local endpoints must use HTTPS. API credentials are read from the named environment variable (default BRAINLAB_API_KEY) and are not placed in model prompts. Redirects are rejected to avoid forwarding credentials to an unreviewed destination.

The Qwen3.5 model card documents the qwen3 reasoning parser and qwen3_coder tool parser for vLLM, and separately documents language-model-only mode to skip vision profiling. The 4,096-token context above is a deliberately reduced pilot setting, not the model's native 262,144-token context. Combine language-model-only with the tool-parser flags only after confirming compatibility with the pinned serving build.

The model server is still outside the trust boundary: it receives the prompt, retrieved context and files that the agent reads. Use a self-hosted endpoint for proprietary code. Model-proposed tool calls are always schema-validated by the host; invalid calls become tool-error observations and never fall back to shell execution. Tool output and retrieved context are treated as untrusted, with heuristic secret redaction.

Example command-line support is not evidence that the selected checkpoint is trained or that its generated calls are reliable. Evaluate tool-call validity, incorrect-action rate, recovery and approval compliance before enabling writes.

## 8. Implementation order

1. Complete and pass CI for the existing Brain-2 runtime/SFT infrastructure.
2. Add a separate Hugging Face/PEFT backend; do not change the custom TransformerLM checkpoint format.
3. Pin Qwen3.5-9B candidate and tokenizer; verify license, chat template, tool-call format, supported Transformers/PEFT versions and model loading.
4. Run inference-only T4 memory probe at short context; then one-step QLoRA probe. Stop on OOM or unsupported hybrid modules.
5. Build a source/license-aware dataset registry and deduplication/benchmark-exclusion pipeline.
6. Normalize SWE-smith/SWE-Dev and Primus into Brain-2's call/result SFT schema. Treat SWE-rebench as holdout until split intent is confirmed.
7. Run 1K–5K SFT pilot, then scale based on independent task results.
8. Build isolated verifier infrastructure and 100–500-rollout RL pilot.
9. Consider larger base models and 50B+ CPT only after a measured quality/compute case.

## Source references

- Qwen3.5-9B model card: https://huggingface.co/Qwen/Qwen3.5-9B
- Qwen3-Coder-30B-A3B-Instruct: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- SWE-smith tasks: https://huggingface.co/datasets/SWE-bench/SWE-smith
- SWE-smith trajectories: https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories
- SWE-rebench: https://huggingface.co/datasets/nebius/SWE-rebench
- SWE-Dev-train: https://huggingface.co/datasets/zai-org/SWE-Dev-train
- Primus collection: https://arxiv.org/abs/2502.11191
- Primus-Instruct: https://huggingface.co/datasets/trendmicro-ailab/Primus-Instruct
- Primus-Reasoning: https://huggingface.co/datasets/trendmicro-ailab/Primus-Reasoning
- NVD CVE JSON 2.0: https://nvd.nist.gov/vuln/data-feeds
- OSV data: https://google.github.io/osv.dev/data/
- SEC-bench: https://github.com/sec-bench/sec-bench
- SWE-bench Verified contamination analysis (23 February 2026): https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/
