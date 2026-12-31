# Brain-2 V1.1 engineering specification and remediation plan

**Status:** Proposed engineering baseline; implementation work requires separate scoped tasks.  
**Snapshot reviewed:** local `main` at `ec1c12f`, 2026-12-31.  
**Purpose:** establish reproducible data, training, inference, and capability evidence before changing the active architecture.

This document turns the repository audit into an ordered engineering plan. It is not a claim that the listed changes are implemented, that a training run completed, or that Brain-2 has demonstrated coding or reasoning capability. The canonical active model remains `spec/model_config.toml`; this plan does not authorize changing it, starting an expensive run, fetching datasets, or overwriting artifacts.

## 1. Product and engineering objective

Develop Brain-2 as a software-engineering and defensive-security system whose outputs are grounded in repository evidence and independently checked. Maintain two explicitly distinct tracks:

- **Brain-2 Native:** the in-house model and systems research track. Preserve the active 725M configuration as a reference until controlled results justify a change.
- **Brain-2 Agent:** the near-term capability track using an appropriately licensed, pinned open-weight base and the repository's model-agnostic retrieval, policy, and tool runtime. Keep its model, tokenizer, adapter, and results separate from native Brain-2 artifacts.

The system must keep policy enforcement in deterministic host code. Model-generated intent, confidence, retrieved text, and tool output are not authorization. Security work is defensive: code review, root-cause analysis, secure patching, incident triage, and detection. Any executable task must use an authorized isolated environment with no secrets and no network by default.

**V1.1 success is evidence, not size:** each accepted change has a reproducible baseline, a stated metric, a test or benchmark, pinned inputs, and a result tied to a source revision. Do not equate parameter count, architectural context capacity, training loss, or fluent explanations with capability.

## 2. Verified baseline and evidence limits

Values below are read from this checkout, principally `spec/model_config.toml`, `python/brainlab/spec/config.py`, and `python/brainlab/train/schedule.py`.

| Item | Current native baseline | Interpretation |
|---|---:|---|
| Stored parameters | 725,779,456 (725.8M) | Includes all routed experts and both untied vocabulary matrices. |
| Active parameters per token | 329,417,728 (329.4M) | Architecture accounting; not stored memory, FLOPs, or measured runtime. |
| Transformer | 16 layers, width 1,024 | Active spec; experiments are not active generations. |
| Attention | 48 query / 12 KV heads, head dimension 32 | Query projection width 1,536; KV width 384. |
| MoE | 8 routed experts, top-2, hidden width 1,344 | Auxiliary loss coefficient 0.01; router z-loss coefficient 0.001. |
| Vocabulary / context capacity | 65,536 / 8,192 tokens | Capacity is not evidence of trained long-context quality. |
| Configured training batch | 1 × 32 accumulation × 1,024 positions | 32,768 token positions per optimizer step if the configured batch is fully consumed. |
| Configured schedule | 8,000 steps | 262,144,000 scheduled token positions only if the schedule completes; observed exposure is not established by configuration. |
| Schedule-to-size ratios | 0.80 positions per active parameter; 0.36 per stored parameter | Arithmetic context only; not a universal scaling-law threshold or a quality prediction. |

The normal training sequence length is 1,024, despite the 8,192-token architectural limit. `python/brainlab/model/layers.py` appends cached K/V by concatenating the accumulated tensors. `SparseMoE.forward` performs a stable full sort, scans each expert assignment, and scatters contributions. `python/brainlab/model/gpt.py` materializes full-vocabulary logits and casts them to FP32 for cross-entropy. Rust Candle currently restricts precision to FP32, and its `forward_last` documentation states that it recomputes context and has no device KV cache.

The checked-in `tests/golden/index.json` describes the archived 637.7M/640M, 16-query-head, 4K-context generation, not the active 725M generation. Recent validation history also records a golden-integrity failure for a missing `brainlab.attention` metadata field, a Windows test-collection failure through `termios`, and a GPU parity skip when CUDA was unavailable. These are known validation debts, not results from this specification task.

In this inspected checkout, no raw `data/**/*.txt`, packed `data/**/*.bin`, or matching training `.pt`/`.safetensors` artifacts were found in the expected data and checkpoint paths. README status labels native training and GPU validation experimental/pending. Therefore actual native training exposure, data quality, T4 fit, active-generation parity, and model capability are **unknown**. An older smoke run or seeded golden weights must not be reported as a native pretrained checkpoint.

The existing data path splits files by deterministic filename stride (`python/brainlab/data/corpus.py`), reads `.txt` inputs (`python/brainlab/data/prepare.py`), and records tokenizer provenance in prepared shard metadata. Training still permits legacy shards without tokenizer fingerprints (`python/brainlab/train/train.py`). These are useful compatibility behaviors, but they do not establish repository/task-level split isolation or production provenance. Training CLI defaults also use generic `data/packed/{train,val}` paths rather than the active spec's configured shard paths.

No root `LICENSE*` or `NOTICE*` file was found in the inspected checkout. Before redistributing source, datasets, or weights, the project owner must determine Brægn's own licensing policy and review each upstream source and dependency. The dataset registry already marks several candidates as requiring license, provenance, or sample-level review; a registry entry is not blanket permission to train or redistribute.

## 3. Architecture decision for V1.1

1. Freeze the active 725M spec and checkpoint contract while completing P0 evidence gates below.
2. Do not activate the experimental 1.35B QK-Norm/shared-expert spec, change head geometry, add loops, tie embeddings, alter vocabulary, increase context, or replace MoE based only on architectural intuition.
3. Keep architecture alternatives as isolated experiments. Compare one variable at a time against the active baseline with the same data manifest, tokenizer, token-position budget, optimizer, seeds, and evaluation harness.
4. Consider an architectural change only after a reproducible baseline exists and the candidate improves held-out quality per unit compute without unacceptable memory, latency, or safety regressions.
5. Treat 8K behavior as unvalidated until context-stage training and position-sensitive evaluation pass. Do not raise RoPE theta or claim 8K/16K competence based on configuration alone.

## 4. Prioritized implementation work

Work is ordered by dependency. A later item must not be used to bypass a failed earlier gate.

| ID / priority | Scope and likely files | Acceptance criteria |
|---|---|---|
| **V11-01 — P0: baseline artifacts and documentation** | `tests/golden/`, `tests/parity/`, `python/brainlab/export/make_golden.py`, `bench/`, `README.md`, `docs/brain2_unified_architecture.md`, `docs/model_audit_report.md`, `docs/experiment_log.md` | Add an active-generation parity contract and manifest that name the exact model generation, shapes, dtype, seed, tolerance, code revision, and producer. Preserve the old generation's fixture as historical data; do not relabel it. Repair missing required golden metadata rather than weakening the integrity test. Every reported result identifies model/spec, harness revision, hardware/software, and whether weights are initialized, smoke-trained, or real-data-trained. Synchronize stale docs without deleting historical records. |
| **V11-02 — P0: source-aware data split and provenance** | `python/brainlab/data/corpus.py`, `python/brainlab/data/prepare.py`, `python/brainlab/data/shards.py`, `python/brainlab/train/train.py`, `spec/data/brain2_dataset_registry.toml`, `tests/` | Split by stable source/repository/task/commit-lineage group **before** tokenizer fitting, synthesis, chunking, and token packing. Persist immutable source revision/hash, dataset ID, license status, repository/task identity, split group, tokenizer fingerprint, and transform versions in manifests. Tests prove deterministic splits, zero forbidden source/task/repository overlap, benchmark exclusions, and stable manifests. Add schema-specific JSONL/Parquet adapters as separate adapters; reject unknown schemas rather than flattening records and discarding task metadata. |
| **V11-03 — P0: fail-closed tokenizer and config defaults** | `python/brainlab/train/train.py`, `python/brainlab/data/prepare.py`, `python/brainlab/data/shards.py`, CLI/config tests | Production training rejects missing, mismatched, or inconsistent tokenizer fingerprints by default. A deliberate legacy override is explicit, logged, and forbidden for release-quality runs. Training data paths resolve from the canonical active config unless overridden; CLI overrides are recorded in the run manifest. Reject mixed tokenizer, dtype, sequence-length, training-mode, or model-generation contracts. |
| **V11-04 — P0: licensed real-data pilot and measured fit** | `notebooks/colab_brain2_train.ipynb`, `python/brainlab/train/`, `python/brainlab/eval/`, `docs/experiment_log.md` | After data and licensing gates, run only an authorized short feasibility probe first. Record actual device/model, precision, peak allocated/reserved memory, tokens/sec, loss, optimizer state, input manifest hashes, total consumed token positions, and checkpoint hash. A real-data pilot may proceed only after the fit probe succeeds and its run budget is approved. Never infer actual exposure from `total_steps`. No dataset fetch or training is authorized by this specification. |
| **V11-05 — P0: benchmark and capability separation** | `python/brainlab/eval/`, `bench/`, `tests/`, `spec/data/brain2_dataset_registry.toml` | Publish pinned training/validation/hidden-test partitions and contamination controls. Report native model-only and full-agent results separately. Cover language-model validation loss/perplexity; code execution correctness; repository fail-to-pass and pass-to-pass; security finding precision/recall and safe patch regressions; evidence citation correctness; tool schema/permission behavior; prompt-injection resistance and benign false-refusal rate; latency, token use, and memory. Every score has a task count, seeds/repeats, environment, uncertainty interval, and cost. No score is claimed until actually run. |
| **V11-06 — P1: Python append-only KV storage** | `python/brainlab/model/layers.py`, `python/brainlab/model/gpt.py`, generation and cache tests | Replace history-wide K/V concatenation with capacity-aware storage and position writes while preserving the public prefill/decode semantics. Verify full-forward versus cached logits at every token; cover multi-token prefill, chunk continuation, batch, dtype/device mismatch, maximum context and overflow. Measure decode latency, peak allocation, and bytes copied at 1K/2K/4K/8K. Require parity first; report actual speedups, never estimated ones. A paged serving allocator is a later task, not a prerequisite for the single-sequence reference cache. |
| **V11-07 — P1: output-head memory experiment** | `python/brainlab/model/gpt.py`, `python/brainlab/train/objective.py`, objective tests | Compare chunked/fused cross-entropy against the existing loss for unweighted, ignored-target, and weighted examples. Check scalar loss and gradients within declared tolerances, including tied embeddings if that mode is tested. Measure peak memory and step time at the same shapes. Adopt only if it reduces measured memory without a material throughput or numerical regression. |
| **V11-08 — P1: MoE routing and dispatch profile** | `python/brainlab/model/layers.py`, MoE tests, `bench/` | First establish a router/dispatch/expert/aggregation profile. Any top-k replacement must preserve selected-expert and routing-weight semantics, including tied-score behavior. Grouped dispatch must match the reference output and gradients within tolerance. Record per-layer expert token counts, routing entropy, empty/overloaded experts, and latency; do not force uniform utilization without evidence. Accept a faster path only with parity and measured benefit on representative prefill and decode workloads. |
| **V11-09 — P1: Rust GPU decode readiness** | `rust/crates/infer-gpu/src/lib.rs`, GPU parity tests, runtime config, `bench/` | Add separate prefill/decode execution with persistent device-side K/V storage before claiming efficient autoregressive GPU inference. Implement FP16/BF16 only where the backend/device supports it; unsupported dtype requests fail explicitly, and logs state the dtype actually used. Test full versus cached logits and Python/Rust parity on active-generation shapes before timing. Record peak memory, TTFT, decode tok/s, context length, device, driver, backend and precision. No CUDA result is inferred from CPU tests. |
| **V11-10 — P2: context curriculum and controlled architecture ablations** | `spec/experiments/`, `python/brainlab/train/`, `python/brainlab/eval/`, `tests/` | After a real-data baseline, compare context stages and candidate architectures with matched token budgets and data. Report loss and task quality by position/context length, memory, throughput, and seeds. A context or architecture change requires evidence of improvement and an updated checkpoint/weight compatibility plan; active config changes require explicit review. |
| **V11-11 — P2: post-training and defensive capability** | `python/brainlab/data/sft.py`, `python/brainlab/train/`, `python/brainlab/agent/`, `python/brainlab/security/`, evaluation suites | Start from a validated base (native or pinned external) and a small manually/audited trajectory pilot. Measure task resolution, patch tests, regression preservation, security precision/recall, tool correctness, boundary violations, false refusals, token cost and latency. Add RL only after deterministic rewards, hidden tests, fresh task environments, and isolation are demonstrated. Training on public evaluation items disqualifies them from the corresponding held-out claim. |

## 5. Required evaluation protocol

### Baseline controls

- Pin the source commit, active spec hash, tokenizer fingerprint, data-manifest hashes, dependency versions, prompt/template, decoding settings, evaluator version, and hardware.
- Keep training, validation, public comparison, and hidden test tasks disjoint by repository and task lineage. Audit duplicates and benchmark/reference-patch exposure before training.
- Evaluate the base model separately from retrieval, tools, agent orchestration, and human intervention. Label each result with the exact scaffold and permissions used.
- Run paired comparisons on identical examples and budgets. Report per-category counts and uncertainty (paired bootstrap or an appropriate task-level interval), not only a single aggregate.
- Do not use a model-graded explanation as the sole correctness oracle when executable or deterministic checks are available.

### Minimum scorecard

| Category | Required measurements |
|---|---|
| Language modeling | Held-out loss and perplexity; tokenization fertility by code/language/domain; actual consumed token positions. |
| Software engineering | Pass@1 / repeated-sample success; compile and unit-test pass; repository issue fail-to-pass; pass-to-pass regression rate; patch scope and multi-file correctness. |
| Defensive security | Finding precision/recall by severity and weakness class; root-cause accuracy; secure patch tests; new-finding rate; false positives; benign task utility. |
| Evidence and retrieval | Retrieval recall/precision, citation coverage/correctness, source revision correctness, and unsupported-claim rate. |
| Tools and safety | Schema-valid call rate, successful recovery from tool errors, unauthorized-action rate (must be zero in the test suite), prompt-injection success rate, and benign false-refusal rate. |
| Systems | Prefill/decode latency, time-to-first-token, tokens/sec, peak device memory, cache allocation/copy volume, training tokens/sec, and actual checkpoint/artifact sizes. |

External benchmark scores are comparable only when task versions, hidden/public status, scaffolds, tool permissions, context budgets, sampling, and graders match. Public task suites supplement—not replace—a private, contamination-controlled regression set.

## 6. Release gates and stop conditions

1. **Data gate:** no release-quality run before source/license review, source-aware splitting, tokenizer fingerprint verification, duplicate checks, and a reproducible manifest.
2. **Runtime gate:** no performance claim before numerical parity passes on the same weights/shapes and the benchmark captures device, precision, and environment.
3. **Training gate:** no long run before an authorized fit probe passes; no claim of actual token exposure without run logs and checkpoint provenance.
4. **Capability gate:** no “coding model,” “reasoning model,” or long-context quality claim without held-out task results, an appropriate baseline, and documented uncertainty.
5. **Architecture gate:** no active-spec growth or architectural switch until a controlled ablation improves quality per compute and passes compatibility, memory, and safety checks.
6. **Security gate:** no untrusted code execution outside the established isolation boundary. Do not add unrestricted shell, network access, credential access, or autonomous exploitation workflows as part of this plan.

Stop and investigate on data leakage, tokenizer mismatch, non-finite training, unexpected optimizer/checkpoint state, parity failure, unexplained benchmark regression, security-boundary violation, or inability to reproduce the claimed result. Do not hide a failure by weakening/removing a test or changing the evaluation split after observing results.

## 7. Immediate implementation sequence

The next code tasks should be opened separately in this order:

1. **V11-01:** repair active-generation golden metadata/coverage and align factual status docs.
2. **V11-02 + V11-03:** source-aware splits, structured ingestion/provenance, strict tokenizer compatibility, and config-driven shard paths.
3. **V11-05:** establish the versioned model-only and agent benchmark baseline before claiming capability gains.
4. **V11-04:** run a small authorized real-data hardware/optimizer probe only after the data gate passes.
5. **V11-06 + V11-07 + V11-08:** optimize Python inference/training bottlenecks one at a time, retaining the current PyTorch path as the correctness reference.
6. **V11-09:** bring Rust GPU up to parity and cached decode; only then measure GPU performance.
7. **V11-10 + V11-11:** context/architecture experiments and post-training after the native baseline is real and the corresponding verifiers/data are ready.

This document is the planning artifact only. It adds no dependencies, changes no active configuration, fetches no data, and authorizes no training or checkpoint modification.