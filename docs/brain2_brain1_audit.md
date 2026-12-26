# Brain-1 baseline audit before Brain-2 development

Audit date: 2026-12-26. Scope: uploaded Stack v3.1 Colab notebooks and public Brain-1 source repository. No live Google Drive mount, Colab runtime, or local checkpoint was provided.

## Evidence status

The uploaded repaired and original notebook files are source-only: 35 cells each, no executed code cells, no saved outputs. This means the notebooks prove the intended collection and training procedure, not that the full run completed. The public Brain-1 repository contains source/configuration and tests, but no tracked full training checkpoint or corresponding `train_log.jsonl`. The actual Drive checkpoint, run log, and final export are required for a checkpoint-level audit.

## Model configuration

- Brain-1: 104,882,688 parameters (approximately 105M).
- Decoder-only causal Transformer, 8 blocks, width 512.
- Grouped-query attention: 8 query heads, 2 KV heads, head dimension 64.
- Sparse MoE: 4 experts, top-2 routing; SwiGLU hidden width 1,344.
- Vocabulary 32,768; context length 4,096; byte-level BPE.
- FP16 compute with FP32 master parameters and gradient scaling on T4-class hardware.
- Muon for 2-D block matrices, AdamW for embeddings, router parameters and norm gains.

The notebook runtime configures micro-batch 1, gradient accumulation 32, and sequence length 1,024: 32,768 input tokens per optimizer update. The repository TOML has its own defaults; the exact runtime command and JSONL config record should be treated as the source of truth for a particular run.

## Data pipeline assessment

The notebook targets at least 2.5B training tokens and about 10M validation tokens from The Stack v3.1. It pins a dataset revision at runtime; applies permissive-license classification plus non-empty detected license metadata; excludes vendor/generated and disallowed file types; uses a 2MB file cap; deduplicates exact file bodies with SHA-256; and assigns repositories to splits using a deterministic SHA-256 bucket of `repo_path`.

Shard manifests use `uint16`, store tokenizer provenance and the standard pretraining mode, and deliberately leave `source_files` empty. File-level provenance is in the separate `stack-v3-2p5b-provenance.jsonl`, with each accepted file recording split, repository path, commit, file path, content ID, body hash, language, license metadata, and size. The collection report stores dataset revision, split token counts, shard counts, accepted-file count and tokenizer provenance.

Risks and checks still needed:
- License classifiers can be wrong; retain source attribution and review redistribution rights.
- The secret filter is pattern-based and will miss some credentials. Run a dedicated secret scanner on the corpus and remove any findings before public redistribution.
- Check PII, malware-sample contamination, generated code and benchmark leakage separately.
- Validate repository-level split consistency from the external provenance JSONL; do not infer it from shard `source_files`.
- Compute a held-out full validation perplexity, then evaluate code tasks on repository-disjoint benchmarks.

## Training implementation strengths

The code includes gradient accumulation, FP16 GradScaler, finite-gradient checks, global gradient clipping, a WSD learning-rate schedule, independent in-training tracking and model-selection windows, checkpoint state, resume configuration checks, and an exported safetensors format. The in-training windows are subsets; they are not a substitute for the full validation pass.

## Training evidence not established

The notebooks in the upload have no outputs or executed state. No step number, throughput, loss curve, completed-token count, validation perplexity, T4 memory peak or successful final checkpoint can be confirmed from those files. Treat all such numbers as unknown until the actual runtime artefacts are supplied.

## Decision for Brain-2

Do not overwrite or resume Brain-1 using Brain-2 configuration. Keep Brain-1 as the compact code specialist and experimental baseline. Brain-2 can reuse the same tokenizer and packed Stack corpus only after comparing tokenizer provenance exactly and auditing the external per-file split provenance. Brain-1's 512-wide weights are not shape-compatible with Brain-2's 1,024-wide tensors; use behavioral distillation or new SFT data rather than pretending the checkpoints can be merged.
