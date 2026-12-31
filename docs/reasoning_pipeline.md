# Reasoning and Verification Pipeline

## Architecture and ownership

```text
python/brainlab/data/sft.py                 structured cold-start examples and weighted packing
python/brainlab/train/train.py              existing BrainLab trainer, dtype selection, grad checkpointing
python/brainlab/train/grpo.py                GRPO group advantages, token log-probs, optimizer update
python/brainlab/eval/reasoning_runtime.py    bounded Python JSON-lines client
rust/crates/reasoning-runtime/src/lib.rs     deterministic checks and concurrent candidate router
rust/crates/reasoning-runtime/src/main.rs    loopback-only Tokio verifier service
tests/test_reasoning_posttrain.py            formatter, objective, optimizer, and protocol tests
```

Python remains responsible for model autograd, SFT, optimizer state, rollout orchestration, and reward batching. Rust handles deterministic low-latency validation, bounded local IPC, and inference candidate selection. Moving gradient training into Rust would add substantial complexity without making GPU tensor training faster; using Rust for the runtime is the more useful boundary. Performance improvement is a hypothesis to benchmark, not an assumed result.

The protocol is HTTP `POST /verify` with a JSON body on `127.0.0.1:8787`. It has bounded request lines/headers and a 64 KiB request/response cap, a five-second connection deadline, a 32-connection limit, and rejects non-loopback bind addresses. Retrieved content and completions are plain untrusted strings; the verifier does not interpret them as commands.

## Structured cold-start SFT

`format_reasoning_example(problem, reasoning_trace, final_answer, verification_trace)` creates user and assistant messages with `<think>`, `<verify>`, and `<answer>` sections. If no independent check is provided, the formatter says so instead of manufacturing a verification claim. `encode_chat` masks the user prompt, applies the configured thought-span weight only to the reasoning text, and keeps assistant verification/answer spans trainable. `pack_chats` and the existing weighted-shard writer feed these examples into the BrainLab trainer.

The tags are intentionally encoded as ordinary tokenizer text, not newly allocated special IDs. The current tokenizer has a fixed serialized vocabulary and the model spec fixes both embedding and output dimensions; adding token IDs without a coordinated tokenizer/checkpoint/spec/Rust migration would make existing checkpoints incompatible. No embedding resize is needed for the byte/BPE text representation. A future dedicated-token migration must append IDs, preserve every old row in both embedding/output matrices (including tied weights), update tokenizer provenance and `vocab_size`, and prove Python/Rust ID parity before checkpoints are accepted.

Example data preparation:

```python
from pathlib import Path

from brainlab.data.sft import encode_chat, format_reasoning_example
from brainlab.spec.config import load_model_spec
from brainlab.tok.reference import Tokenizer
from brainlab.train.objective import ObjectiveConfig

tokenizer = Tokenizer.load(Path("data/tokenizer"))
example = format_reasoning_example(
    "What is 17 times 6?",
    "Split 17 into 10 and 7; multiply each part and add.",
    "102",
    "10*6 + 7*6 = 60 + 42 = 102.",
)
spec = load_model_spec()
ids, weights = encode_chat(
    example,
    tokenizer,
    ObjectiveConfig(thought_weight=spec.thought_weight),
)
assert len(ids) == len(weights)
```

Training uses the repository's own `brainlab.train.train` path, not Hugging Face TRL's `SFTTrainer`: Brain-2 is a custom model/checkpoint/training implementation, and TRL integration is not present. That trainer already exposes `--dtype` and `--grad-ckpt`; request `--dtype bf16` only on supported hardware. For example, the current trainer rejects BF16 on a T4 and selects/requires FP16 there. Start with a small data-backed smoke run and keep existing checkpoint safeguards; this document does not start training.

## GRPO update and distillation

`group_relative_advantages` accepts a `[prompt_count, group_size]` floating tensor and normalizes within each prompt using population standard deviation. Flatten that result in the same completion order as the sampled responses. `response_log_probs` does causal shifting and returns a response-only mask. `grpo_loss` applies the clipped token policy ratio and a nonnegative `k3` estimate of KL to the frozen reference policy. `grpo_update` runs one optimizer step; callers own grouped sampling, verifier calls, old-policy log-probability snapshots, batching, and checkpointing.

```python
import torch

rewards = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
advantages = group_relative_advantages(rewards).reshape(-1)
# input_ids: [prompt_count * group_size, padded_sequence_length]
# response_mask is bool with prompt and padding positions false.
update = grpo_update(
    policy_model,
    frozen_sft_reference,
    optimizer,
    input_ids,
    old_policy_log_probs,
    advantages,
    response_mask,
)
```

Rewards with no within-group variance produce zero advantages; the caller should log this and avoid wasting updates on all-tied groups. Keep the SFT reference frozen and the reference KL active. Do not mix verifier failures, transport errors, or timeouts into a numeric reward as though they were incorrect answers; record them separately and retry or drop the rollout according to a declared policy.

For distillation, use teacher completions only after independently validating the final answer and provenance, then pass the accepted triples through `format_reasoning_example` and the same weighted SFT pipeline. This reuses the supervised path and avoids unstable exploration on a tiny model; it does not imply the teacher's free-form rationale is ground truth.

## Rust verifier and runtime

Run the local service from the repository root:

```text
cargo run --manifest-path rust/Cargo.toml -p brainlab-reasoning-runtime --bin brainlab-reasoningd -- 127.0.0.1:8787
```

The Python caller uses `brainlab.eval.reasoning_runtime.verify_completion(...)`. Completions must have exactly one each of `<think>...</think>`, `<verify>...</verify>`, and `<answer>...</answer>` in that order. The deterministic reward is format shaping plus exact normalized/numeric arithmetic matching when an expected answer is supplied. Numeric equivalence uses a small bounded arithmetic parser, not Python `eval`; phrase constraints are literal answer checks.

This crate deliberately does **not** compile or execute generated code and does not claim to be an OS sandbox. The repository has no configured isolated worker, container policy, or resource-limited execution boundary. Never run model-generated source in a host subprocess. A code-test reward requires a separately approved isolated worker (for example, a locked-down ephemeral container/VM with no credentials or network, a read-only source mount, CPU/memory/process/time limits, and a narrow result protocol); only its trusted test outcome should be sent to a reward adapter. General symbolic logic checking is also not implemented by the arithmetic/phrase checks.

The router's `CandidateGenerator` trait is the integration seam for an actual Rust model backend. It invokes independent generations concurrently with `spawn_blocking`. The current `budget_for` uses caller-declared difficulty: easy uses 1 candidate/at most 64 new tokens, medium 3/192, hard 6/512, all capped by the caller. This is a fixed policy, not a trained/calibrated difficulty predictor. Self-consistency selects the modal normalized answer among well-formed candidates; Best-of-N ranks by verifier reward and then provider-supplied model score. Without an answer key or a calibrated verifier, model likelihood is not a correctness signal.

## Existing looped model and Prelude/Core/Coda status

The checked-in Brain-2 model already has `core_loops`: it repeats the **entire transformer stack** and uses separate KV entries for each pass. It does not implement a Prelude → shared middle Core → Coda partition, a per-loop step embedding, or `hidden + prelude_out` injection. Replacing the current whole-stack loop would require coordinated Python training, checkpoint/spec accounting, Python cache semantics, and Rust CPU/GPU inference parity. This implementation therefore leaves that architecture untouched and does not present repeated layers as a demonstrated reasoning gain.

Recommended next experimental change: add explicit `prelude_layers`, `core_layers`, `coda_layers`, and bounded `num_loops` to a versioned experiment spec; execute Prelude and Coda once, share only Core weights, inject the Prelude state at each loop, and learn a loop-step embedding. Design KV storage by `(core_layer, loop_index)` and test prefill-vs-token decode parity in Python, Rust CPU, and Rust GPU before using any checkpoint. Compare against both single pass and the existing whole-stack loop at matched token/compute budgets; do not make it the active config without quality and memory evidence.

## Scale-specific path

- **Tiny/small models (<1B):** prioritize licensed teacher-distilled traces, narrow deterministic answer checks, and short SFT before RL. Start with small rollout groups and low token budgets; use a frozen reference only after verifying memory, or investigate parameter-efficient/reference-log-probability strategies separately. Report correctness, calibration, refusal behavior, tokens, latency, and reward-verifier agreement. On an NVIDIA T4 use FP16, not BF16, and use gradient checkpointing/accumulation from the existing trainer.
- **Large models (>7B):** use high-quality verified SFT first, then GRPO only on tasks with reliable answer checks; consider process verifiers and multi-stage reward validation. Expect to need multi-GPU/sharded training and reference-policy memory planning. This repository does not yet provide distributed GRPO orchestration, a validated code sandbox, or an integrated candidate generator, so those are explicit follow-up engineering projects, not current capabilities.

## Validation and known boundaries

Focused Python checks cover formatting/masks, group advantages, clipping/KL math, a real optimizer update against a frozen reference, client protocol bounds, and the existing reasoning-state tests. Rust unit tests cover parser/reward/budget/router logic, but on this Windows machine only the GNU target is installed and its toolchain lacks `dlltool.exe`, so Rust compilation/tests are blocked before source compilation. Rust formatting is checked for the new package independently. No RL run, training run, performance benchmark, code-execution test, or Prelude/Core/Coda model integration is claimed.