# Brain-2 recurrent-core research track

Status: experimental implementation; not a replacement for the canonical Brain-2 model.

## Research basis

1. Deng et al., "LT2: Linear-Time Looped Transformers" (2026).
   https://arxiv.org/abs/2605.20670
   Motivation: parameter-shared recurrent depth paired with linear, sparse, or
   hybrid token mixers. Repeating full softmax attention retains quadratic
   token-mixing cost.

2. Csordas et al., "MoEUT: Mixture-of-Experts Universal Transformers" (NeurIPS 2024).
   https://proceedings.neurips.cc/paper_files/paper/2024/file/321387ba926b8e58d3591c0aeb52ffc2-Paper-Conference.pdf
   Motivation: combine depth recurrence and sparse expert computation while
   confronting the parameter-to-compute trade-off.

3. Behrouz et al., "Titans: Learning to Memorize at Test Time" (NeurIPS 2025).
   https://arxiv.org/abs/2501.00663
   Motivation: separate short-term attention from learned long-term neural
   memory. This is a follow-on research direction, not implemented in R1.

4. "Can Looped Transformers Learn to Implement Multi-step Gradient Descent for
   In-context Learning?" (ICML 2024).
   https://sanjivk.com/LoopedTransformersGradDescent_ICML24.pdf
   Motivation: study the algorithmic expressivity of recurrent depth.

## R1 implementation

python/brainlab/model/recurrent.py introduces LoopedTransformerLM.

- spec.n_layers denotes effective execution depth.
- n_unique_cells denotes independently parameterized Transformer blocks.
- Each unique cell is executed spec.n_layers // n_unique_cells times.
- Learned per-iteration embeddings condition the shared cell.
- Per-channel sigmoid residual gates control each iteration's update.
- The existing GQA, RoPE, RMSNorm, and MoE implementation is reused.
- KV cache entries are stored per execution, not per unique cell.
- The existing TransformerLM and canonical spec/model_config.toml remain untouched.

## Deliberate limitations

R1 is a correctness-first recurrent baseline, not yet an LT2 reproduction:
- It still uses the existing full causal softmax attention.
- It does not yet implement linear attention, sparse attention, or Titans memory.
- It uses a fixed recurrent schedule; adaptive halting is deferred.
- It does not load or convert existing 16-layer checkpoints.
- It does not claim lower latency or improved model quality.

## Required next experiments

1. Run unit tests, cached-vs-uncached parity, and gradient checks.
2. Compare parameter counts for 16 unique blocks versus 4 unique cells at
   identical effective depth and width.
3. Add a benchmark reporting peak VRAM, training tokens/s, inference tokens/s,
   time-to-first-token, and validation loss.
4. Add a hybrid token mixer behind a stable interface; evaluate linear and
   sparse variants independently before combining them.
5. Only then consider checkpoint conversion, adaptive compute, or a new
   canonical model generation.

## Acceptance criteria

Do not promote R1 to the active model unless it:
- passes numerical and cache-parity tests;
- trains without recurrent-state or gradient instability;
- improves parameter efficiency at matched validation quality, or improves
  validation quality at matched compute;
- has measured end-to-end inference and training performance on target hardware.
