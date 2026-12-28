# Brain-2 48-head / 8K-context / 64K-vocabulary upgrade

The active native generation is a new specification; the earlier 640M checkpoint definition remains frozen.

| Property | Previous | New |
|---|---:|---:|
| Residual width | 1,024 | 1,024 |
| Layers | 16 | 16 |
| Query heads | 16 | **48 (3×)** |
| KV heads | 4 | 12 |
| Head dimension | 64 | 32 |
| Query projection width | 1,024 | 1,536 |
| KV projection width | 256 | 384 |
| Vocabulary | 32,768 | **65,536** |
| Context capacity | 4,096 | **8,192** |
| Stored parameters | 637,699,072 | **725,779,456** |
| Active parameters/token | 241,337,344 | **329,417,728** |
| Linear matmul parameters | 207,749,120 | **262,275,072** |

The query width is independent of residual width. (48\times32=1,536) query channels are projected from and back into the 1,024-wide residual stream by the output projection. QKV output width is 2,304: 1,536 Q + 384 K + 384 V. This is an actual 48-head attention implementation. The 12 KV heads preserve a 4:1 query-to-KV ratio.

## Tokenizer and context

65,536 vocabulary entries use IDs 0–65,535 and fit uint16 shards. The Python spec validator now accepts size 65,536, and packing checks every input ID before casting to prevent silent overflow. This generation uses a new tokenizer path and new dataset paths; the old 32K tokenizer and packed shards must not be reused.

The model's maximum context is 8,192. The default starter batch remains at a short sequence length for hardware feasibility. An 8K architectural limit does not prove 8K reasoning quality: train with a staged 1K→2K→4K→8K context curriculum and test long-document retrieval, position sensitivity, and cache/full-forward parity at each stage before claiming full-window capability.

## Reliability algorithms

- Scaled dot-product attention with grouped-query KV reuse.
- RMSNorm and RoPE.
- Top-2 MoE routing, deterministic tie-breaking and no expert-capacity token dropping.
- Load-balancing auxiliary loss plus a separately weighted router z-loss (mathbb{E}[\log\sum_i e^{z_i}]^2).
- Hybrid Muon + AdamW reference optimization; AdamW, Adam, SGD and RMSprop ablations.
- Gradient clipping, FP16 scaler/nonfinite checks and atomic optimizer stepping.
- WSD learning-rate scheduling and source-disjoint validation/selection sets.
- Per-head entropy and projection-contribution diagnostics for offline investigation.

No single component guarantees reliability. Validate through multi-seed ablations, router telemetry, stable loss/gradient curves, exact tokenizer fingerprints, regression tests, secure coding benchmarks and multi-file repository task completion.

## KV-cache sizing

Each token stores one key and one value per layer, each with width (n_{kv} \times d_{head} = 12 \times 32 = 384). At 16 layers and 8,192 positions, the per-sequence cache contains:

[
2 \times 16 \times 8192 \times 384 = 100,663,296 \text{ values}
]

That is approximately **192 MiB in FP16** or **384 MiB in FP32 per cached sequence**, before allocator overhead and runtime scratch buffers. The prior 4-KV-head / 4,096-context generation required approximately 64 MiB in FP16, so the active cache is 3× larger. KV storage scales with KV heads and context length, not with all 48 query heads.

This is a cache-only estimate. It excludes model weights, logits, activations, batching, CUDA workspaces and allocator fragmentation. Measure the actual inference/training peak on the target device; the estimate is not a T4 fit guarantee.

## Hardware and checkpoint compatibility

FP32 weights are approximately 2.70 GiB; FP16 weights approximately 1.35 GiB, excluding gradients, optimizer state, activations and cache. An 8K sequence is substantially more demanding than a 1K sequence. Run a measured one-step GPU fit probe before selecting microbatch/sequence settings; no T4 8K fit is claimed.

The prior 640M checkpoint is not compatible with this generation: QKV projections, attention output projections, embedding rows and LM-head rows differ. Start a new native checkpoint from this generation or use a compatible external pretrained base through the separate adapter backend. Brain-1 remains untouched.


## Tokenizer preparation

The 64K generation requires a new tokenizer with the v2 control-token suffix. Train it from training-only licensed corpus text using Rust `train-bpe --vocab-size 65536 --control-tokens`, then prepare fresh train/validation shards. The legacy tokenizer trainer default remains v1 for archived compatibility. Do not reuse Brain-1 32K IDs or packed shards.
