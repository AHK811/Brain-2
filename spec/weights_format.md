# Weights format

Brain-2 generations use one single-file [safetensors](https://huggingface.co/docs/safetensors) checkpoint. Every backend in this repo loads the same file. The historical 640M tensor table below is retained for checkpoint compatibility; the active 725M tensor layout is specified in the addendum at the end of this document.

`brainlab.spec_version` is `"2"`. A version-1 file is not a version-2 file: the qkv row count, the head layout, the existence of `lm_head.weight` and the expert naming all changed, so a loader rejects the version rather than guessing.

## Rules that are not negotiable

1. **No biases anywhere.** Norms and routers are the only tensors with a leading dimension below `d_model`.
2. **Every 2-D tensor is `[out, in]`, row-major.** A linear layer computes `y[o] = sum_i x[i] * W[o*in + i]`, which is PyTorch `nn.Linear` semantics (`x @ W.T`). A backend that wants `x @ W` must transpose at load time, not at inner-loop time.
3. **Fused QKV, grouped.** One `[d_model + 2*kv_dim, d_model]` matrix per layer, laid out as all `q` rows, then all `k` rows, then all `v` rows. With `d_model = 1024`, `kv_dim = 256` the row blocks are `0..1023`, `1024..1279`, `1280..1535`. Row `d_model + j` is key head weight `j`.
4. **Head layout is `[B, T, H, hd]` after reshape**, heads interleaved inside the row, i.e. `q[t, h*head_dim + c]`. Query heads number `n_heads = 16`; key and value heads number `n_kv_heads = 4`, so query head `q` reads KV head `q / (n_heads / n_kv_heads)`. A backend that treats the qkv row blocks as three equal blocks is wrong.
5. **RoPE uses the split-half convention** with `cos`/`sin` of length `head_dim`; never store rope tables in the checkpoint, they are derived from `context_len` and `rope_theta`.
6. **Embeddings are untied.** `lm_head.weight` is present and is not `token_emb.weight`. The logits are `x @ lm_head.weight.T`.
7. **Sparse experts are named by index.** `layers.<i>.experts.<e>.mlp_gate.weight` with `e` in `0..n_experts`. A dense model (`n_experts = 1`) uses `layers.<i>.mlp_gate.weight` and stores no router.
8. **Layer and expert indices are 0-based, ascending**, and `layers.0` is closest to the embedding.

## Tensor table

`d = 1024`, `kv = 256`, `qkv = 1536`, `h = 1344`, `V = 32768`, `L = 16`, `E = 8`. `dtype` is the on-disk type when `--dtype f32`; `f16` exports use the same names and shapes with `F16`.

| name | shape | dtype | count |
|---|---|---|---|
| `token_emb.weight` | `[V, d]` | `F32` | 33554432 |
| `lm_head.weight` | `[V, d]` | `F32` | 33554432 |
| `layers.0..15.attn_norm.weight` | `[d]` | `F32` | 1024 each |
| `layers.0..15.attn_qkv.weight` | `[qkv, d]` | `F32` | 1572864 each |
| `layers.0..15.attn_proj.weight` | `[d, d]` | `F32` | 1048576 each |
| `layers.0..15.mlp_norm.weight` | `[d]` | `F32` | 1024 each |
| `layers.0..15.mlp_router.weight` | `[E, d]` | `F32` | 8192 each |
| `layers.0..15.experts.0..7.mlp_gate.weight` | `[h, d]` | `F32` | 1376256 each |
| `layers.0..15.experts.0..7.mlp_up.weight` | `[h, d]` | `F32` | 1376256 each |
| `layers.0..15.experts.0..7.mlp_down.weight` | `[d, h]` | `F32` | 1376256 each |
| `final_norm.weight` | `[d]` | `F32` | 1024 |

Total stored parameters: `637,699,072`. `spec/model_config.toml` declares the budget `640000000` with tolerance `0.02`; `brainlab.spec.config.ModelSpec.validate()` fails the build if the count drifts outside it. Every name and shape in this table is derived from the same `ModelSpec.tensor_shapes()` the loader uses, so the table, the file and the check cannot drift apart.

Only `experts_per_token = 2` of the 8 experts run per token, so stored parameters and per-token FLOPs are different numbers; the active count is `241,337,344`. A benchmark that reports utilization against `637,699,072` overstates the work a token actually does; use the active-parameter count from the workload table.

## `__metadata__`

safetensors reserves a metadata map. It must contain exactly these string keys:

| key | value |
|---|---|
| `brainlab.spec_version` | `"2"` |
| `brainlab.name` | `"brainlab-moe-640m"` |
| `brainlab.config_json` | compact JSON of the `[model]`-equivalent dict from `spec/model_config.toml` |
| `brainlab.param_count` | decimal integer string, must equal the shape sum |
| `brainlab.source` | `"python/brainlab/export/to_safetensors.py"` |
| `brainlab.producer_versions` | JSON of `{"torch": ..., "safetensors": ...}` |

A loader rejects the file if `param_count` disagrees with the shapes it reads, or if `config_json` disagrees with `spec/model_config.toml`. Silent config drift is the cheapest way to make every parity number meaningless.

## Forward pass contract

For a token batch `ids` of shape `[B, T]` with `T <= context_len`:

```
x = token_emb[ids]                          # [B,T,d]
for i in 0..L:
    x = x + attn(rmsnorm(x, attn_norm[i]), i)     # rope on q,k; scale = head_dim**-0.5; gqa sdpa
    x = x + moe(rmsnorm(x, mlp_norm[i]))          # top-2 of 8 swiglu experts, softmax over the two scores
x = rmsnorm(x, final_norm)
logits = x @ lm_head.weight.T               # [B,T,V]
```

`rmsnorm` is exactly:

```
x32 = float32(x)
y   = x32 * rsqrt(mean(x32^2, axis=-1) + eps)
out = cast(x32_ish * float32(weight), input_dtype)
```

The variance is a plain mean of squares in **fp32**, never a sum in fp16, and never `1e-5` when the spec says `1e-6`.

The router is also fp32, always: `scores = x_fp32 @ router.T`, the top `experts_per_token` chosen by a **stable descending** sort of those scores, the gate weights a softmax over the selected scores only. Ties therefore break by expert index, which is what lets a second backend reproduce the first one's routing bit for bit. The load-balancing auxiliary loss is a training-only quantity and never enters `logits`.

## Raw bridge format

Mojo and the CUDA bench do not parse safetensors, and there is no mature direct Mojo-to-Rust bridge, so they exchange plain arrays with Python. `python/brainlab/export/raw_io.py` writes, per workload:

```
<out_dir>/<name>.f32.bin     # C-contiguous little-endian float32
<out_dir>/<name>.f16.bin     # IEEE754 binary16, same layout
<out_dir>/manifest.json      # {"name": {"dtype": "f32", "shape": [rows, cols], "nbytes": ...}}
```

The manifest is for Python; native binaries receive paths, row counts and widths as argv. Byte order is always little-endian, alignment is always 16-byte on read (`posix_memalign` / `std::alloc` with `Layout`), and no file contains a header.

## Golden tensors

`python/brainlab/export/make_golden.py` writes `tests/golden/<op>_<dtype>.safetensors` from `seed = 1234`. Each file holds the inputs under `x`, `w`, ... and the PyTorch fp32 reference output under `y`. They are gitignored because a single `4096x1024` fp32 triple is 50 MB; regenerate with `just golden`. Generation is seeded and deterministic, so a regenerated file is byte-comparable to the one that produced a published number.

The `forward_*` goldens are the only tensors that pin the grouped-head, untied, sparse-expert model end to end: they hold `ids` and the fp32 `logits` from the same `model.safetensors` the native backends load. Their recorded `brainlab.flops` is **operation-aware**, not a parameter count times two, and every file's metadata states the definition it was computed under:

```
flops(B, T) = B * ( 2 * T * forward_matmul_param_count
                    + 2 * n_layers * n_heads * head_dim * T * (T + 1) )
```

with the measurement contract: forward-only (no backward), logits for **all** `B x T` positions, one multiply-accumulate counted as 2 FLOPs, causal triangle over `T`, and only `experts_per_token` of `n_experts` experts routed. `forward_matmul_param_count` counts the projections a token actually multiplies through — attention `qkv` + `proj`, the routed experts, the router, and the output head — and deliberately **excludes** the input embedding table, because an embedding lookup gathers one row and performs no matrix multiply. For `brainlab-moe-640m` that is `207,749,120` parameters, i.e. `415,498,240` FLOPs/token of linear work, plus `2*n_layers*n_heads*head_dim*(T+1)` of attention work: `16,809,984` at `T = 512` (`432,308,224`/token), `33,587,200` at `T = 1024` (`449,085,440`), `134,250,496` at `T = 4096` (`549,748,736`).

Three counts stay separate and all three are written into every golden record: `brainlab.params_stored` (`637,699,072`), `brainlab.params_active` (`241,337,344`, the architecture's per-token active-parameter statistic, which *includes* both embedding tables) and `brainlab.params_matmul` (`207,749,120`, the compute-accounting basis). Using `params_active` for FLOPs overstates linear work by `2 * vocab_size * d_model` per token; using `params_stored` overstates it by the inactive experts. `brainlab.traffic_bytes` for `forward` is an **estimate** — active weights streamed once plus per-row logits and hidden I/O — because real traffic depends on tiling, batching, expert reuse and caching; measured traffic comes from the profiler, not from this field.

Each record also carries `brainlab.attention` (`16q/4kv/hd64` for the baseline) and `brainlab.experts` (`top2-of-8`). That is required, not decorative: `spec/experiments/brain2_moe_640m_h32.toml` (`32q/8kv/hd32`) produces the identical `1536` fused-QKV rows, identical stored/active/matmul parameter counts, identical KV width and identical forward FLOPs, so no tensor shape, parameter count or arithmetic cost in a golden can distinguish the two configurations. `tests/parity/test_golden_integrity.py` fails if a record's declared layout disagrees with the live spec, and `tests/test_attention_variants.py` pins the ambiguity itself.


## Active Brain-2 725M generation addendum

This addendum supersedes the historical 640M-specific tensor table above for the active generation. The prior `brainlab-moe-640m` specification remains archived and loadable; it is not compatible with the active 725M checkpoint shapes.

Active configuration:
- Residual width: 1,024; 16 layers.
- Query heads: 48; KV heads: 12; head dimension: 32.
- Query projection width: `q_dim = 48 * 32 = 1,536`; KV width: `kv_dim = 12 * 32 = 384`.
- Fused QKV width: `q_dim + 2 * kv_dim = 2,304`.
- Attention output projection shape: `[d_model, q_dim] = [1024, 1536]`.
- Vocabulary size: 65,536 (IDs 0–65,535, compatible with uint16 storage).
- Maximum context: 8,192 tokens.
- Stored parameters: 725,779,456; active parameters/token: 329,417,728; linear matmul parameters: 262,275,072.

The current generation's per-layer attention tensors are `attn_qkv.weight [2304, 1024]` and `attn_proj.weight [1024, 1536]`. Query rows precede the 384 key rows and 384 value rows. The 48 query heads are grouped in fours over the 12 KV heads.

The model also adds a training-only router z-loss, `mean(logsumexp(router_logits)^2)`, weighted by `router_z_loss_coef` in addition to the existing load-balancing auxiliary loss. Older 640M metadata that lacks this field defaults it to zero. Neither auxiliary term is used during inference.

The larger vocabulary requires a newly trained 65,536-entry tokenizer and regenerated data shards. The context capacity is 8,192, but the starter training sequence remains shorter until staged long-context training and an actual GPU memory fit test pass. No 8K quality or T4 fit result is implied by this configuration. The configured 8,000-step, 1,024-token, 32-accumulation schedule represents 262,144,000 token positions only if completed; it is not an observed exposure count. No packed shards or trained checkpoint artifacts were found in the checked paths during this review.

## Experimental 1.35B shared-expert generation

`spec/experiments/brain2_moe_1p35b_qknorm_shared.toml` is an experimental Python architecture, not the active generation. It uses `d_model = 1280`, 24 layers, 20 query heads / 4 KV heads / `head_dim = 64`, 12 routed experts plus one always-active shared expert, QK-RMSNorm before RoPE, 65,536 vocabulary entries and an 8,192-token maximum context. Its current auxiliary and router z-loss terms remain enabled; auxiliary-loss-free dynamic bias balancing is not implemented.

For `mlp_hidden = 896`, the spec computes 1,336,058,112 stored parameters, 510,304,512 active unique parameters per token, and 426,352,640 forward linear-matmul parameters. These values are exact architecture accounting, not training or capability results. The active 725M generation and its 1,024-token training sequence are unchanged. This experimental format is currently supported by Python model construction, checkpoint conversion and tests only; Rust CPU/CUDA loading and parity are not supported or validated yet. Do not use it to create a deployable checkpoint until Rust support and cross-backend parity tests are added.

The experiment adds `layers.<i>.attn_q_norm.weight`, `layers.<i>.attn_k_norm.weight`, and `layers.<i>.shared_expert.mlp_{gate,up,down}.weight`. Q and K are independently RMS-normalized over `head_dim` before split-half RoPE. The shared expert output is added to the softmax-weighted top-2 routed expert outputs on every token.
