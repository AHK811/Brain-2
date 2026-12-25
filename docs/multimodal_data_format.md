# Brain-2 multimodal data contract

**Format:** `brainlab-multimodal-source` v1 → `brainlab-multimodal-features` v1  
**Purpose:** keep raw media, encoder features, token sequences, provenance, and train/validation splits separate.

## 1. Source manifest

The source manifest is UTF-8 JSONL. The first line is a format header:

```json
{"format":"brainlab-multimodal-source","version":1}
```

Every subsequent line is one example. Required fields:

- `id`: unique non-empty record ID.
- `split`: `train`, `val`, or `test`.
- `input_ids`: Brain tokenizer token IDs.
- `targets`: aligned next-token labels; use `-1` for ignored positions.
- `source`: `dataset`, `license`, and `source_id` strings.
- At least one of `image_path` or `audio_path`, relative to the source root.

Optional `loss_weights` is a finite, non-negative list aligned with `input_ids`.

Example image record:

```json
{"id":"issue-0001","split":"train","input_ids":[101,204,305],"targets":[204,305,409],"source":{"dataset":"licensed-screenshots-v1","license":"CC-BY-4.0","source_id":"project-42"},"image_path":"images/issue-0001.png"}
```

Example audio record:

```json
{"id":"speech-0001","split":"train","input_ids":[101,202,303],"targets":[202,303,404],"source":{"dataset":"licensed-speech-v1","license":"CC-BY-4.0","source_id":"speaker-session-42"},"audio_path":"audio/speech-0001.wav"}
```

Token IDs must already use the exact tokenizer associated with the base model. Every record must include at least one target other than `-1` with a positive loss weight; a record without supervised tokens is rejected. Do not put raw image/audio bytes in the packed `uint16` text-token shards.

## 2. Feature manifest

Run:

```bash
brainlab-encode-multimodal --source-root data/raw --source-manifest data/raw/source.jsonl --out data/features --device cuda
```

The encoder writes:

- `manifest.jsonl`: model IDs, source-manifest hash, per-record token targets, source license/provenance, feature paths, and feature dimensions.
- `features/*.safetensors`: one `features` tensor per asset with shape `[encoder_tokens, feature_dim]`.
- SHA-256 for every feature asset and the raw source media file.

The initial encoders are frozen SigLIP 2 for images and Whisper Tiny for speech. The audio preprocessor requires mono 16 kHz input; perform explicit resampling before feature extraction. The preprocessor refuses media paths outside `source-root`, duplicate record IDs, mixed modality sets in one manifest, and an existing output directory.

## 3. Split hygiene

Keep the same source project/document/speaker session in one split. The loader checks that a `(dataset, source_id)` pair does not appear in more than one split. It also requires a homogeneous modality set within each split so batches can be collated without ambiguous missing media.

Do not use benchmark tasks, hidden tests, or their solutions in training. Verify data rights at the source and model-weight license separately. Public availability is not proof that a dataset can be used or redistributed.

## 4. Adapter training

```bash
brainlab-train-multimodal \
  --base-model dist/brain2/model.safetensors \
  --data-root data/features \
  --out runs/brain2-multimodal \
  --steps 500 --batch-size 1 \
  --media-tokens 64 --adapter-heads 8 \
  --eval-every 50 --eval-batches 16 \
  --device cuda --amp
```

The trainer freezes the language backbone, updates the configured modality adapters, reports held-out validation loss/perplexity, uses warm-up plus cosine learning-rate decay, and saves `adapter-best.safetensors`, `adapter-final.safetensors`, and periodic adapter checkpoints. The `brainlab-multimodal-adapter-v2` bundle binds the adapter to the exact base checkpoint hash, data-manifest hash, encoder model IDs, feature dimensions, media-token count, and adapter attention-head count. Loading requires callers to specify the expected encoder IDs, and the save path refuses to label an unfrozen backbone as frozen.

This first trainer does not yet implement optimizer/RNG checkpoint resume. Do not interpret a successful adapter-training run as evidence that a complete vision or speech assistant has been trained; evaluate each modality and text/code regression separately.

## 5. Reasoning-effort modes

The standard generation command supports:

- `fast`: no deliberate thought span; generation limit is the caller's `--max-new`.
- `think`: bounded thought and answer token budgets.
- `deep`: a larger bounded thought budget.
- `auto`: requires an externally supplied calibrated `--difficulty-score`; the difficulty classifier is not trained in this repository yet.

The training data format can set `reasoning_effort` to `fast`, `think`, or `deep`. `auto` is an inference policy and is not a supervised label. A control token or longer token budget does not itself establish reasoning capability.
