# models/ — delivery format for app-compatible checkpoints

This directory is the contract between experiments and the app. One folder per
model, produced by `python -m training.export --ckpt ... --name <name>`:

```
models/<name>/
  weights.pt        torch state dict
  metadata.json     the contract (see below)
```

## metadata.json schema

```json
{
  "name": "mymodel",
  "version": "0.1.0",
  "arch": "tiny_unet",          // key in training/archs.py REGISTRY
  "native_sr": 48000,           // 16000 for narrowband models
  "channels": 1,
  "config": {},                 // kwargs for arch construction
  "license": "internal",
  "created": "...",
  "training_run": "runs/train_..."
}
```

## Why this is src/-compatible

Bridging to the app (src/) — what "eval-validated = app-ready" actually means:

The app discovers engines by scanning `src/*.py` for `AudioDenoiseEngine`
subclasses (AST scanner + EngineRegistry). Weights + metadata here are the
*inputs*; the bridge is one thin engine file per model (~50 lines, mirroring
`adapters/generic.py`): read metadata.json → build arch → load weights.pt
(map_location="cpu") → plain forward. Checklist for the bridge:

1. Arch source MUST ship with the model: src/ cannot import ml/, so the arch
   class must exist on the app side — self-contained in the engine file, or
   in a `src/model_archs.py` copy of the registry. metadata.json's `arch` +
   `config` are the pointers.
2. Engine `__init__` takes no required args (app calls get_engine(name) with
   none) — hardcode the model dir or read an env var.
3. process_file wraps output in FileProcessResult(status, output_path, metrics).
4. Streaming: process_stream_chunk may be stateless per chunk, but STFT-based
   archs should keep an overlap-queue state to avoid chunk-boundary artifacts.
5. Weights trained on GPU load fine on the app's CPU torch (map_location).

A fine-tuned DFN3 follows the same rule with `arch: "dfnet"` handled by the
existing DFN engine.

## Rules

- Never commit weights here unless small and license-clean.
- Record eval results in `runs/eval/*/result.json` and reference them from
  metadata `notes` when a model is "promoted".
