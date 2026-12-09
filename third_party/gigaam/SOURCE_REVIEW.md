# Pinned host-only GigaAM source

Reviewed snapshot: ai-sage/GigaAM-v4 revision `180301a192bb45bc2b2ca122e0d4aab24ffe7a96`.
`modeling_gigaam.py` SHA-256: `dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8`.

Review focus: imports and top-level statements; model/config construction; ONNX export; streaming caches; local weight/tokenizer loading; external process use. AST contains only imports, definitions, constants and docstrings at module scope. No Python eval/exec, pickle loading, shell=True, network shell commands or arbitrary downloaded commands found. Audio loading invokes ffmpeg using a fixed argument list; tensor weights use Safetensors via Transformers. `_instantiate` resolves allowed model classes from this module's globals, rather than importing a configurable arbitrary package. Device dependencies are PyTorch, torchaudio, Transformers, NumPy, ONNX Runtime, SentencePiece and OmegaConf.

The local export tool checks the source SHA before importing it. It downloads only immutable config/tokenizers/Safetensors from the pinned HF revision and instantiates this local GigaAMModel directly; no `trust_remote_code=True` is used. This source is never packaged in the Android APK and is not executed on a phone.

This review is not an Android implementation or an assertion that the model/export works on every dependency version. Actual export and benchmark status are recorded separately. Exported graph shape/cache contracts must be validated before any Kotlin adapter is written.
