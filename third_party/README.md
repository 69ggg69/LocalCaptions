# Third-party ML components

- `sherpa/sherpa-onnx-static-link-onnxruntime-2.0.3.aar`: unmodified official Android binary, [release v2.0.3](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.3). SHA-256 `7744a3a8f08f017d59c2d8ed8d9b700345561f5abe9f4e06dc6eaef3a0b977b4`. Includes JNI, Kotlin APIs and statically linked ONNX Runtime on ARM64; no shared ORT SONAME collision with GigaAM ORT Java. Runtime Apache-2.0, ONNX Runtime MIT; texts retained here and in APK assets.
- `sherpa/*.kt`: reference API sources at the same release; not compiled into the app (the AAR already contains the classes).
- `nemotron/`: upstream source and license snapshot from [Nemotron-3-Diarization-LiteRT](https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT) revision `c6e48fcb3519be365babc7bd74e3e0ae2dc5c855`. Unmodified originals remain here. Adapted files compiled under `org.localcaptions.ml.nemotron`; package names changed, frontend audio/mel history bounded, partial GPU-construction failures release graph A. Numerical FFT/cache algorithm unchanged. OpenMDW License Agreement 1.1 and upstream NOTICE included.
- Model weights, source URLs, licenses, byte sizes and SHA-256 values are in `app/src/main/assets/models/catalog.json`.
- CAM++ derives from ModelScope 3D-Speaker, Apache-2.0. Silero VAD v5 derives from snakers4/silero-vad, MIT. T-one code and weights, Apache-2.0.

No cloud speech recognition, remote Python execution, KDE, PulseAudio, desktop service or Kwispr batch clustering is included. Kwispr was reviewed for conservative voice matching and verified model provisioning; this app's streaming engines are separate native integrations.

- `gigaam/`: reviewed GigaAM-v4 exporter source/config/license snapshot at revision `180301a192bb45bc2b2ca122e0d4aab24ffe7a96`, MIT. Python is not included/executed in APK; Android runs its pinned streaming ONNX graphs through a local Java adapter. SHA pin and source review accompany exporter tooling.
- TitaNet Small: official Sherpa ONNX artifact derived from NVIDIA NGC TitaNet-S 1.19.0. The official NGC card delegates model license to NeMo (Apache-2.0); text retained as `sherpa/TITANET-LICENSE`. No retraining or weight changes; Sherpa ONNX conversion. Its profile model ID differs from CAM++.
