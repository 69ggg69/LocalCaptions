# Local Android integration changes

Original Kotlin sources are retained under `android/app/src/main/java/com/nemotron3diar/`. Adaptations compiled into the app live under `app/src/main/java/org/localcaptions/ml/nemotron/`.

- Package renamed to org.localcaptions.ml.nemotron.
- MelFrontend discards PCM and cached log-mel frames no longer required by any future overlapping chunk; global frame/sample clocks and pre-emphasis continuity are preserved. JVM parity test passed for every mel value of a 35-second signal, including overlapping windows and the final tail; retained audio/mel histories are bounded.
- Nemotron3Diarizer calls frontend discard after each streaming step. AOSC speaker cache and FIFO state update algorithm unchanged.
- LiteRtEngine releases graph A if graph B initialization fails, and releases partially constructed TensorBuffers/CompiledModel if buffer creation fails.
- Public app adapter emits per-speaker 10 ms intervals, splits intervals at overlap changes, allocates a new epoch on reset and tracks per-step compute time for technical benchmarks.

LiteRT 2.2.0 dependency inspection: optional Play AI-delivery references are confined to `deployment.AiPackModelProvider` and its nested callbacks (`jdeps -verbose:class` on the official API classes.jar). `Environment.create()` and `CompiledModel.create(String,Options,Environment)` use local nativeCreate/nativeCreateFromFile paths. Their static initializers instantiate Companion and load litert_jni; they do not construct AiPack providers. This supports excluding the optional `com.google.android.play:ai-delivery` dependency in an application that exclusively uses local model paths. Validate the final APK with actual GPU inference after changing dependencies. No Play model download/provider is used by this application.
