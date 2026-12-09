package org.localcaptions.ml

import com.k2fsa.sherpa.onnx.EndpointConfig
import com.k2fsa.sherpa.onnx.EndpointRule
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizerResult
import com.k2fsa.sherpa.onnx.OnlineStream
import com.k2fsa.sherpa.onnx.OnlineToneCtcModelConfig
import java.io.File
import org.localcaptions.core.AsrResult
import org.localcaptions.core.AudioChunk

/** Real T-one CTC state and native stream survive every PCM packet. No Android speech service. */
class TOneAsr(modelDir: File, numThreads: Int = 2) : StreamingAsr {
    private val recognizer = OnlineRecognizer(config = OnlineRecognizerConfig(
        featConfig = FeatureConfig(sampleRate = 8000, featureDim = 80),
        modelConfig = OnlineModelConfig(
            toneCtc = OnlineToneCtcModelConfig(File(modelDir, "model.onnx").absolutePath),
            tokens = File(modelDir, "tokens.txt").absolutePath,
            numThreads = numThreads, provider = "cpu", debug = false,
        ),
        endpointConfig = EndpointConfig(
            EndpointRule(false, 2.4f, 0f), EndpointRule(true, 0.9f, 0f), EndpointRule(false, 0f, 20f)
        ), enableEndpoint = true,
    ))
    private var stream: OnlineStream? = null
    private var sessionId = ""
    private var segment = 0
    private var generation = 0
    private var segmentStartMs = 0L
    private var originMs: Long? = null
    private var decodedFrames = 0L
    private var segmentAnchorFrames = 0L
    private var latestEndMs = 0L
    private var partial: AsrResult? = null
    private var lastFinal: AsrResult? = null
    private var closed = false
    private var inputFinished = false
    private var inputRate = 0

    override fun start(sessionId: String) {
        check(!closed)
        stream?.release()
        this.sessionId = sessionId
        generation++
        stream = recognizer.createStream()
        segment = 0; segmentStartMs = 0; latestEndMs = 0
        originMs = null; decodedFrames = 0; segmentAnchorFrames = 0
        partial = null; lastFinal = null; inputFinished = false; inputRate = 0
    }

    override fun acceptAudio(chunk: AudioChunk): List<AsrResult> {
        check(!closed && !inputFinished) { "ASR stream is closed or flushed" }
        require(chunk.sessionId == sessionId) { "Audio belongs to another session" }
        require(chunk.sampleRate > 0 && chunk.pcm.all { it.isFinite() })
        val active = checkNotNull(stream) { "Call start before acceptAudio" }
        if (inputRate == 0) {
            inputRate = chunk.sampleRate
            active.acceptWaveform(FloatArray(inputRate * 3 / 10), inputRate)
        }
        require(chunk.sampleRate == inputRate) { "PCM rate changed: reset ASR stream before changing input rate" }
        if (originMs == null) { originMs = chunk.startMs; segmentStartMs = chunk.startMs }
        latestEndMs = chunk.endMs
        // Native online feature frontend performs stateful resampling to T-one's 8 kHz.
        active.acceptWaveform(chunk.pcm, chunk.sampleRate)
        while (recognizer.isReady(active)) { recognizer.decode(active); decodedFrames++ }
        val native = recognizer.getResult(active)
        val text = native.text.trim()
        val endpoint = recognizer.isEndpoint(active)
        if (text.isEmpty()) {
            if (endpoint) newSegment(active)
            return emptyList()
        }
        val result = result(native, endpoint)
        if (endpoint) {
            lastFinal = result; partial = null
            newSegment(active)
        } else partial = result
        return listOf(result)
    }

    private fun newSegment(active: OnlineStream) {
        recognizer.reset(active)
        segmentAnchorFrames = decodedFrames
        segment++
        segmentStartMs = latestEndMs
        partial = null
    }

    override fun partialResult() = partial
    override fun finalResult() = lastFinal

    override fun flush(): List<AsrResult> {
        if (closed || inputFinished) return emptyList()
        val active = stream ?: return emptyList()
        inputFinished = true
        if (inputRate == 0) return emptyList()
        // Tail padding is internal context, never advances conversation timestamps.
        active.acceptWaveform(FloatArray(inputRate * 6 / 10), inputRate)
        active.inputFinished()
        while (recognizer.isReady(active)) { recognizer.decode(active); decodedFrames++ }
        val native = recognizer.getResult(active)
        val text = native.text.trim()
        partial = null
        if (text.isEmpty()) return emptyList()
        return listOf(result(native, true).also { lastFinal = it })
    }

    private fun result(native: OnlineRecognizerResult, isFinal: Boolean): AsrResult {
        val stamps = native.timestamps
        val valid = stamps.size == native.tokens.size && stamps.isNotEmpty() &&
            stamps.all { it.isFinite() && it >= 0f } && stamps.asList().zipWithNext().all { it.first <= it.second }
        // Upstream CTC impl consumes 300ms per decode call. JNI omits start_time; its exact counter is reconstructed.
        // Token timestamps are CTC emission frames, not forced-aligned acoustic word boundaries.
        val anchor = (originMs ?: segmentStartMs) + segmentAnchorFrames * 300L - 300L
        val lower = originMs ?: segmentStartMs
        val start = if (valid) (anchor + (stamps.first() * 1000).toLong()).coerceIn(lower, latestEndMs) else segmentStartMs
        val end = if (valid) (anchor + (stamps.last() * 1000).toLong() + 30L).coerceIn(start, latestEndMs) else latestEndMs
        return AsrResult("$sessionId:asr:$generation:$segment", start, end, native.text.trim(),
            isFinal = isFinal, exactWordTimings = false)
    }

    override fun reset() = start(sessionId)

    override fun close() {
        if (closed) return
        closed = true
        stream?.release(); stream = null
        recognizer.release()
        partial = null; lastFinal = null
    }
}
