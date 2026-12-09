package org.localcaptions.ml

import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import org.localcaptions.core.SpeechSpan

/** Model-based speech check. It cannot certify absence of overlap or identify a speaker. */
class SileroSpeechGate(modelFile: File) : AutoCloseable {
    private val vad = Vad(config = VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(model = modelFile.absolutePath, threshold = 0.5f,
            windowSize = 512, minSpeechDuration = 0.25f, minSilenceDuration = 0.064f),
        sampleRate = 16000, numThreads = 1, provider = "cpu", debug = false,
    ))
    private var closed = false

    /** Independent enrollment/window assessment; the internal recurrent state resets between calls. */
    fun speechFraction(samples: FloatArray): Float {
        check(!closed)
        require(samples.all { it.isFinite() })
        if (samples.size < 512) return 0f
        vad.reset()
        try {
            var speech = 0
            val frames = samples.size / 512
            for (frame in 0 until frames) {
                if (vad.compute(samples.copyOfRange(frame * 512, (frame + 1) * 512)) >= 0.5f) speech++
            }
            return speech.toFloat() / frames
        } finally { vad.reset() }
    }

    /** Native recurrent VAD spans, with only <=64ms pauses bridged and >=250ms speech retained. */
    fun speechSpans(samples: FloatArray, startMs: Long = 0): List<SpeechSpan> {
        check(!closed)
        require(startMs >= 0 && samples.all { it.isFinite() })
        if (samples.size < 512) return emptyList()
        vad.reset()
        val spans = mutableListOf<SpeechSpan>()
        fun drain() {
            while (!vad.empty()) {
                val segment = vad.front()
                val first = segment.start.coerceIn(0L, samples.size.toLong())
                val last = (segment.start + segment.samples.size).coerceIn(first, samples.size.toLong())
                if (last - first >= 4000) {
                    spans += SpeechSpan(startMs + first * 1000 / 16000, startMs + last * 1000 / 16000)
                }
                vad.pop()
            }
        }
        try {
            for (offset in samples.indices step 512) {
                val block = FloatArray(512)
                samples.copyInto(block, 0, offset, minOf(offset + 512, samples.size))
                vad.acceptWaveform(block)
                drain()
            }
            vad.flush()
            drain()
            return spans
        } finally { vad.reset() }
    }

    override fun close() { if (!closed) { closed = true; vad.release() } }
}
