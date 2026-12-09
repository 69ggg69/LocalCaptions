package org.localcaptions.ml

import com.google.ai.edge.litert.Environment
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.SpeakerActivity
import org.localcaptions.ml.nemotron.LiteRtEngine
import org.localcaptions.ml.nemotron.MelFrontend
import org.localcaptions.ml.nemotron.Nemotron3Diarizer
import org.localcaptions.ml.nemotron.SpeakerCache
import org.localcaptions.ml.nemotron.Step

interface FullDiarizer : AutoCloseable {
    fun start(sessionId: String, startMs: Long = 0)
    fun acceptAudio(chunk: AudioChunk): List<SpeakerActivity>
    fun flush(): List<SpeakerActivity>
}

/**
 * Real eight-speaker streaming Nemotron with AOSC cache + FIFO. Compile and use on one worker thread.
 * FP32 GPU compilation is required; unsupported GPUs throw a clear error for the UI's LITE/text fallback.
 */
class NemotronFullDiarizer(private val modelDir: File) : FullDiarizer {
    private val environment = Environment.create()
    private val engine = try {
        LiteRtEngine(environment, modelDir, precision = LiteRtEngine.Precision.FP32)
    } catch (failure: Throwable) {
        environment.close()
        throw IllegalStateException("Nemotron FULL не запустился на GPU. Выберите LITE или «Только текст».", failure)
    }
    private var diarizer: Nemotron3Diarizer? = null
    private var sessionId = ""
    private var epoch = 0
    private var originMs = 0L
    private var expectedSample: Long? = null
    private var closed = false
    private var finished = false
    var lastStepDurationsMs: List<Double> = emptyList()
        private set
    /** Optional local diagnostic observer; no PCM, text or voice vectors. Disabled in normal use. */
    var onPosteriorStep: ((startMs: Long, frames: Int, logits: FloatArray) -> Unit)? = null

    override fun start(sessionId: String, startMs: Long) {
        check(!closed)
        this.sessionId = sessionId
        originMs = startMs
        expectedSample = null
        epoch++
        finished = false
        diarizer = Nemotron3Diarizer(engine, MelFrontend(
            floats("frontend_mel128_257.bin"), floats("hann400.bin")), floats("silence_embeds.bin"))
    }

    override fun acceptAudio(chunk: AudioChunk): List<SpeakerActivity> {
        check(!closed && !finished)
        require(chunk.sessionId == sessionId)
        require(chunk.sampleRate == 16000) { "Nemotron requires 16 kHz mono PCM" }
        require(chunk.pcm.all { it.isFinite() })
        val expected = expectedSample
        require(expected == null || expected == chunk.startSample) { "PCM gap: restart speaker epoch after input discontinuity" }
        if (expected == null) originMs = chunk.startMs
        expectedSample = chunk.startSample + chunk.pcm.size
        val steps = checkNotNull(diarizer) { "Call start first" }.push(chunk.pcm)
        lastStepDurationsMs = steps.map { it.totalMs }
        return activities(steps)
    }

    override fun flush(): List<SpeakerActivity> {
        if (closed || finished || diarizer == null) return emptyList()
        finished = true
        return activities(diarizer!!.finish())
    }

    private fun activities(steps: List<Step>): List<SpeakerActivity> = buildList {
        for (step in steps) {
            onPosteriorStep?.invoke(originMs + step.firstFrame * 10L, step.numFrames, step.logits.copyOf())
            // Split each speaker's run when overlap status changes. Never mark a mixed interval as clean speech.
            for (speaker in 0 until 8) {
                var start = -1
                var previousOverlap = false
                var minScore = 1f
                for (frame in 0..step.numFrames) {
                    val scores = if (frame < step.numFrames) FloatArray(8) {
                        SpeakerCache.sigmoid(step.logits[frame * 8 + it])
                    } else FloatArray(8)
                    val active = frame < step.numFrames && scores[speaker] > 0.5f
                    val overlap = active && scores.count { it > 0.5f } > 1
                    if (start >= 0 && (!active || overlap != previousOverlap)) {
                        add(SpeakerActivity(
                            sessionSpeakerId = "$sessionId:full:$epoch:${speaker + 1}",
                            startMs = originMs + (step.firstFrame + start) * 10L,
                            endMs = originMs + (step.firstFrame + frame) * 10L,
                            score = minScore, overlap = previousOverlap,
                        ))
                        start = -1
                    }
                    if (active) {
                        if (start < 0) { start = frame; minScore = 1f }
                        previousOverlap = overlap
                        minScore = minOf(minScore, scores[speaker])
                    }
                }
            }
        }
    }.sortedWith(compareBy({ it.startMs }, { it.sessionSpeakerId }))

    private fun floats(name: String): FloatArray {
        val data = File(modelDir, name).readBytes()
        require(data.size % 4 == 0)
        val buffer = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    override fun close() {
        if (closed) return
        closed = true
        diarizer = null
        try { engine.close() } finally { environment.close() }
    }
}
