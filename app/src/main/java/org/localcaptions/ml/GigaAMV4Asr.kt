package org.localcaptions.ml

import java.io.File
import org.localcaptions.core.AsrResult
import org.localcaptions.core.AudioChunk
import org.localcaptions.ml.gigaam.GigaAmEngine

/** Actual GigaAM-v4 RNNT streaming (160 ms context), with native ORT state retained between PCM packets.
 * Token emission frames locate segments approximately; they are not forced-aligned word intervals. */
class GigaAMV4Asr(modelDir: File, numThreads: Int = 2) : StreamingAsr {
    private val engine = GigaAmEngine(modelDir, numThreads)
    private var sessionId = ""
    private var generation = 0
    private var segment = 0
    private var originMs: Long? = null
    private var latestEndMs = 0L
    private var expectedSample: Long? = null
    private var committedChars = 0
    private var lastTokenEndMs = 0L
    private var lastTokenCount = 0L
    private var silenceSamples = 0L
    private var partial: AsrResult? = null
    private var lastFinal: AsrResult? = null
    private var finished = false
    private var closed = false
    private var started = false

    override fun start(sessionId: String) {
        check(!closed)
        engine.reset()
        this.sessionId = sessionId
        generation++; segment = 0; originMs = null; latestEndMs = 0; expectedSample = null
        committedChars = 0; lastTokenCount = 0; lastTokenEndMs = 0
        silenceSamples = 0; partial = null; lastFinal = null; finished = false; started = true
    }

    override fun acceptAudio(chunk: AudioChunk): List<AsrResult> {
        check(started && !closed && !finished) { "Start a GigaAM stream before feeding PCM" }
        require(chunk.sessionId == sessionId) { "Audio belongs to another session" }
        require(chunk.sampleRate == 16000) { "GigaAM requires mono 16 kHz PCM" }
        require(chunk.pcm.all { it.isFinite() }) { "Nonfinite PCM" }
        require(expectedSample == null || expectedSample == chunk.startSample) { "PCM gap: reset GigaAM before continuing" }
        if (originMs == null) originMs = chunk.startMs
        expectedSample = chunk.startSample + chunk.pcm.size
        latestEndMs = chunk.endMs
        val energy = if (chunk.pcm.isEmpty()) 0.0 else chunk.pcm.sumOf { it.toDouble() * it } / chunk.pcm.size
        silenceSamples = if (energy < 0.000004) silenceSamples + chunk.pcm.size else 0
        val output = engine.accept(chunk.pcm, false)
        if (output.totalTokensEmitted != lastTokenCount) { lastTokenCount = output.totalTokensEmitted; lastTokenEndMs = latestEndMs }
        return publish(output, force = false)
    }

    private fun publish(output: GigaAmEngine.Output, force: Boolean): List<AsrResult> {
        val results = mutableListOf<AsrResult>()
        val origin = originMs ?: 0L
        var cursor = committedChars
        val quietEndpoint = silenceSamples >= 19200 && latestEndMs - lastTokenEndMs >= 1000
        while (cursor < output.text.length) {
            var firstChar = cursor
            while (firstChar < output.text.length && output.text[firstChar].isWhitespace()) firstChar++
            if (firstChar == output.text.length) break
            val firstToken = output.tokenEndChars.indexOfFirst { it > firstChar }.coerceAtLeast(0)
            val firstFrame = output.frames.getOrNull(firstToken) ?: 0
            val sentence = GigaAmPublication.nextSentenceBoundary(output.text, firstChar,
                output.tokenEndChars, force || quietEndpoint)
            val bounded = GigaAmPublication.durationBoundary(output.text, firstChar,
                output.tokenEndChars, output.frames, firstFrame, 125)
            val boundary = listOfNotNull(sentence, bounded).minOrNull()
                ?: if (force || quietEndpoint) output.text.length else null
            val final = boundary != null
            val lastChar = boundary ?: output.text.length
            val text = output.text.substring(firstChar, lastChar).trimEnd()
            val lastToken = output.tokenEndChars.indexOfLast { it <= lastChar }.coerceAtLeast(firstToken)
            val start = (origin + firstFrame * 40L).coerceIn(origin, latestEndMs)
            val lastFrame = output.frames.getOrNull(lastToken) ?: firstFrame
            val end = (origin + (lastFrame + 1) * 40L).coerceIn(start, latestEndMs)
            if (text.any { it.isLetterOrDigit() }) {
                val result = AsrResult("$sessionId:gigaam:$generation:$segment", start, end, text,
                    isFinal = final, exactWordTimings = false)
                results += result
                if (final) { segment++; lastFinal = result; partial = null } else partial = result
            } else partial = null
            if (!final) break
            check(lastChar > cursor) { "GigaAM publication did not advance" }
            cursor = lastChar
        }
        var tokenEnd = 0
        while (tokenEnd < output.tokenEndChars.size && output.tokenEndChars[tokenEnd] <= cursor) tokenEnd++
        val removedChars = engine.acknowledgePrefix(tokenEnd)
        committedChars = cursor - removedChars
        check(committedChars >= 0) { "GigaAM acknowledgement crossed publication boundary" }
        return results
    }

    override fun partialResult() = partial
    override fun finalResult() = lastFinal
    override fun flush(): List<AsrResult> {
        if (!started || closed || finished) return emptyList()
        finished = true
        val output = engine.accept(FloatArray(0), true)
        return publish(output, force = true)
    }
    override fun reset() = start(sessionId)
    override fun close() {
        if (closed) return
        closed = true; engine.close(); partial = null; lastFinal = null
    }
}
