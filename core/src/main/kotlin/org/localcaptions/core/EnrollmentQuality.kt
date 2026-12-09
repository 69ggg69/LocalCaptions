package org.localcaptions.core

import kotlin.math.ceil
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class SpeechSpan(val startMs: Long, val endMs: Long, val overlap: Boolean = false) {
    init { require(startMs >= 0 && endMs >= startMs) }
}
enum class EnrollmentIssue { NO_SPEECH, TOO_SHORT, CLIPPING, TOO_QUIET, NOISY, OVERLAP, INVALID_AUDIO }
data class EnrollmentReport(
    val cleanSpeechMs: Long,
    val clippingFraction: Float,
    val rms: Float,
    val snrDb: Float?,
    val issues: Set<EnrollmentIssue>,
    /** True only when the caller supplied an intentional background-only calibration. */
    val snrIsCalibrated: Boolean = false,
) {
    val usableForProfile: Boolean get() = issues.isEmpty() && cleanSpeechMs >= 1500
    val readyToSave: Boolean get() = usableForProfile && cleanSpeechMs >= 20_000
    val quality: ProfileQuality get() = ProfileQuality(cleanSpeechMs, clippingFraction,
        overlap = EnrollmentIssue.OVERLAP in issues, accepted = usableForProfile)
}

/**
 * Quality gate, not a voice detector: speech spans must come from a VAD/model and use the
 * common session clock. RMS alone cannot certify speech or rule out a second speaker.
 * VAD-negative regions can include missed quiet speech. Their SNR is advisory; only an explicit
 * background calibration can justify hard noise rejection. Null means no estimate is available.
 */
class EnrollmentQualityEvaluator(
    private val maximumClippingFraction: Float = .01f,
    private val minimumRms: Float = .003f,
    private val minimumSnrDb: Float = 10f,
) {
    fun evaluate(audio: AudioChunk, speech: List<SpeechSpan>, noiseRms: Float? = null): EnrollmentReport {
        require(noiseRms == null || (noiseRms.isFinite() && noiseRms >= 0f))
        val mask = speechMask(audio, speech)
        var energy = 0.0
        var noiseEnergy = 0.0
        var speechSamples = 0
        var noiseSamples = 0
        var clipped = 0
        var invalid = false
        for (i in audio.pcm.indices) {
            val v = audio.pcm[i]
            if (!v.isFinite() || v !in -1f..1f) { invalid = true; continue }
            if (mask[i] == 1.toByte()) {
                speechSamples++
                energy += v.toDouble() * v
                if (kotlin.math.abs(v) >= .995f) clipped++
            } else if (mask[i] == 0.toByte()) {
                noiseSamples++
                noiseEnergy += v.toDouble() * v
            }
        }
        val cleanMs = speechSamples * 1000L / audio.sampleRate
        val rms = if (speechSamples == 0) 0f else sqrt(energy / speechSamples).toFloat()
        val clip = if (speechSamples == 0) 0f else clipped.toFloat() / speechSamples
        // VAD-negative silence supplies a noise reference only if at least 200 ms exists.
        val noise = noiseRms ?: if (noiseSamples >= audio.sampleRate / 5)
            sqrt(noiseEnergy / noiseSamples).toFloat() else null
        val snr = if (noise != null && noise > 1e-8f && rms > 0) (20 * log10(rms / noise)).toFloat() else null
        val issues = buildSet {
            if (speechSamples == 0) add(EnrollmentIssue.NO_SPEECH)
            else if (cleanMs < 1500) add(EnrollmentIssue.TOO_SHORT)
            if (clip > maximumClippingFraction) add(EnrollmentIssue.CLIPPING)
            if (rms < minimumRms) add(EnrollmentIssue.TOO_QUIET)
            if (noiseRms != null && snr != null && snr < minimumSnrDb) add(EnrollmentIssue.NOISY)
            if (mask.any { it == 2.toByte() }) add(EnrollmentIssue.OVERLAP)
            if (invalid) add(EnrollmentIssue.INVALID_AUDIO)
        }
        return EnrollmentReport(cleanMs, clip, rms, snr, issues, snrIsCalibrated = noiseRms != null)
    }

    /** Returns only contiguous VAD-positive nonoverlapping 1.5–3 s windows, quality checked independently. */
    fun cleanSegments(audio: AudioChunk, speech: List<SpeechSpan>, minMs: Long = 1500, maxMs: Long = 3000): List<AudioChunk> {
        require(minMs >= 1500 && maxMs >= minMs)
        val mask = speechMask(audio, speech)
        val minimum = ceil(minMs * audio.sampleRate / 1000.0).toInt()
        val maximum = (maxMs * audio.sampleRate / 1000L).toInt()
        val result = mutableListOf<AudioChunk>()
        var position = 0
        while (position < mask.size) {
            if (mask[position] != 1.toByte()) { position++; continue }
            val start = position
            while (position < mask.size && mask[position] == 1.toByte()) position++
            val finish = position
            var cursor = start
            while (finish - cursor >= minimum) {
                // Avoid dropping a clean remainder of e.g. 1 s from a 4 s span: use 2 + 2 s.
                var length = min(maximum, finish - cursor)
                val remainder = finish - cursor - length
                if (remainder in 1 until minimum && length - (minimum - remainder) >= minimum)
                    length -= minimum - remainder
                val chunk = AudioChunk(audio.sessionId, audio.startSample + cursor, audio.sampleRate,
                    audio.pcm.copyOfRange(cursor, cursor + length))
                val span = SpeechSpan(chunk.startMs, chunk.endMs)
                if (evaluate(chunk, listOf(span)).usableForProfile) result.add(chunk)
                else chunk.pcm.fill(0f)
                cursor += length
            }
        }
        return result
    }

    private fun speechMask(audio: AudioChunk, speech: List<SpeechSpan>): ByteArray {
        val mask = ByteArray(audio.pcm.size)
        // First mark ordinary speech; then overlap wins regardless of interval ordering.
        speech.sortedBy { it.overlap }.forEach { span ->
            val start = (if (span.startMs <= audio.startMs) 0L else
                max(0L, ceil(span.startMs * audio.sampleRate / 1000.0).toLong() - audio.startSample))
                .coerceAtMost(audio.pcm.size.toLong()).toInt()
            val end = (if (span.endMs >= audio.endMs) audio.pcm.size.toLong() else
                min(audio.pcm.size.toLong(), span.endMs * audio.sampleRate / 1000L - audio.startSample))
                .coerceAtLeast(0).toInt()
            if (end > start) mask.fill(if (span.overlap) 2 else 1, start, end)
        }
        return mask
    }
}

/** A bounded volatile recording window. Gaps, rate changes and session changes cannot be spliced. */
class PcmRingBuffer(val sampleRate: Int = 16000, capacitySeconds: Int = 30) {
    init { require(sampleRate in 8000..192000 && capacitySeconds in 1..60) }
    private val samples = FloatArray(sampleRate * capacitySeconds)
    private var sessionId: String? = null
    private var endSample = 0L
    private var size = 0
    private var writePosition = 0
    val durationMs: Long @Synchronized get() = size * 1000L / sampleRate

    @Synchronized fun append(chunk: AudioChunk) {
        require(chunk.sampleRate == sampleRate) { "Resample before appending" }
        if (sessionId != chunk.sessionId || (size > 0 && chunk.startSample != endSample)) clear()
        sessionId = chunk.sessionId
        if (chunk.pcm.size >= samples.size) {
            chunk.pcm.copyInto(samples, 0, chunk.pcm.size - samples.size)
            writePosition = 0; size = samples.size
        } else {
            chunk.pcm.forEach { value ->
                samples[writePosition] = value
                writePosition = (writePosition + 1) % samples.size
            }
            size = min(samples.size, size + chunk.pcm.size)
        }
        endSample = chunk.startSample + chunk.pcm.size
    }

    @Synchronized fun snapshot(): AudioChunk? = copyLatest(size)

    @Synchronized fun latest(durationMs: Long): AudioChunk? {
        require(durationMs >= 0)
        val count = min(size.toLong(), durationMs.coerceAtMost(60_000) * sampleRate / 1000).toInt()
        return copyLatest(count)
    }

    private fun copyLatest(count: Int): AudioChunk? {
        val session = sessionId ?: return null
        if (count == 0) return null
        val first = (writePosition - count + samples.size) % samples.size
        return AudioChunk(session, endSample - count, sampleRate,
            FloatArray(count) { samples[(first + it) % samples.size] })
    }

    @Synchronized fun clear() { samples.fill(0f); sessionId = null; endSample = 0; size = 0; writePosition = 0 }
}
