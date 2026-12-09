package org.localcaptions.core

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class EnrollmentQualityTest {
    private val evaluator = EnrollmentQualityEvaluator()
    private fun audio(seconds: Int = 3, amplitude: Float = .2f) = AudioChunk("session", 0, 16000,
        FloatArray(seconds * 16000) { (sin(it * 2 * PI * 220 / 16000) * amplitude).toFloat() })

    @Test fun energyWithoutActualVadSpeechIsNotAccepted() {
        val report = evaluator.evaluate(audio(), emptyList())
        assertFalse(report.usableForProfile)
        assertTrue(EnrollmentIssue.NO_SPEECH in report.issues)
    }
    @Test fun cleanSpeechPermitsVectorsButFullEnrollmentRequiresTwentySeconds() {
        val short = evaluator.evaluate(audio(), listOf(SpeechSpan(0, 3000)), noiseRms = .001f)
        assertTrue(short.usableForProfile); assertFalse(short.readyToSave)
        val full = evaluator.evaluate(audio(20), listOf(SpeechSpan(0, 20000)), noiseRms = .001f)
        assertTrue(full.readyToSave); assertTrue(full.quality.usable)
    }
    @Test fun clippingQuietNoiseAndShortSpeechAreRejected() {
        val clipped = AudioChunk("s", 0, 16000, FloatArray(32000) { 1f })
        assertTrue(EnrollmentIssue.CLIPPING in evaluator.evaluate(clipped, listOf(SpeechSpan(0, 2000))).issues)
        assertTrue(EnrollmentIssue.TOO_QUIET in evaluator.evaluate(audio(amplitude = .00001f), listOf(SpeechSpan(0, 3000))).issues)
        assertTrue(EnrollmentIssue.NOISY in evaluator.evaluate(audio(), listOf(SpeechSpan(0, 3000)), .1f).issues)
        assertTrue(EnrollmentIssue.TOO_SHORT in evaluator.evaluate(audio(), listOf(SpeechSpan(0, 1000))).issues)
    }
    @Test fun invalidSamplesAreRejectedRatherThanCreatingNonfiniteProfiles() {
        val a = audio().also { it.pcm[100] = Float.NaN }
        assertTrue(EnrollmentIssue.INVALID_AUDIO in evaluator.evaluate(a, listOf(SpeechSpan(0, 3000))).issues)
    }
    @Test fun overlappingSpanIsNeverAvailableForEnrollment() {
        val a = audio(6)
        val spans = listOf(SpeechSpan(0, 6000), SpeechSpan(2000, 4000, overlap = true))
        assertTrue(EnrollmentIssue.OVERLAP in evaluator.evaluate(a, spans).issues)
        val segments = evaluator.cleanSegments(a, spans)
        assertEquals(2, segments.size)
        assertEquals(listOf(0L, 4000L), segments.map { it.startMs })
        assertTrue(segments.none { it.startMs < 4000 && it.endMs > 2000 })
    }
    @Test fun fourSecondsOfCleanSpeechProducesTwoUsableWindows() {
        val segments = evaluator.cleanSegments(audio(4), listOf(SpeechSpan(0, 4000)))
        assertEquals(2, segments.size)
        assertEquals(4000L, segments.sumOf { it.endMs - it.startMs })
        assertTrue(segments.all { it.endMs - it.startMs in 1500..3000 })
    }
    @Test fun unknownNoiseReferenceIsNotReportedAsAnSnrMeasurement() {
        assertNull(evaluator.evaluate(audio(), listOf(SpeechSpan(0, 3000))).snrDb)
    }
    @Test fun vadNegativeRegionProvidesNoiseEstimate() {
        val a = audio(4)
        a.pcm.fill(.001f, 0, 16000)
        val r = evaluator.evaluate(a, listOf(SpeechSpan(1000, 4000)))
        assertNotNull(r.snrDb); assertTrue(r.snrDb!! > 30f)
        assertFalse(r.snrIsCalibrated)
    }
    @Test fun missedQuietSpeechOutsideVadIsNotCertifiedBackgroundNoise() {
        val a = audio(4)
        val estimated = evaluator.evaluate(a, listOf(SpeechSpan(1000, 4000)))
        assertFalse(EnrollmentIssue.NOISY in estimated.issues)
        assertFalse(estimated.snrIsCalibrated)
        val calibrated = evaluator.evaluate(a, listOf(SpeechSpan(1000, 4000)), noiseRms = .1f)
        assertTrue(calibrated.snrIsCalibrated)
        assertTrue(EnrollmentIssue.NOISY in calibrated.issues)
    }

    @Test fun ringWrapsAtCapacityAndPreservesAbsoluteClock() {
        val ring = PcmRingBuffer(8000, 1)
        ring.append(AudioChunk("a", 0, 8000, FloatArray(6000) { it.toFloat() }))
        ring.append(AudioChunk("a", 6000, 8000, FloatArray(6000) { 6000f + it }))
        val snapshot = ring.snapshot()!!
        assertEquals(8000, snapshot.pcm.size); assertEquals(4000L, snapshot.startSample)
        assertEquals(4000f, snapshot.pcm.first(), 0f); assertEquals(11999f, snapshot.pcm.last(), 0f)
        assertEquals(500, ring.latest(500)!!.pcm.size / 8)
        snapshot.pcm.fill(0f)
        assertEquals(4000f, ring.snapshot()!!.pcm.first(), 0f)
    }
    @Test fun oversizedAppendRetainsOnlyLatestWindow() {
        val ring = PcmRingBuffer(8000, 1)
        ring.append(AudioChunk("a", 30000, 8000, FloatArray(20000) { it.toFloat() }))
        assertEquals(42000L, ring.snapshot()!!.startSample)
        assertEquals(12000f, ring.snapshot()!!.pcm.first(), 0f)
    }
    @Test fun recordingGapAndNewSessionClearEarlierVoiceData() {
        val ring = PcmRingBuffer(8000, 1)
        ring.append(AudioChunk("a", 0, 8000, FloatArray(100) { 1f }))
        ring.append(AudioChunk("a", 200, 8000, FloatArray(100) { 2f }))
        assertEquals(100, ring.snapshot()!!.pcm.size)
        ring.append(AudioChunk("b", 0, 8000, FloatArray(17) { 3f }))
        assertEquals(17, ring.snapshot()!!.pcm.size)
        assertTrue(ring.snapshot()!!.pcm.all { it == 3f })
        ring.clear(); assertNull(ring.snapshot()); assertEquals(0L, ring.durationMs)
    }
}
