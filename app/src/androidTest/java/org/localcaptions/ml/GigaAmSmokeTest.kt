package org.localcaptions.ml

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.audio.DiagnosticAudio
import org.localcaptions.audio.ReferenceAudio
import org.localcaptions.core.AsrResult
import org.localcaptions.core.AudioChunk

/** Real installed GigaAM weights; never logs or persists decoded private speech. */
@RunWith(AndroidJUnit4::class)
class GigaAmSmokeTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun publicReferenceStreamsAndFlushesAndResetStartsANewEpoch() {
        val models = ModelRepository(context)
        assertTrue("Install verified gigaam-v4 before running this native test", models.verify("gigaam-v4"))
        val samples = ReferenceAudio.utteranceWithTail(context)
        try {
            GigaAMV4Asr(models.directory("gigaam-v4")).use { engine ->
                engine.start("gigaam-public")
                val first = feed(engine, "gigaam-public", samples)
                assertTrue("Expected streaming partial before final", first.any { !it.isFinal && it.text.isNotBlank() })
                assertTrue("Expected final reference speech", first.any { it.isFinal && it.text.contains("бригад", ignoreCase = true) })
                assertTrue(first.all { !it.exactWordTimings && it.words.isEmpty() })
                assertTrue(first.all { it.startMs in 0L..6000L && it.endMs in it.startMs..6000L })
                assertTrue("Flush must be idempotent", engine.flush().isEmpty())
                val oldIds = first.map { it.segmentId }.toSet()
                engine.reset()
                assertNull(engine.partialResult())
                assertNull(engine.finalResult())
                val origin = 100_000L
                val second = feed(engine, "gigaam-public", samples, origin)
                assertTrue("Reset must not reuse displayed caption IDs", second.none { it.segmentId in oldIds })
                assertTrue("Reset must preserve the incoming PCM timeline", second.all { it.startMs >= origin * 1000 / 16000 })
                assertTrue(second.any { it.isFinal && it.text.contains("бригад", ignoreCase = true) })
                engine.reset()
                engine.acceptAudio(AudioChunk("gigaam-public", 0, 16000, samples.copyOfRange(0, 1600)))
                assertThrows(IllegalArgumentException::class.java) {
                    engine.acceptAudio(AudioChunk("gigaam-public", 1600, 8000, FloatArray(800)))
                }
                assertThrows(IllegalArgumentException::class.java) {
                    engine.acceptAudio(AudioChunk("other-session", 1600, 16000, FloatArray(1600)))
                }
                assertThrows(IllegalArgumentException::class.java) {
                    engine.acceptAudio(AudioChunk("gigaam-public", 3200, 16000, FloatArray(1600)))
                }
            }
            Log.i("LocalCaptionsSmoke", "GigaAM public fixture partial/final/reset checks passed")
        } finally { samples.fill(0f) }
    }

    /** Explicitly opt in with -e gigaamWavPath /app-readable/file.wav; no mic is accessed. */
    @Test fun optedInWavProducesOnlyTechnicalDiagnostic() {
        val path = InstrumentationRegistry.getArguments().getString("gigaamWavPath").orEmpty()
        assumeTrue("No authorized WAV argument supplied", path.isNotBlank())
        val models = ModelRepository(context)
        assertTrue("Install verified gigaam-v4 before running this native test", models.verify("gigaam-v4"))
        val samples = DiagnosticAudio.readMono16kPcmWav(File(path))
        try {
            val loadStarted = System.nanoTime()
            GigaAMV4Asr(models.directory("gigaam-v4")).use { engine ->
                val loadMs = (System.nanoTime() - loadStarted) / 1_000_000
                engine.start("gigaam-authorized-wav")
                val started = System.nanoTime()
                val results = feed(engine, "gigaam-authorized-wav", samples)
                val elapsedMs = (System.nanoTime() - started) / 1_000_000
                val durationMs = samples.size * 1000L / 16000
                val finals = results.filter { it.isFinal }
                val report = JSONObject().put("engine", "gigaam-v4").put("source", "opted_in_wav")
                    .put("sampleRate", 16000).put("samples", samples.size).put("durationMs", durationMs)
                    .put("modelLoadMs", loadMs).put("inferenceMs", elapsedMs)
                    .put("rtf", elapsedMs.toDouble() / durationMs.coerceAtLeast(1))
                    .put("partialUpdates", results.count { !it.isFinal }).put("finalSegments", finals.size)
                    .put("finalCharacters", finals.sumOf { it.text.length })
                    .put("firstSegmentStartMs", finals.firstOrNull()?.startMs ?: JSONObject.NULL)
                    .put("lastSegmentEndMs", finals.lastOrNull()?.endMs ?: JSONObject.NULL)
                    .put("approximateSegmentTimings", true).put("transcriptStored", false)
                val directory = File(context.noBackupFilesDir, "diagnostics").also { it.mkdirs() }
                File(directory, "gigaam-smoke.json").writeText(report.toString(2))
                Log.i("LocalCaptionsSmoke", "GigaAM authorized WAV technical report written; transcriptStored=false")
                assertTrue("Native decoder returned no finalized speech for authorized recording", finals.any { it.text.any(Char::isLetter) })
                assertTrue(results.all { it.startMs >= 0 && it.endMs >= it.startMs && it.endMs <= durationMs })
                assertTrue(engine.flush().isEmpty())
            }
        } finally { samples.fill(0f) }
    }

    private fun feed(engine: StreamingAsr, session: String, samples: FloatArray, origin: Long = 0): List<AsrResult> {
        val results = mutableListOf<AsrResult>()
        for (start in samples.indices step 1600) {
            val packet = samples.copyOfRange(start, minOf(start + 1600, samples.size))
            try { results += engine.acceptAudio(AudioChunk(session, origin + start, 16000, packet)) }
            finally { packet.fill(0f) }
        }
        results += engine.flush()
        return results
    }

}
