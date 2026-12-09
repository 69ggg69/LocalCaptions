package org.localcaptions.ml

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.exp
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.SpeakerActivity

/** Opt-in technical observation of authorized WAV; no microphone, ASR, text or embeddings. */
@RunWith(AndroidJUnit4::class)
class DiarizationDiagnosticTest {
    @Test fun authorizedWavExportsFramePosteriorsAndSpeakerActivities() {
        val path = InstrumentationRegistry.getArguments().getString("diarizationWavPath").orEmpty()
        assumeTrue("No authorized diarization WAV argument supplied", path.isNotBlank())
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val worker = Executors.newSingleThreadExecutor { runnable -> Thread(runnable, "diarization-diagnostic") }
        try {
            // GPU environment, compilation, inference and destruction share this exact thread.
            worker.submit<Unit> {
                val samples = readMono16kWav(File(path))
                try {
                    val models = ModelRepository(context)
                    models.installBundled()
                    assertTrue("Bundled Nemotron verification failed", models.verify("nemotron"))
                    val durationMs = samples.size * 1000L / 16000
                    val activities = mutableListOf<SpeakerActivity>()
                    val steps = JSONArray()
                    val sums = DoubleArray(8)
                    val maxima = DoubleArray(8)
                    val activeFrameCounts = LongArray(8)
                    var totalFrames = 0L
                    var overlapFrames = 0L
                    val loadStarted = System.nanoTime()
                    NemotronFullDiarizer(models.directory("nemotron")).use { engine ->
                        val loadMs = (System.nanoTime() - loadStarted) / 1_000_000
                        engine.onPosteriorStep = { startMs, frames, logits ->
                            try {
                                check(frames >= 0 && logits.size == frames * 8) { "Unexpected posterior tensor shape" }
                                check(startMs >= 0 && startMs <= durationMs) { "Posterior starts outside WAV" }
                                val raw = JSONArray()
                                for (frame in 0 until frames) {
                                    var active = 0
                                    for (slot in 0 until 8) {
                                        val logit = logits[frame * 8 + slot]
                                        check(logit.isFinite()) { "Nonfinite posterior logit" }
                                        raw.put(logit.toDouble())
                                        val sigmoid = 1.0 / (1.0 + exp(-logit.toDouble()))
                                        sums[slot] += sigmoid
                                        maxima[slot] = maxOf(maxima[slot], sigmoid)
                                        if (sigmoid > .5) { activeFrameCounts[slot]++; active++ }
                                    }
                                    if (active > 1) overlapFrames++
                                }
                                totalFrames += frames
                                steps.put(JSONObject().put("startMs", startMs).put("frames", frames).put("logits", raw))
                            } finally { logits.fill(0f) }
                        }
                        engine.start("diagnostic")
                        val started = System.nanoTime()
                        for (offset in samples.indices step 1600) {
                            val packet = samples.copyOfRange(offset, minOf(offset + 1600, samples.size))
                            try { activities += engine.acceptAudio(AudioChunk("diagnostic", offset.toLong(), 16000, packet)) }
                            finally { packet.fill(0f) }
                        }
                        activities += engine.flush()
                        val inferenceMs = (System.nanoTime() - started) / 1_000_000
                        assertTrue("Flush must not duplicate speaker activity", engine.flush().isEmpty())
                        val rows = JSONArray()
                        activities.forEach { activity ->
                            rows.put(JSONObject().put("startMs", activity.startMs).put("endMs", activity.endMs)
                                .put("slot", slot(activity)).put("score", activity.score?.toDouble() ?: JSONObject.NULL)
                                .put("overlap", activity.overlap))
                        }
                        val slotStats = JSONArray()
                        for (index in 0 until 8) {
                            slotStats.put(JSONObject().put("slot", index + 1)
                                .put("sigmoidMax", maxima[index])
                                .put("sigmoidAverage", sums[index] / totalFrames.coerceAtLeast(1))
                                .put("aboveHalfActivityMs", activeFrameCounts[index] * 10)
                                .put("activityDurationMs", activities.filter { slot(it) == index + 1 }.sumOf { it.endMs - it.startMs }))
                        }
                        val report = JSONObject().put("engine", "nemotron-full-fp32-gpu")
                            .put("source", "opted_in_wav").put("sampleRate", 16000).put("samples", samples.size)
                            .put("durationMs", durationMs).put("modelLoadMs", loadMs).put("inferenceMs", inferenceMs)
                            .put("rtf", inferenceMs.toDouble() / durationMs.coerceAtLeast(1))
                            .put("distinctActiveSlots", activities.map { slot(it) }.distinct().size)
                            .put("activityCount", activities.size).put("posteriorFrames", totalFrames)
                            .put("posteriorFrameMs", 10).put("posteriorLayout", "frame-major, 8 slots, raw logits")
                            .put("scoreMeaning", "sigmoid activity scores; not calibrated identity probabilities")
                            .put("aboveHalfOverlapMs", overlapFrames * 10).put("perSlot", slotStats)
                            .put("activities", rows).put("posteriorSteps", steps)
                            .put("pcmStored", false).put("transcriptStored", false).put("embeddingsStored", false)
                        val directory = File(context.noBackupFilesDir, "diagnostics").also { check(it.isDirectory || it.mkdirs()) }
                        File(directory, "diarization-private.json").writeText(report.toString())
                        // Keep the report even when detection is empty: it distinguishes collapse from alignment.
                        assertTrue("Model emitted no posterior frames", totalFrames > 0)
                        assertTrue("Model detected no speaker activity in authorized recording", activities.isNotEmpty())
                        assertTrue("Speaker activity outside WAV or with invalid score", activities.all {
                            it.startMs >= 0 && it.endMs > it.startMs && it.endMs <= durationMs &&
                                it.score?.let { score -> score.isFinite() && score in 0f..1f } == true
                        })
                        engine.onPosteriorStep = null
                    }
                } finally { samples.fill(0f) }
            }.get(15, TimeUnit.MINUTES)
        } finally { worker.shutdownNow() }
    }

    private fun slot(activity: SpeakerActivity): Int = activity.sessionSpeakerId.substringAfterLast(':').toInt().also {
        check(it in 1..8) { "Unexpected diarization slot" }
    }

    private fun readMono16kWav(file: File): FloatArray {
        require(file.isFile && file.length() in 44L..24_000_000L) { "Expected a bounded readable WAV" }
        val bytes = file.readBytes()
        try {
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF" && String(bytes, 8, 4, Charsets.US_ASCII) == "WAVE")
            var validFormat = false
            var dataOffset = -1
            var dataLength = 0
            var offset = 12
            while (offset + 8 <= bytes.size) {
                val id = String(bytes, offset, 4, Charsets.US_ASCII)
                val length = buffer.getInt(offset + 4)
                require(length >= 0 && offset + 8L + length <= bytes.size) { "Truncated WAV chunk" }
                if (id == "fmt ") {
                    require(length >= 16 && buffer.getShort(offset + 8).toInt() == 1 &&
                        buffer.getShort(offset + 10).toInt() == 1 && buffer.getInt(offset + 12) == 16000 &&
                        buffer.getShort(offset + 22).toInt() == 16) { "WAV must be mono PCM16 at 16000 Hz" }
                    validFormat = true
                }
                if (id == "data") { dataOffset = offset + 8; dataLength = length }
                offset += 8 + length + (length and 1)
            }
            require(validFormat && dataOffset >= 0 && dataLength > 0 && dataLength % 2 == 0)
            require(dataLength / 2 <= 600 * 16000) { "Diagnostic WAV exceeds ten minutes" }
            return FloatArray(dataLength / 2) { buffer.getShort(dataOffset + it * 2) / 32768f }
        } finally { bytes.fill(0) }
    }
}
