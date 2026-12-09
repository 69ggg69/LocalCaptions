package org.localcaptions.ml

import android.content.Context
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.ceil
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.AudioChunk

/** Opt-in adapter endurance harness. Only technical counts/latency/memory are written; never recognized text. */
@RunWith(AndroidJUnit4::class)
class EnduranceBenchmark {
    @Test fun combinedRealtimeInference() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Select with -e runEndurance true", args.getString("runEndurance") == "true")
        val seconds = (args.getString("durationSeconds")?.toIntOrNull() ?: 30).coerceIn(10, 3600)
        val mode = args.getString("benchmarkMode") ?: "FULL"
        require(mode in setOf("FULL", "LITE", "TEXT_ONLY"))
        val scenario = ActivityScenario.launch(ComponentActivity::class.java)
        try {
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                activity.setContentView(TextView(activity).apply {
                    text = "Проверка локальных субтитров\n\nТехнический тест: $seconds с.\nМикрофон выключен.\n\nОставьте приложение открытым до завершения проверки."
                    textSize = 26f
                    setPadding(32, 48, 32, 32)
                })
            }
        val context = instrumentation.targetContext
        val models = ModelRepository(context).also { it.installBundled() }
        val fixture = fixture(context)
        val aq = ArrayBlockingQueue<AudioChunk>(12)
        val sq = ArrayBlockingQueue<AudioChunk>(12)
        val asrDrops = AtomicInteger()
        val speakerDrops = AtomicInteger()
        val done = AtomicBoolean(false)
        val ready = CountDownLatch(2)
        val failure = AtomicReference<Throwable?>()
        val asrTimes = mutableListOf<Double>()
        val speakerTimes = mutableListOf<Double>()
        val stepTimes = mutableListOf<Double>()
        var partials = 0
        var finals = 0
        var knownHits = 0
        var activityCount = 0
        var embeddings = 0
        val asrExecutor = Executors.newSingleThreadExecutor()
        val speakerExecutor = Executors.newSingleThreadExecutor()
        val asrFuture = asrExecutor.submit {
            try {
                TOneAsr(models.directory("tone")).use { engine ->
                    engine.start("endurance")
                    ready.countDown()
                    var expected = 0L
                    fun count(results: List<org.localcaptions.core.AsrResult>) {
                        for (result in results) {
                            if (result.isFinal) { finals++; if (result.text.contains("бригада")) knownHits++ }
                            else partials++
                        }
                    }
                    while (!done.get() || aq.isNotEmpty()) {
                        val chunk = aq.poll(100, TimeUnit.MILLISECONDS) ?: continue
                        if (chunk.startSample != expected) { count(engine.flush()); engine.reset() }
                        expected = chunk.startSample + chunk.pcm.size
                        val start = System.nanoTime()
                        count(engine.acceptAudio(chunk))
                        asrTimes += (System.nanoTime() - start) / 1e6
                    }
                    count(engine.flush())
                }
            } catch (error: Throwable) { failure.compareAndSet(null, error); ready.countDown() }
        }
        val speakerFuture = speakerExecutor.submit {
            try {
                val full = if (mode == "FULL") NemotronFullDiarizer(models.directory("nemotron")) else null
                var embed: SherpaEmbedding? = null
                try {
                    if (mode != "TEXT_ONLY") embed = SherpaEmbedding(File(models.directory("campplus"), "campplus.onnx"))
                    full?.start("endurance")
                    ready.countDown()
                    val window = ArrayDeque<Float>()
                    var expected = 0L
                    var lastEmbedding = 0L
                    while (!done.get() || sq.isNotEmpty()) {
                        val chunk = sq.poll(100, TimeUnit.MILLISECONDS) ?: continue
                        if (chunk.startSample != expected) { full?.start("endurance", chunk.startMs); window.clear() }
                        expected = chunk.startSample + chunk.pcm.size
                        val start = System.nanoTime()
                        activityCount += full?.acceptAudio(chunk)?.size ?: 0
                        full?.lastStepDurationsMs?.let { stepTimes.addAll(it) }
                        // Performance load only: no profile is saved and these vectors never identify a person.
                        val extractor = embed
                        if (extractor != null) {
                            chunk.pcm.forEach { window.addLast(it) }
                            while (window.size > 48000) window.removeFirst()
                            if (window.size == 48000 && chunk.endMs - lastEmbedding >= 1000) {
                                extractor.extract(window.toFloatArray()).fill(0f)
                                embeddings++; lastEmbedding = chunk.endMs
                            }
                        }
                        speakerTimes += (System.nanoTime() - start) / 1e6
                    }
                    activityCount += full?.flush()?.size ?: 0
                } finally { full?.close(); embed?.close() }
            } catch (error: Throwable) { failure.compareAndSet(null, error); ready.countDown() }
        }
        val pss = mutableListOf<Long>()
        val thermal = mutableListOf<Int>()
        try {
            assertTrue("Model initialization timed out", ready.await(120, TimeUnit.SECONDS))
            failure.get()?.let { throw AssertionError("Inference initialization failed", it) }
            val power = context.getSystemService(PowerManager::class.java)
            val began = SystemClock.elapsedRealtimeNanos()
            val packets = seconds * 10
            for (packet in 0 until packets) {
                failure.get()?.let { throw AssertionError("Inference worker failed", it) }
                val block = FloatArray(1600) { fixture[(packet * 1600 + it) % fixture.size] }
                val chunk = AudioChunk("endurance", packet * 1600L, 16000, block)
                if (!aq.offer(chunk)) asrDrops.incrementAndGet()
                if (!sq.offer(chunk)) speakerDrops.incrementAndGet()
                if (packet % 30 == 0) { pss += Debug.getPss(); thermal += power.currentThermalStatus }
                if (packet % 300 == 0) Log.i("LocalCaptionsBenchmark", "elapsedSeconds=${packet / 10}; pssKiB=${pss.last()}; thermal=${thermal.last()}")
                val remaining = began + (packet + 1) * 100_000_000L - SystemClock.elapsedRealtimeNanos()
                if (remaining > 0) TimeUnit.NANOSECONDS.sleep(remaining)
            }
        } finally {
            done.set(true)
            try { asrFuture.get(120, TimeUnit.SECONDS); speakerFuture.get(120, TimeUnit.SECONDS) }
            finally { asrExecutor.shutdownNow(); speakerExecutor.shutdownNow() }
        }
        failure.get()?.let { throw AssertionError("Inference worker failed", it) }
        fun summary(values: List<Double>) = JSONObject().apply {
            val sorted = values.sorted()
            put("count", sorted.size)
            put("averageMs", if (sorted.isEmpty()) 0.0 else sorted.average())
            put("maxMs", sorted.lastOrNull() ?: 0.0)
            put("p50Ms", if (sorted.isEmpty()) 0.0 else sorted[ceil(sorted.size * .5).toInt().coerceIn(1, sorted.size) - 1])
            put("p95Ms", if (sorted.isEmpty()) 0.0 else sorted[ceil(sorted.size * .95).toInt().coerceIn(1, sorted.size) - 1])
        }
        val report = JSONObject().apply {
            put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
            put("androidSdk", android.os.Build.VERSION.SDK_INT)
            put("durationSeconds", seconds); put("mode", mode)
            put("rtfTotal", (asrTimes.sum() + speakerTimes.sum()) / (seconds * 1000))
            put("asrPacketCalls", summary(asrTimes)); put("speakerPacketCalls", summary(speakerTimes)); put("fullSteps", summary(stepTimes))
            put("asrQueueDrops", asrDrops.get()); put("speakerQueueDrops", speakerDrops.get())
            put("pssKiBInitial", pss.firstOrNull()); put("pssKiBFinal", pss.lastOrNull()); put("pssKiBMax", pss.maxOrNull())
            put("thermalStatusMax", thermal.maxOrNull()); put("partialUpdates", partials); put("finalSegments", finals)
            put("knownFixtureFinalHits", knownHits); put("speakerActivities", activityCount); put("embeddings", embeddings)
            put("notes", "Repeated public fixture at real time; technical integration/performance only, not WER/DER or microphone/Bluetooth test.")
        }
        val directory = File(context.noBackupFilesDir, "benchmarks").also { it.mkdirs() }
        File(directory, "endurance-${mode.lowercase()}-$seconds.json").writeText(report.toString(2))
        Log.i("LocalCaptionsBenchmark", report.toString())
        assertTrue("No partial text", partials > 0)
        assertTrue("No expected reference phrase detected", knownHits > 0)
        if (mode == "FULL") assertTrue("No diarization activity", activityCount > 0)
        assertEquals("ASR queue overflow", 0, asrDrops.get())
        assertEquals("Speaker queue overflow", 0, speakerDrops.get())
        } finally { scenario.close() }
    }

    private fun fixture(context: Context): FloatArray {
        val bytes = context.assets.open("models/tone/0.wav").use { it.readBytes() }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var offset = 12
        while (offset + 8 <= bytes.size) {
            val size = buffer.getInt(offset + 4)
            if (String(bytes, offset, 4, Charsets.US_ASCII) == "data") {
                val first = offset + 8
                val pcm = FloatArray(size / 2) { buffer.getShort(first + it * 2) / 32768f }
                return FloatArray(pcm.size * 2) {
                    val j = it / 2
                    if (it % 2 == 0) pcm[j] else (pcm[j] + pcm[minOf(j + 1, pcm.lastIndex)]) * .5f
                }
            }
            offset += 8 + size + (size and 1)
        }
        error("Reference fixture has no PCM data")
    }
}
