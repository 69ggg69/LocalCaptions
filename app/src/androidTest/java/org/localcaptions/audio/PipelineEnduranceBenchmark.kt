package org.localcaptions.audio

import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.AppPreferences
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.SpeakerMode
import org.localcaptions.ml.ModelRepository
import org.localcaptions.ui.AppActions
import org.localcaptions.ui.AppUiState
import org.localcaptions.ui.CaptionsApp
import org.localcaptions.ui.UiCaption
import org.localcaptions.ui.UiModel

/** Opt-in real production pipeline + production Compose UI. The public WAV replaces AudioCapture only. */
@RunWith(AndroidJUnit4::class)
class PipelineEnduranceBenchmark {
    @Test fun productionPipelineAndUiAtRealtime() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Select with -e runPipelineEndurance true", args.getString("runPipelineEndurance") == "true")
        val durationSeconds = (args.getString("durationSeconds")?.toIntOrNull() ?: 30).coerceIn(10, 3600)
        val requestedMode = SpeakerMode.valueOf(args.getString("benchmarkMode") ?: "FULL")
        val requestedAsr = args.getString("benchmarkAsr") ?: "t-one"
        require(requestedAsr in setOf("t-one", "gigaam-v4"))
        val growthLimitKiB = (args.getString("memoryGrowthLimitMiB")?.toLongOrNull() ?: 256L).coerceAtLeast(32L) * 1024
        val context = instrumentation.targetContext
        val models = ModelRepository(context).also { it.installBundled() }
        val pipeline = CaptionPipeline(models)
        val userStopped = AtomicBoolean(false)
        val running = AtomicBoolean(false)
        val modeFailed = AtomicBoolean(false)
        val errorCount = AtomicInteger()
        val finalUpdates = AtomicInteger()
        val uiUpdates = AtomicInteger()
        val finalIds = ConcurrentHashMap.newKeySet<String>()
        val preferences = AppPreferences(speakerMode = requestedMode, hideExcluded = false, keepScreenOn = true, asrModel = requestedAsr)
        val state = MutableStateFlow(AppUiState(
            preferences = preferences, busy = true, status = "Подготовка проверки · микрофон выключен",
            actualInput = "Публичная тестовая запись · микрофон выключен",
            fullModeAvailable = true, liteModeAvailable = true,
            models = listOf(
                UiModel("tone", "T-one", "Потоковый текст", "Локальная модель", installed = true),
                UiModel("gigaam-v4", "GigaAM-v4", "Потоковый текст", "Локальная модель", installed = true),
                UiModel("campplus", "CAM++", "Голосовые векторы", "Локальная модель", installed = true),
                UiModel("nemotron", "Nemotron", "Все собеседники", "Локальная модель", installed = true),
            ),
        ))
        fun changePreferences(change: (AppPreferences) -> AppPreferences) {
            state.update { it.copy(preferences = change(it.preferences)) }
            pipeline.updatePreferences(state.value.preferences)
        }
        pipeline.onError = {
            errorCount.incrementAndGet()
            state.update { value -> value.copy(error = "Ошибка проверки. Подробности — в техническом результате.") }
        }
        pipeline.onModeChanged = { effective ->
            if (running.get() && effective != requestedMode) modeFailed.set(true)
        }
        pipeline.onStatus = {
            state.update { value -> value.copy(status = "Проверка $requestedMode · микрофон выключен") }
        }
        pipeline.onMetrics = { text -> state.update { it.copy(diagnosticSummary = text) } }
        pipeline.onChanged = {
            val captions = pipeline.visibleCaptions()
            for (caption in captions) {
                if (caption.isFinal && caption.text.isNotBlank() && finalIds.add(caption.id)) finalUpdates.incrementAndGet()
            }
            val rendered = captions.map { caption ->
                UiCaption(
                    id = caption.id, speakerId = caption.speakerId,
                    speakerName = if (!caption.overlap && caption.speakerId == null && caption.detectedSpeakerIds.size > 1)
                        "Смена голоса: ${caption.detectedSpeakerIds.joinToString(", ", transform = pipeline::speakerName)}"
                        else if (caption.overlap) "Говорят одновременно"
                        else caption.speakerId?.let(pipeline::speakerName) ?: "Голос не определён",
                    text = caption.text, isFinal = caption.isFinal, overlap = caption.overlap, uncertain = caption.uncertain,
                    timeLabel = "%02d:%02d".format(caption.startMs / 60_000, caption.startMs / 1000 % 60),
                    speakerChange = !caption.overlap && caption.speakerId == null && caption.detectedSpeakerIds.size > 1,
                )
            }
            state.update { it.copy(captions = rendered) }
            uiUpdates.incrementAndGet()
        }
        pipeline.updatePreferences(preferences)
        val actions = AppActions(
            onStop = {
                userStopped.set(true)
                state.update { it.copy(listening = false, busy = true, status = "Завершение проверки…") }
            },
            onTextSize = { size -> changePreferences { it.copy(textSizeSp = size) } },
            onTheme = { theme -> changePreferences { it.copy(theme = theme) } },
            onHideExcluded = { hidden -> changePreferences { it.copy(hideExcluded = hidden) } },
            onAutomaticRecognition = { enabled -> changePreferences { it.copy(automaticRecognition = enabled) } },
            // Engine/input/start/contact callbacks intentionally have no side effects in this fixture-only harness.
            onDismissError = { state.update { it.copy(error = null) } },
        )
        val scenario = ActivityScenario.launch(ComponentActivity::class.java)
        val privateWav = args.getString("benchmarkWavPath").orEmpty()
        val samples = if (privateWav.isBlank()) ReferenceAudio.utteranceWithTail(context)
            else DiagnosticAudio.readMono16kPcmWav(File(privateWav))
        require(privateWav.isBlank() || samples.size >= durationSeconds * 16000) { "Diagnostic WAV is shorter than requested duration" }
        val power = context.getSystemService(PowerManager::class.java)
        val battery = context.getSystemService(BatteryManager::class.java)
        val observations = mutableListOf<JSONObject>()
        val warmupSeconds = minOf(60, maxOf(5, durationSeconds / 3))
        var fedPackets = 0
        var peakCaptionCount = 0
        var maximumRtf = 0.0
        var finalMetrics: PipelineMetrics? = null
        var attribution = JSONArray()
        try {
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                activity.setContent {
                    val liveState by state.collectAsState()
                    CaptionsApp(liveState, actions)
                }
            }
            val session = pipeline.start(requestedMode)
            assertEquals("Requested engine did not start", requestedMode, pipeline.effectiveMode)
            running.set(true)
            state.update { it.copy(listening = true, busy = false, status = "Проверка $requestedMode · микрофон выключен") }
            val began = SystemClock.elapsedRealtimeNanos()
            for (packet in 0 until durationSeconds * 10) {
                if (userStopped.get()) break
                val block = FloatArray(1600) { samples[(packet * 1600 + it) % samples.size] }
                pipeline.accept(AudioChunk(session, packet * 1600L, 16000, block))
                fedPackets++
                if (pipeline.effectiveMode != requestedMode) modeFailed.set(true)
                val metrics = pipeline.metricsSnapshot()
                maximumRtf = maxOf(maximumRtf, metrics.rtf)
                peakCaptionCount = maxOf(peakCaptionCount, metrics.captionCount)
                if (packet % 50 == 0) {
                    val sticky = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                    val level = sticky?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
                    val scale = sticky?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
                    val temperature = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
                    val charge = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
                    val current = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                    observations += JSONObject().apply {
                        put("elapsedSeconds", packet / 10.0)
                        put("pssKiB", Debug.getPss())
                        put("thermalStatus", power.currentThermalStatus)
                        put("batteryLevelPct", if (level >= 0 && scale > 0) level * 100.0 / scale else JSONObject.NULL)
                        put("batteryTemperatureC", if (temperature != Int.MIN_VALUE) temperature / 10.0 else JSONObject.NULL)
                        put("batteryCurrentMicroamps", if (current != Int.MIN_VALUE) current else JSONObject.NULL)
                        put("batteryChargeCounterMicroampHours", if (charge != Int.MIN_VALUE) charge else JSONObject.NULL)
                        put("chargingPlug", sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1))
                        put("rtf", metrics.rtf); put("captionCount", metrics.captionCount)
                        put("droppedAudioBlocks", metrics.droppedAudioBlocks)
                    }
                }
                if (packet % 300 == 0) {
                    Log.i("PipelineBenchmark", "elapsedSeconds=${packet / 10}; pssKiB=${Debug.getPss()}; thermal=${power.currentThermalStatus}; drops=${metrics.droppedAudioBlocks}")
                    state.update { it.copy(status = "Проверка $requestedMode · ${packet / 10} / $durationSeconds с · микрофон выключен") }
                }
                val remainingNs = began + (packet + 1) * 100_000_000L - SystemClock.elapsedRealtimeNanos()
                if (remainingNs > 0) delay((remainingNs + 999_999) / 1_000_000)
            }
            // Allow the finite queue and delayed FULL output to reach the final UI state before stop clears text.
            repeat(10) { if (!userStopped.get()) delay(100) }
            finalMetrics = pipeline.metricsSnapshot()
            attribution = JSONArray(pipeline.store.allCaptions().map { caption ->
                JSONObject().put("startMs", caption.startMs).put("endMs", caption.endMs)
                    .put("isFinal", caption.isFinal).put("overlap", caption.overlap).put("uncertain", caption.uncertain)
                    .put("assignedSpeakerSlot", caption.speakerId?.substringAfterLast(':') ?: JSONObject.NULL)
                    .put("detectedSpeakerSlots", JSONArray(caption.detectedSpeakerIds.map { it.substringAfterLast(':') }))
            })
            peakCaptionCount = maxOf(peakCaptionCount, finalMetrics!!.captionCount)
        } finally {
            running.set(false)
            pipeline.onChanged = {}
            runCatching { pipeline.stop() }
            pipeline.close()
            samples.fill(0f)
            state.update { it.copy(listening = false, busy = false, captions = emptyList(), status = "Проверка завершена · микрофон выключен") }
            scenario.close()
        }
        val measured = finalMetrics ?: pipeline.metricsSnapshot()
        val actualSeconds = fedPackets / 10.0
        val afterWarmup = observations.filter { it.getDouble("elapsedSeconds") >= warmupSeconds }
        val baseline = afterWarmup.firstOrNull()?.getLong("pssKiB") ?: observations.lastOrNull()?.getLong("pssKiB") ?: 0L
        val tail = observations.filter { it.getDouble("elapsedSeconds") >= maxOf(warmupSeconds.toDouble(), actualSeconds - 60) }
        val tailMax = tail.maxOfOrNull { it.getLong("pssKiB") } ?: baseline
        val growth = tailMax - baseline
        val report = JSONObject().apply {
            put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
            put("androidSdk", android.os.Build.VERSION.SDK_INT)
            put("requestedDurationSeconds", durationSeconds); put("audioSeconds", actualSeconds)
            put("requestedMode", requestedMode.name); put("modeEverFellBack", modeFailed.get())
            put("asrModel", requestedAsr)
            put("source", if (privateWav.isBlank()) "repeated_public_fixture" else "opted_in_wav")
            put("transcriptStored", false)
            put("productionCaptionPipeline", true); put("productionCaptionsAppRendered", true)
            put("liveMicrophoneOpened", false); put("userStopped", userStopped.get())
            put("rtfFinal", measured.rtf); put("rtfMaximumCumulative", maximumRtf)
            put("droppedAudioBlocks", measured.droppedAudioBlocks); put("engineErrors", errorCount.get())
            put("latestAudioMs", measured.latestAudioMs); put("peakCaptionCount", peakCaptionCount)
            put("meaningfulFinalUpdates", finalUpdates.get()); put("uiUpdates", uiUpdates.get())
            put("warmupSeconds", warmupSeconds); put("pssKiBAfterWarmup", baseline)
            put("pssKiBTailMax", tailMax); put("pssKiBTailGrowth", growth)
            put("memoryGrowthLimitKiB", growthLimitKiB)
            put("pssKiBPeak", observations.maxOfOrNull { it.getLong("pssKiB") })
            put("thermalStatusMax", observations.maxOfOrNull { it.getInt("thermalStatus") })
            put("observations", JSONArray(observations))
            put("attribution", attribution)
            put("notes", "Production pipeline and Compose UI using local PCM. Source is stated separately. No transcript is stored. Charging status is recorded; battery drain, WER/DER and microphone/Bluetooth quality are not inferred.")
        }
        val reportDir = File(context.noBackupFilesDir, "benchmarks").also { it.mkdirs() }
        File(reportDir, "pipeline-ui-$requestedAsr-${requestedMode.name.lowercase()}-$durationSeconds.json").writeText(report.toString(2))
        Log.i("PipelineBenchmark", report.toString())
        assertEquals("Inference engine errors", 0, errorCount.get())
        assertFalse("Requested speaker engine fell back", modeFailed.get())
        assertEquals("Audio queue overflow", 0, measured.droppedAudioBlocks)
        assertTrue("Production caption store exceeded its bound", peakCaptionCount <= 600)
        if (!userStopped.get()) {
            assertTrue("No meaningful final captions", finalUpdates.get() >= maxOf(1, durationSeconds / 20))
            assertTrue("No continuous UI updates", uiUpdates.get() >= durationSeconds)
            assertTrue("Pipeline is slower than real time", measured.rtf < 1.0)
            if (durationSeconds >= 120) assertTrue("PSS tail grew beyond the configured budget", growth <= growthLimitKiB)
        }
    }
}
