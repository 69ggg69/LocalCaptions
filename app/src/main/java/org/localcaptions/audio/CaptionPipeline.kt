package org.localcaptions.audio

import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import org.localcaptions.core.*
import org.localcaptions.ml.*
import java.io.Closeable
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors
import kotlin.math.sqrt

data class PipelineMetrics(val rtf: Double, val droppedAudioBlocks: Int, val captionCount: Int, val latestAudioMs: Long)

/** Bounded independent consumers of one PCM clock. All GPU calls stay on the speaker worker. */
class CaptionPipeline(private val models: ModelRepository, private val fullIdentityFreshnessMs: Long = 15_000) : Closeable {
    init { require(fullIdentityFreshnessMs in 1_000L..60_000L) }
    private val asrWorker = Executors.newSingleThreadExecutor { Thread(it, "captions-asr") }.asCoroutineDispatcher()
    private val speakerWorker = Executors.newSingleThreadExecutor { Thread(it, "captions-speakers") }.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var asrQueue: Channel<AudioChunk>? = null
    private var speakerQueue: Channel<AudioChunk>? = null
    private var asrJob: Job? = null
    private var speakerJob: Job? = null
    private var refreshJob: Job? = null
    private var asr: StreamingAsr? = null
    private var embedding: SherpaEmbedding? = null
    private var speechGate: SileroSpeechGate? = null
    private var full: FullDiarizer? = null
    private var fullFailed = false
    @Volatile private var currentMode = SpeakerMode.TEXT_ONLY
    val effectiveMode: SpeakerMode get() = currentMode
    private var sessionId = ""
    private var registry = SpeakerIdRegistry("")
    val store = SessionCaptionStore()
    private val aligner = CaptionAligner()
    private val lock = Any()
    private val activities = mutableListOf<SpeakerActivity>()
    private val results = linkedMapOf<String, AsrResult>()
    private val firstSeen = mutableMapOf<String, Long>()
    private val recentAudio = ArrayDeque<AudioChunk>()
    private val matchers = mutableMapOf<String, ContactMatcher>()
    private var liteWindow = ArrayDeque<Float>()
    private var liteStartMs = 0L
    private var lastLiteDecision = 0L
    private var lastLiteEvidenceMs = 0L
    private var liteQuietSinceMs: Long? = null
    private var litePreviousVector: FloatArray? = null
    private var liteAnchorVector: FloatArray? = null
    private var liteVoiceId: String? = null
    private var liteNext = 0
    private var expectedSpeakerSample: Long? = null
    private var lastFullEmbedding = mutableMapOf<String, Long>()
    private val currentFullSpeakers = mutableSetOf<String>()
    private val quality = EnrollmentQualityEvaluator()
    private data class NamedEvidence(val contactId: String, val span: SpeechSpan)
    private val liteVoiceEvidence = mutableMapOf<String, MutableList<SpeechSpan>>()
    private val liteAutoEvidence = mutableMapOf<String, MutableList<NamedEvidence>>()
    private data class FullIdentityEvidence(val contactId: String, val span: SpeechSpan, val validUntilMs: Long)
    private val fullAutoEvidence = mutableMapOf<String, MutableList<FullIdentityEvidence>>()
    @Volatile private var contacts = emptyList<Contact>()
    @Volatile private var profiles = emptyList<VoiceProfile>()
    @Volatile private var preferences = AppPreferences()
    @Volatile private var active = false
    @Volatile private var latestMs = 0L
    @Volatile private var capturedSamples = 0L
    @Volatile private var dropped = 0
    @Volatile private var asrComputeNs = 0L
    @Volatile private var speakerComputeNs = 0L
    var onChanged: () -> Unit = {}
    var onStatus: (String) -> Unit = {}
    var onError: (String) -> Unit = {}
    var onMetrics: (String) -> Unit = {}
    var onModeChanged: (SpeakerMode) -> Unit = {}
    fun updateContacts(value: List<Contact>, vectors: List<VoiceProfile>) { contacts = value; profiles = vectors; onChanged() }
    fun updatePreferences(value: AppPreferences) { preferences = value; onChanged() }

    suspend fun start(mode: SpeakerMode): String {
        stop()
        sessionId = UUID.randomUUID().toString()
        registry = SpeakerIdRegistry(sessionId)
        store.clear()
        synchronized(lock) {
            activities.clear(); results.clear(); firstSeen.clear(); recentAudio.clear()
            liteVoiceEvidence.clear(); liteAutoEvidence.clear()
            fullAutoEvidence.clear()
        }
        dropped = 0; asrComputeNs = 0; speakerComputeNs = 0; latestMs = 0; capturedSamples = 0
        withContext(asrWorker) {
            asr = when (preferences.asrModel) {
                "t-one" -> TOneAsr(models.directory("tone"))
                "gigaam-v4" -> GigaAMV4Asr(models.directory("gigaam-v4"))
                else -> error("Неизвестная модель распознавания")
            }.also { it.start(sessionId) }
        }
        try { withContext(speakerWorker) { configureSpeaker(mode) } }
        catch (e: Exception) { withContext(asrWorker) { asr?.close(); asr = null }; throw e }
        active = true
        val aq = Channel<AudioChunk>(12).also { asrQueue = it }
        val sq = Channel<AudioChunk>(12).also { speakerQueue = it }
        asrJob = scope.launch(asrWorker) {
            var expected: Long? = null
            try {
                for (chunk in aq) {
                    if (expected != null && expected != chunk.startSample) {
                        // A gap cannot be fed into a stateful stream as contiguous audio.
                        asr?.flush()?.forEach(::acceptResult)
                        asr?.reset()
                    }
                    expected = chunk.startSample + chunk.pcm.size
                    val t = System.nanoTime()
                    asr?.acceptAudio(chunk)?.forEach(::acceptResult)
                    asrComputeNs += System.nanoTime() - t
                }
                asr?.flush()?.forEach(::acceptResult)
            } catch (_: CancellationException) { }
            catch (_: Exception) { onError("Распознавание остановлено. Остановите разговор и начните снова.") }
        }
        speakerJob = scope.launch(speakerWorker) {
            try {
                for (chunk in sq) {
                    val t = System.nanoTime()
                    try { processSpeaker(chunk) }
                    catch (_: CancellationException) { throw CancellationException() }
                    catch (_: Exception) {
                        configureSpeaker(SpeakerMode.TEXT_ONLY)
                        onModeChanged(currentMode)
                        onError("Определение голосов остановлено. Включён режим «Только текст»; можно выбрать другой режим.")
                    }
                    speakerComputeNs += System.nanoTime() - t
                }
            } catch (_: CancellationException) { }
        }
        refreshJob = scope.launch {
            while (isActive) {
                delay(250)
                onChanged()
                if (latestMs > 0) {
                    val rtf = metricsSnapshot().rtf
                    onMetrics("RTF вычислений: %.2f · пропущено блоков: %d · буфер текста: %d".format(rtf, dropped, store.allCaptions().size))
                }
            }
        }
        return sessionId
    }

    /** Called on the recording thread: never waits for ML or UI. */
    fun accept(chunk: AudioChunk) {
        if (!active) return
        latestMs = chunk.endMs
        capturedSamples += chunk.pcm.size
        synchronized(lock) {
            recentAudio.addLast(chunk)
            while (recentAudio.isNotEmpty() && chunk.endMs - recentAudio.first().startMs > 30_000) recentAudio.removeFirst()
        }
        if (asrQueue?.trySend(chunk)?.isSuccess != true) reportDrop()
        if (currentMode != SpeakerMode.TEXT_ONLY && speakerQueue?.trySend(chunk)?.isSuccess != true) reportDrop()
    }
    private fun reportDrop() {
        dropped++
        if (dropped == 1 || dropped % 50 == 0) onError("Часть звука пропущена: вычисления не успевают. Попробуйте экономный режим.")
    }
    suspend fun switchMode(mode: SpeakerMode): SpeakerMode {
        onStatus("Переключение режима…")
        withContext(speakerWorker) {
            val previous = currentMode
            try {
                configureSpeaker(mode)
            } catch (failure: Exception) {
                // Loading closed the previous GPU first. Restore it explicitly, never report a requested mode as active.
                try { configureSpeaker(previous) }
                catch (_: Exception) { configureSpeaker(SpeakerMode.TEXT_ONLY) }
                onModeChanged(currentMode)
                onStatus(if (currentMode == SpeakerMode.TEXT_ONLY) "Только текст · определение голосов недоступно" else "Предыдущий режим восстановлен")
                onChanged()
                val detail = if (currentMode == SpeakerMode.TEXT_ONLY)
                    "Работает только текст; выберите LITE после проверки моделей." else "Предыдущий режим восстановлен."
                throw IllegalStateException("Не удалось включить выбранный режим. $detail", failure)
            }
            onModeChanged(currentMode)
        }
        onStatus(if (active) "Идёт разговор · обработка на телефоне" else "Готово к разговору")
        onChanged()
        return currentMode
    }

    /** An actual microphone route change invalidates voice continuity while leaving ASR untouched. */
    suspend fun resetSpeakerEpoch() = withContext(speakerWorker) {
        while (speakerQueue?.tryReceive()?.isSuccess == true) { /* discard pre-route pending speaker audio */ }
        registry.newEpoch()
        liteWindow.clear(); litePreviousVector?.fill(0f); litePreviousVector = null; liteVoiceId = null
        liteAnchorVector?.fill(0f); liteAnchorVector = null
        lastLiteDecision = 0; lastLiteEvidenceMs = 0; expectedSpeakerSample = null
        liteQuietSinceMs = null
        matchers.clear(); lastFullEmbedding.clear(); currentFullSpeakers.clear()
        try { full?.start(sessionId, latestMs) }
        catch (_: Exception) {
            configureSpeaker(SpeakerMode.TEXT_ONLY)
            onModeChanged(currentMode)
            onError("После смены микрофона FULL не запустился. Включён режим «Только текст».")
        }
        onChanged()
    }
    private fun configureSpeaker(mode: SpeakerMode) {
        // Close before loading the next engine to avoid double RAM use.
        releaseSpeakerEngines()
        currentMode = SpeakerMode.TEXT_ONLY
        fullFailed = false
        liteWindow.clear(); litePreviousVector?.fill(0f); litePreviousVector = null; liteVoiceId = null
        liteAnchorVector?.fill(0f); liteAnchorVector = null
        lastLiteDecision = 0; lastLiteEvidenceMs = 0
        liteQuietSinceMs = null
        expectedSpeakerSample = null; matchers.clear(); lastFullEmbedding.clear(); currentFullSpeakers.clear()
        registry.newEpoch()
        try {
            if (mode != SpeakerMode.TEXT_ONLY) {
                val file = models.directory("campplus").listFiles()?.firstOrNull { it.extension == "onnx" }
                    ?: error("CAM++ не установлен")
                val vadFile = models.directory("silero").listFiles()?.firstOrNull { it.extension == "onnx" }
                    ?: error("Silero VAD не установлен")
                embedding = SherpaEmbedding(file)
                speechGate = SileroSpeechGate(vadFile)
            }
            if (mode == SpeakerMode.FULL) {
                full = NemotronFullDiarizer(models.directory("nemotron")).also { it.start(sessionId, latestMs) }
            }
            currentMode = mode
        } catch (failure: Exception) {
            releaseSpeakerEngines()
            throw failure
        }
    }
    private fun releaseSpeakerEngines() {
        runCatching { full?.close() }; full = null
        runCatching { embedding?.close() }; embedding = null
        runCatching { speechGate?.close() }; speechGate = null
    }
    private fun processSpeaker(chunk: AudioChunk) {
        val expected = expectedSpeakerSample
        if (expected != null && expected != chunk.startSample) {
            // Never compare engine-local slots across missing audio.
            registry.newEpoch(); liteWindow.clear(); litePreviousVector?.fill(0f); litePreviousVector = null; liteVoiceId = null; matchers.clear()
            liteAnchorVector?.fill(0f); liteAnchorVector = null
            lastLiteDecision = 0; lastLiteEvidenceMs = 0; currentFullSpeakers.clear(); lastFullEmbedding.clear()
            liteQuietSinceMs = null
            full?.start(sessionId, chunk.startMs)
        }
        expectedSpeakerSample = chunk.startSample + chunk.pcm.size
        when (currentMode) {
            SpeakerMode.TEXT_ONLY -> Unit
            SpeakerMode.LITE -> processLite(chunk)
            SpeakerMode.FULL -> {
                if (fullFailed) return
                val raw = try { full?.acceptAudio(chunk).orEmpty() }
                catch (_: Exception) {
                    configureSpeaker(SpeakerMode.TEXT_ONLY)
                    onModeChanged(currentMode)
                    onStatus("Только текст · FULL остановлен")
                    onError("FULL недоступен на этом устройстве. Включён режим «Только текст». Можно выбрать LITE.")
                    return
                }
                val mapped = raw.map { it.copy(sessionSpeakerId = registry.resolve(it.sessionSpeakerId)) }
                currentFullSpeakers.addAll(mapped.map { it.sessionSpeakerId })
                synchronized(lock) { activities.addAll(mapped); trimActivities(chunk.endMs) }
                identifyFull(mapped, chunk.endMs)
                realign()
            }
        }
    }
    private fun processLite(chunk: AudioChunk) {
        val energy = sqrt(chunk.pcm.sumOf { (it * it).toDouble() } / chunk.pcm.size)
        val clipping = chunk.pcm.count { kotlin.math.abs(it) >= .99f }.toFloat() / chunk.pcm.size
        // Keep short natural inter-word pauses in the window. Energy never certifies speech.
        if (clipping > .01f) { rejectLiteWindow(clearWindow = true); liteQuietSinceMs = null; return }
        if (energy < .008) {
            if (liteQuietSinceMs == null) liteQuietSinceMs = chunk.startMs
            if (chunk.endMs - liteQuietSinceMs!! <= 500 && liteWindow.isNotEmpty()) appendLite(chunk)
            else liteWindow.clear()
            if (chunk.endMs - lastLiteEvidenceMs > 15_000) {
                liteVoiceId = null; litePreviousVector?.fill(0f); litePreviousVector = null
                liteAnchorVector?.fill(0f); liteAnchorVector = null
            }
            return
        }
        liteQuietSinceMs = null
        appendLite(chunk)
        if (liteWindow.size < 32_000 || chunk.endMs - lastLiteDecision < 750) return
        lastLiteDecision = chunk.endMs
        val window = liteWindow.toFloatArray()
        val speechFraction: Float
        val vector: FloatArray
        val verifiedContact: String?
        try {
            speechFraction = speechGate?.speechFraction(window) ?: 0f
            if (speechFraction < .7f || window.size / 16 * speechFraction < 1500) {
                rejectLiteWindow(clearWindow = false); return
            }
            val audio = AudioChunk(sessionId, liteStartMs * 16, 16000, window)
            if (!quality.evaluate(audio, listOf(SpeechSpan(audio.startMs, audio.endMs))).usableForProfile) {
                rejectLiteWindow(clearWindow = true); return
            }
            vector = embedding?.extract(window) ?: return
            val check = checkLiteSubwindows(window, vector)
            if (!check.first) {
                vector.fill(0f); rejectLiteWindow(clearWindow = true); return
            }
            verifiedContact = check.second
        } finally { window.fill(0f) }
        val binding = liteVoiceId?.let(store::binding)
        val anchorSimilarity = cosine(liteAnchorVector, vector)
        val requiredContinuity = if (binding?.source == BindingSource.MANUAL) .94 else .90
        if (liteVoiceId == null || anchorSimilarity < requiredContinuity || chunk.endMs - lastLiteEvidenceMs > 15_000) {
            newLiteVoice(vector)
        }
        var id = liteVoiceId!!
        var match = matchers.getOrPut(id) { ContactMatcher() }.identify(vector,
            embedding!!.modelId, embedding!!.modelVersion, contacts, profiles,
            (liteWindow.size * 1000L / 16000 * speechFraction).toLong(), chunk.endMs,
            automaticRecognition = preferences.automaticRecognition, hideExcluded = preferences.hideExcluded)
        val previousBinding = store.binding(id)
        val reliableMatch = match?.stable == true && match.contactId == verifiedContact
        if (!reliableMatch) {
            store.revokeAutomatic(id)
            if (previousBinding?.source == BindingSource.AUTOMATIC) {
                // A similar unknown voice must not inherit the excluded contact of the preceding turn.
                newLiteVoice(vector)
                id = liteVoiceId!!
                match = null
            }
        }
        litePreviousVector?.fill(0f)
        litePreviousVector = vector
        lastLiteEvidenceMs = chunk.endMs
        val activity = SpeakerActivity(id, liteStartMs, chunk.endMs)
        recordLiteVoiceEvidence(id, SpeechSpan(liteStartMs, chunk.endMs))
        synchronized(lock) { activities.add(activity); trimActivities(chunk.endMs) }
        if (match?.stable == true && match.contactId == verifiedContact) {
            recordLiteAutoEvidence(id, match.contactId, SpeechSpan(liteStartMs, chunk.endMs))
            store.bindAutomatic(id, match.contactId)
        }
        realign()
    }

    private fun cosine(a: FloatArray?, b: FloatArray): Double =
        if (a == null || a.size != b.size) -1.0 else a.indices.sumOf { (a[it] * b[it]).toDouble() }

    private fun newLiteVoice(vector: FloatArray) {
        liteVoiceId?.let { store.revokeAutomatic(it) }
        liteVoiceId = registry.resolve("lite:${++liteNext}")
        liteAnchorVector?.fill(0f); liteAnchorVector = vector.copyOf()
        synchronized(lock) { liteVoiceEvidence.getOrPut(liteVoiceId!!) { mutableListOf() } }
    }

    private fun rejectLiteWindow(clearWindow: Boolean) {
        liteVoiceId?.let { id ->
            val automatic = store.binding(id)?.source == BindingSource.AUTOMATIC
            store.revokeAutomatic(id)
            matchers[id]?.reset()
            if (automatic) {
                liteVoiceId = null
                liteAnchorVector?.fill(0f); liteAnchorVector = null
            }
        }
        if (clearWindow) liteWindow.clear()
        realign()
    }

    /** Overlapping subwindows are a consistency veto, never independent observations for matcher stability. */
    private fun checkLiteSubwindows(pcm: FloatArray, whole: FloatArray): Pair<Boolean, String?> {
        val engine = embedding ?: return false to null
        val vad = speechGate ?: return false to null
        val firstPcm = pcm.copyOfRange(0, 24_000)
        val lastPcm = pcm.copyOfRange(pcm.size - 24_000, pcm.size)
        var first: FloatArray? = null
        var last: FloatArray? = null
        try {
            val firstSpeech = vad.speechFraction(firstPcm)
            val lastSpeech = vad.speechFraction(lastPcm)
            if (firstSpeech < .8f || lastSpeech < .8f) return false to null
            val firstVector = engine.extract(firstPcm).also { first = it }
            val lastVector = engine.extract(lastPcm).also { last = it }
            if (cosine(firstVector, lastVector) < .90 || cosine(firstVector, whole) < .90 || cosine(lastVector, whole) < .90) return false to null
            val strict = MatchThresholds(ordinarySimilarity = .80f, ordinaryMargin = .16f,
                excludedSimilarity = .90f, excludedMargin = .22f,
                ordinaryObservations = 1, excludedObservations = 1, minimumSpeechMs = 1000)
            fun candidate(value: FloatArray, fraction: Float) = ContactMatcher(strict).identify(value,
                engine.modelId, engine.modelVersion, contacts, profiles, (1500 * fraction).toLong(), 0,
                automaticRecognition = preferences.automaticRecognition, hideExcluded = preferences.hideExcluded)?.contactId
            val a = candidate(firstVector, firstSpeech)
            val b = candidate(lastVector, lastSpeech)
            return true to a?.takeIf { it == b }
        } finally { firstPcm.fill(0f); lastPcm.fill(0f); first?.fill(0f); last?.fill(0f) }
    }

    private fun recordLiteVoiceEvidence(id: String, span: SpeechSpan) = synchronized(lock) {
        val spans = liteVoiceEvidence.getOrPut(id) { mutableListOf() }
        val previous = spans.lastOrNull()
        if (previous != null && span.startMs <= previous.endMs)
            spans[spans.lastIndex] = SpeechSpan(previous.startMs, maxOf(previous.endMs, span.endMs))
        else spans.add(span)
    }

    private fun recordLiteAutoEvidence(id: String, contact: String, span: SpeechSpan) = synchronized(lock) {
        val spans = liteAutoEvidence.getOrPut(id) { mutableListOf() }
        val previous = spans.lastOrNull()
        if (previous != null && previous.contactId == contact && span.startMs <= previous.span.endMs)
            spans[spans.lastIndex] = NamedEvidence(contact, SpeechSpan(previous.span.startMs, maxOf(previous.span.endMs, span.endMs)))
        else spans.add(NamedEvidence(contact, span))
    }

    private fun coveredBy(spans: List<SpeechSpan>, start: Long, end: Long): Boolean {
        var cursor = start
        for (span in spans.sortedBy { it.startMs }) {
            if (span.endMs <= cursor) continue
            if (span.startMs > cursor) return false
            cursor = maxOf(cursor, span.endMs)
            if (cursor >= end) return true
        }
        return false
    }

    private fun applyLiteConfidence(caption: Caption): Caption {
        val id = caption.speakerId ?: return caption
        val voice = liteVoiceEvidence[id] ?: return caption
        val binding = store.binding(id)
        val contact = binding?.contactId ?: caption.contactId
        val automatic = binding?.source != BindingSource.MANUAL && contact != null
        val voiceCovered = coveredBy(voice, caption.startMs, caption.endMs)
        val contactCovered = !automatic || coveredBy(liteAutoEvidence[id].orEmpty()
            .filter { it.contactId == contact }.map { it.span }, caption.startMs, caption.endMs)
        return caption.copy(uncertain = caption.uncertain || !voiceCovered || !contactCovered)
    }

    private fun recordFullAutoEvidence(id: String, contact: String, span: SpeechSpan) = synchronized(lock) {
        fullAutoEvidence.getOrPut(id) { mutableListOf() }
            .add(FullIdentityEvidence(contact, span, span.endMs + fullIdentityFreshnessMs))
    }

    private fun revokeFullAutomatic(id: String, fromMs: Long) {
        store.revokeAutomatic(id)
        synchronized(lock) {
            fullAutoEvidence[id]?.let { records ->
                records.indices.forEach { index ->
                    records[index] = records[index].copy(validUntilMs = minOf(records[index].validUntilMs, fromMs))
                }
            }
        }
    }

    /** Experimental score/freshness vetoes, not calibrated probabilities of speaker identity. */
    private fun applyFullConfidence(caption: Caption): Caption {
        val id = caption.speakerId ?: return caption
        if (id in liteVoiceEvidence) return caption
        val binding = store.binding(id)
        if (binding?.source == BindingSource.MANUAL) return caption
        val contact = caption.contactId ?: binding?.contactId ?: return caption
        if (contacts.none { it.id == contact && it.type == ContactType.EXCLUDED }) return caption
        val relevant = activities.filter { it.endMs > caption.startMs && it.startMs < caption.endMs }
        val clean = relevant.filter { it.sessionSpeakerId == id && !it.overlap && (it.score ?: 0f) >= .8f }
            .map { SpeechSpan(it.startMs, it.endMs) }
        val competing = relevant.any { it.sessionSpeakerId != id || it.overlap || (it.score ?: 0f) < .8f }
        val confidentCoverage = !competing && coveredBy(clean, caption.startMs, caption.endMs)
        val freshIdentity = fullAutoEvidence[id].orEmpty().any { evidence ->
            evidence.contactId == contact && evidence.span.startMs <= caption.endMs &&
                evidence.span.endMs <= caption.endMs + 3000 && caption.endMs <= evidence.validUntilMs &&
                caption.endMs - evidence.span.endMs <= fullIdentityFreshnessMs
        }
        return caption.copy(uncertain = caption.uncertain || !confidentCoverage || !freshIdentity)
    }
    private fun appendLite(chunk: AudioChunk) {
        if (liteWindow.isEmpty()) liteStartMs = chunk.startMs
        chunk.pcm.forEach { liteWindow.addLast(it) }
        while (liteWindow.size > 48_000) { liteWindow.removeFirst(); liteStartMs = chunk.endMs - 3000 }
    }
    private fun identifyFull(newActivity: List<SpeakerActivity>, nowMs: Long) {
        for (id in newActivity.map { it.sessionSpeakerId }.distinct()) {
            if (nowMs - (lastFullEmbedding[id] ?: -10_000) < 1000) continue
            lastFullEmbedding[id] = nowMs
            val newStart = newActivity.filter { it.sessionSpeakerId == id }.minOf { it.startMs }
            // Require one contiguous, single-speaker interval; never concatenate a mixture into a profile.
            val run = cleanFullRuns(id, nowMs - 4000, .8f).lastOrNull { it.endMs - it.startMs >= 2000 }
            if (run == null) { revokeFullAutomatic(id, newStart); matchers[id]?.reset(); continue }
            val start = maxOf(run.startMs, run.endMs - 3000)
            val pcm = samples(start, run.endMs) ?: continue
            val vector: FloatArray
            val speechFraction: Float
            try {
                speechFraction = speechGate?.speechFraction(pcm) ?: 0f
                if (speechFraction < .8f) { revokeFullAutomatic(id, start); matchers[id]?.reset(); continue }
                val audio = AudioChunk(sessionId, start * 16, 16000, pcm)
                if (!quality.evaluate(audio, listOf(SpeechSpan(audio.startMs, audio.endMs))).usableForProfile) {
                    revokeFullAutomatic(id, start); matchers[id]?.reset(); continue
                }
                vector = embedding?.extract(pcm) ?: continue
            } finally { pcm.fill(0f) }
            val match = try {
                matchers.getOrPut(id) { ContactMatcher() }.identify(vector,
                    embedding!!.modelId, embedding!!.modelVersion, contacts, profiles,
                    ((run.endMs - start) * speechFraction).toLong(), nowMs,
                    automaticRecognition = preferences.automaticRecognition, hideExcluded = preferences.hideExcluded)
            } finally { vector.fill(0f) }
            if (match?.stable == true) {
                val old = store.binding(id)
                if (old?.source == BindingSource.AUTOMATIC && old.contactId != match.contactId) revokeFullAutomatic(id, start)
                recordFullAutoEvidence(id, match.contactId, SpeechSpan(start, run.endMs))
                store.bindAutomatic(id, match.contactId)
            } else revokeFullAutomatic(id, start)
        }
    }

    /** Subtract every competing/overlap/low-confidence interval before merging contiguous FULL speech. */
    private fun cleanFullRuns(id: String, minimumStartMs: Long, minimumScore: Float): List<SpeechSpan> {
        val snapshot = synchronized(lock) { activities.filter { it.endMs > minimumStartMs } }
        val wanted = snapshot.filter { it.sessionSpeakerId == id && !it.overlap &&
            (it.score ?: 0f) >= minimumScore && it.endMs > minimumStartMs }
        val unsafe = snapshot.filter { it.sessionSpeakerId != id || it.overlap || (it.score ?: 0f) < minimumScore }
        val clean = wanted.flatMap { activity ->
            val start = maxOf(activity.startMs, minimumStartMs, 0)
            val end = activity.endMs
            val blockers = unsafe.filter { it.endMs > start && it.startMs < end }
            (listOf(start, end) + blockers.flatMap { listOf(maxOf(start, it.startMs), minOf(end, it.endMs)) })
                .distinct().sorted().zipWithNext().filter { (a, b) ->
                    b > a && blockers.none { it.startMs < b && it.endMs > a }
                }.map { (a, b) -> SpeechSpan(a, b) }
        }.sortedBy { it.startMs }
        return clean.fold(mutableListOf<SpeechSpan>()) { runs, span ->
            val previous = runs.lastOrNull()
            if (previous != null && span.startMs <= previous.endMs)
                runs[runs.lastIndex] = SpeechSpan(previous.startMs, maxOf(previous.endMs, span.endMs))
            else runs.add(span)
            runs
        }
    }

    /** Caller must obtain explicit consent. Session naming alone never calls this or trains a profile. */
    suspend fun rememberSpeaker(speakerId: String, contactId: String): List<VoiceProfile> = withContext(speakerWorker) {
        check(active && currentMode == SpeakerMode.FULL && !fullFailed && speakerId in currentFullSpeakers) {
            "Для сохранения из разговора нужен подтверждённый чистый голос FULL. Запишите образец отдельно в контактах."
        }
        check(contacts.any { it.id == contactId }) { "Контакт уже удалён. Сначала создайте контакт." }
        val engine = checkNotNull(embedding) { "Модель голоса недоступна. Запишите образец отдельно." }
        val vad = checkNotNull(speechGate) { "Проверка речи недоступна. Запишите образец отдельно." }
        // A 30 s volatile ring cannot justify distant or mixed material. Do not splice separate runs.
        val earliest = synchronized(lock) { recentAudio.firstOrNull()?.startMs } ?: latestMs
        val run = cleanFullRuns(speakerId, earliest, .8f).lastOrNull { it.endMs - it.startMs >= 20_000 }
            ?: error("Недостаточно 20 секунд непрерывной чистой речи одного собеседника. Запишите образец отдельно в контактах.")
        val start = maxOf(run.startMs, run.endMs - 25_000)
        val pcm = samples(start, run.endMs)
            ?: error("Чистая речь уже вышла из временного буфера. Запишите образец отдельно в контактах.")
        val accepted = mutableListOf<VoiceProfile>()
        var usableMs = 0L
        var reference: FloatArray? = null
        try {
            var offset = 0
            val windowSize = 40_000 // 2.5 s, without overlap or duplicating evidence.
            while (offset + windowSize <= pcm.size) {
                val window = pcm.copyOfRange(offset, offset + windowSize)
                try {
                    val speechFraction = vad.speechFraction(window)
                    check(speechFraction >= .9f) { "В речи есть длинные паузы или шум. Запишите чистый образец отдельно в контактах." }
                    val audio = AudioChunk(sessionId, start * 16 + offset, 16000, window)
                    val report = quality.evaluate(audio, listOf(SpeechSpan(audio.startMs, audio.endMs)))
                    check(report.usableForProfile) { "Образец слишком тихий, искажённый или содержит шум. Запишите его отдельно в контактах." }
                    val vector = engine.extract(window)
                    try {
                        reference?.let { first ->
                            val similarity = if (first.size == vector.size) first.indices.sumOf { (first[it] * vector[it]).toDouble() } else -1.0
                            check(similarity >= .8) { "Голос меняется или смешан с другим. Запишите образец отдельно в контактах." }
                        } ?: kotlin.run { reference = vector.copyOf() }
                        val cleanMs = (2500 * speechFraction).toLong()
                        accepted.add(VoiceProfile(contactId = contactId, modelId = engine.modelId, modelVersion = engine.modelVersion,
                            embedding = vector, quality = ProfileQuality(cleanMs, report.clippingFraction, overlap = false)))
                        usableMs += cleanMs
                    } finally { vector.fill(0f) }
                } finally { window.fill(0f) }
                offset += windowSize
            }
            check(usableMs >= 20_000) { "Меньше 20 секунд пригодной речи. Дополните образец отдельной записью в контактах." }
            accepted.toList()
        } finally { pcm.fill(0f); reference?.fill(0f) }
    }
    private fun samples(startMs: Long, endMs: Long): FloatArray? = synchronized(lock) {
        val chunks = recentAudio.filter { it.endMs > startMs && it.startMs < endMs }
        if (chunks.isEmpty() || chunks.first().startMs > startMs || chunks.last().endMs < endMs) return@synchronized null
        val start = startMs * 16; val end = endMs * 16
        val result = FloatArray((end - start).toInt())
        var written = 0
        var expected = start
        for (chunk in chunks) {
            if (chunk.sampleRate != 16000 || chunk.sessionId != sessionId) { result.fill(0f); return@synchronized null }
            val from = maxOf(0L, start - chunk.startSample).toInt()
            val to = minOf(chunk.pcm.size.toLong(), end - chunk.startSample).toInt()
            if (to > from) {
                if (chunk.startSample + from != expected || written + to - from > result.size) {
                    result.fill(0f); return@synchronized null
                }
                chunk.pcm.copyInto(result, written, from, to)
                written += to - from; expected += to - from
            }
        }
        if (written == result.size) result else { result.fill(0f); null }
    }
    private fun acceptResult(result: AsrResult) {
        synchronized(lock) {
            results[result.segmentId] = result
            firstSeen.putIfAbsent(result.segmentId, android.os.SystemClock.elapsedRealtime())
            while (results.size > 120) { val key = results.keys.first(); results.remove(key); firstSeen.remove(key) }
            results.entries.removeAll { latestMs - it.value.endMs > 60_000 }
            firstSeen.keys.retainAll(results.keys)
        }
        realign()
    }
    private fun realign() {
        synchronized(lock) {
            for (result in results.values) {
                val previous = store.allCaptions().filter { it.id == result.segmentId || it.id.startsWith("${result.segmentId}:") }
                val aligned = aligner.align(result, activities).map { fresh ->
                    val prior = previous.firstOrNull { it.id == fresh.id }
                        ?: previous.firstOrNull { it.startMs <= fresh.startMs && it.endMs >= fresh.endMs }
                    val confirmed = prior?.speakerId?.let { store.binding(it)?.status == BindingStatus.CONFIRMED } == true
                    val identity = if (prior?.isFinal == true && prior.speakerId != null && (!prior.uncertain || confirmed)) {
                        // Keep confirmed authorship, but late overlap/conflict MUST make the text visible again.
                        fresh.copy(speakerId = prior.speakerId, contactId = prior.contactId,
                            overlap = prior.overlap || fresh.overlap,
                            uncertain = fresh.uncertain || fresh.speakerId != prior.speakerId || prior.overlap)
                    } else fresh
                    applyFullConfidence(applyLiteConfidence(identity))
                }
                store.replaceSegment(result.segmentId, aligned)
            }
        }
        onChanged()
    }
    private fun trimActivities(now: Long) {
        activities.removeAll { now - it.endMs > 60_000 }
        val expired = liteVoiceEvidence.filter { (id, spans) ->
            id != liteVoiceId && spans.all { now - it.endMs > 60_000 }
        }.keys
        expired.forEach { liteVoiceEvidence.remove(it); liteAutoEvidence.remove(it) }
        fullAutoEvidence.values.forEach { records -> records.removeAll { now - it.validUntilMs > 60_000 } }
        fullAutoEvidence.entries.removeAll { it.value.isEmpty() }
    }
    fun visibleCaptions(): List<Caption> {
        val now = android.os.SystemClock.elapsedRealtime()
        return store.visibleCaptions(contacts, preferences.hideExcluded).filter { caption ->
            if (!active || currentMode == SpeakerMode.TEXT_ONLY || !preferences.hideExcluded ||
                contacts.none { it.type == ContactType.EXCLUDED } || caption.speakerId != null || caption.overlap) true
            else synchronized(lock) {
                val key = results.keys.firstOrNull { caption.id == it || caption.id.startsWith("$it:") }
                now - (firstSeen[key] ?: 0) >= 2500
            }
        }
    }
    fun metricsSnapshot(): PipelineMetrics = PipelineMetrics(
        if (capturedSamples == 0L) 0.0 else (asrComputeNs + speakerComputeNs) / 1e9 / (capturedSamples / 16000.0),
        dropped, store.allCaptions().size, latestMs)
    fun speakerName(id: String) = registry.label(id)
    fun bind(id: String, contactId: String?) { store.bindManual(id, contactId); onChanged() }
    fun undo() { store.undoLastBinding(); onChanged() }
    fun deleteContact(id: String) { store.deleteContact(id); onChanged() }
    suspend fun stop() {
        active = false
        asrQueue?.close(); speakerQueue?.close()
        withTimeoutOrNull(4000) { asrJob?.join(); speakerJob?.join() }
        asrJob?.cancelAndJoin(); speakerJob?.cancelAndJoin(); refreshJob?.cancelAndJoin()
        asrQueue = null; speakerQueue = null
        withContext(asrWorker) { asr?.close(); asr = null }
        withContext(speakerWorker) { releaseSpeakerEngines(); currentMode = SpeakerMode.TEXT_ONLY }
        synchronized(lock) { recentAudio.forEach { it.pcm.fill(0f) }; recentAudio.clear(); results.clear(); activities.clear(); firstSeen.clear() }
        liteWindow.clear(); litePreviousVector?.fill(0f); litePreviousVector = null
        liteAnchorVector?.fill(0f); liteAnchorVector = null
        synchronized(lock) { liteVoiceEvidence.clear(); liteAutoEvidence.clear(); fullAutoEvidence.clear() }
        store.clear()
        onChanged()
    }
    override fun close() { scope.cancel(); asrWorker.close(); speakerWorker.close() }
}
