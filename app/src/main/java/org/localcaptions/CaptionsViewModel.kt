package org.localcaptions

import android.app.Application
import android.os.PowerManager
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.localcaptions.audio.*
import org.localcaptions.core.*
import org.localcaptions.data.*
import org.localcaptions.ml.*
import org.localcaptions.ui.*

class CaptionsViewModel(app: Application) : AndroidViewModel(app) {
    private val repository = ContactRepository(app)
    private val summaryRepository = SummaryRepository(app)
    private val summaryBuffer = SummarySessionBuffer()
    private val summarizer: ConversationSummarizer = RussianExtractiveSummarizer(maxInputCharacters = 1_000_000)
    @Volatile private var summaryPreferenceEnabled = true
    private var conversationStartedAt: Long? = null
    private var conversationZoneId = java.time.ZoneId.systemDefault().id
    private val settings = PreferenceRepository(app)
    private val models = ModelRepository(app)
    private val capture = AudioCapture(app)
    private val pipeline = CaptionPipeline(models)
    private val operations = Mutex()
    private val mutable = MutableStateFlow(AppUiState(busy = true, status = "Подготовка локальных моделей…"))
    val state: StateFlow<AppUiState> = mutable.asStateFlow()
    @Volatile private var contacts = emptyList<Contact>()
    @Volatile private var profiles = emptyList<VoiceProfile>()
    @Volatile private var enrollment: EnrollmentRecorder? = null
    private var enrollmentSession: String? = null
    private var probeTarget: String? = null
    private var probeRing = PcmRingBuffer(capacitySeconds = 6)
    private var probeTimer: Job? = null
    private var probeEvaluator: VoiceProbe? = null
    private var stopping = false
    private var activeSession: String? = null
    @Volatile private var lastCapturedSample = 0L
    private var pauseAtMs = 0L
    @Volatile private var screenVisible = false
    private val power = app.getSystemService(PowerManager::class.java)
    private val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
        if (status >= PowerManager.THERMAL_STATUS_SEVERE) {
            update { it.copy(error = "Телефон нагрелся. Остановите разговор или выберите экономный режим. Выбранные настройки не менялись.") }
        }
    }
    init {
        capture.onDevices = ::refreshInputs
        capture.onRoute = { name ->
            val previous = state.value.actualInput
            update { it.copy(actualInput = name) }
            if (state.value.listening && previous != name) viewModelScope.launch {
                operations.withLock {
                    runCatching { pipeline.resetSpeakerEpoch() }.onFailure { error("Определение голосов после смены микрофона недоступно") }
                }
            }
        }
        capture.onLevel = { level -> update { it.copy(signalLevel = level,
            enrollment = it.enrollment?.takeIf { e -> e.recording }?.copy(signalLevel = level) ?: it.enrollment) } }
        capture.onError = { message -> update { it.copy(error = message) } }
        capture.onInterrupted = { message ->
            if (state.value.listening) pause(message)
            else if (state.value.enrollment?.recording == true) { error(message); stopEnrollment() }
        }
        pipeline.onError = { message -> update { it.copy(error = message) } }
        pipeline.onModeChanged = { mode -> preference { it.copy(speakerMode = mode) } }
        pipeline.onStatus = { message -> update { it.copy(status = message) } }
        pipeline.onMetrics = { metrics -> update { it.copy(diagnosticSummary = metrics + " · thermal: ${power.currentThermalStatus}") } }
        pipeline.onChanged = ::refreshCaptions
        power.addThermalStatusListener(app.mainExecutor, thermalListener)
        viewModelScope.launch {
            settings.preferences.collect { prefs ->
                summaryPreferenceEnabled = prefs.saveSummaries
                summaryBuffer.setEnabled(prefs.saveSummaries)
                // Persisted Android device IDs may change after reconnect/reboot. Revalidate each launch.
                val actualPrefs = if (prefs.preferBuiltInInput) prefs.copy(preferredInputId = capture.builtInId()) else prefs
                update { it.copy(preferences = actualPrefs) }
                pipeline.updatePreferences(actualPrefs)
                refreshCaptions()
            }
        }
        viewModelScope.launch {
            summaryRepository.summaries.catch {
                error("Не удалось открыть защищённую историю итогов разговора")
            }.collect { summaries -> update { it.copy(summaries = summaries) } }
        }
        viewModelScope.launch {
            combine(repository.contacts, repository.voiceProfiles) { c, p -> c to p }.catch {
                update { it.copy(error = "Не удалось открыть защищённые контакты. Данные не отправляются в сеть.") }
            }.collect { (c, p) ->
                contacts = c; profiles = p
                pipeline.updateContacts(c, p)
                update { it.copy(contacts = c, profileCounts = p.groupingBy { it.contactId }.eachCount()) }
                refreshCaptions()
            }
        }
        viewModelScope.launch {
            runCatching {
                withContext(Dispatchers.IO) { models.installBundled { message -> update { it.copy(status = message) } } }
            }.onFailure { update { it.copy(error = "Не удалось подготовить модели. Проверьте свободное место и переустановите пакет моделей.") } }
            refreshModels()
            refreshInputs()
            update { it.copy(busy = false, status = "Готово к разговору · всё на телефоне") }
        }
    }
    private fun update(transform: (AppUiState) -> AppUiState) { mutable.update(transform) }
    fun error(message: String) = update { it.copy(error = message) }
    private fun preference(transform: (AppPreferences) -> AppPreferences) { viewModelScope.launch { settings.update(transform) } }
    fun actions(requestMicrophone: (() -> Unit) -> Unit): AppActions = AppActions(
        onStart = { requestMicrophone { start() } }, onStop = ::stop,
        onPause = { pause(null) },
        onMode = ::mode,
        onTextSize = { size -> preference { it.copy(textSizeSp = size) } },
        onTheme = { theme -> preference { it.copy(theme = theme) } },
        onHideExcluded = { enabled -> preference { it.copy(hideExcluded = enabled) } },
        onAutomaticRecognition = { enabled -> preference { it.copy(automaticRecognition = enabled) } },
        onKeepScreenOn = { enabled -> preference { it.copy(keepScreenOn = enabled) } },
        onSaveSummaries = { enabled ->
            // Destroy the volatile text immediately when disabled, without waiting for DataStore IO.
            summaryPreferenceEnabled = enabled
            summaryBuffer.setEnabled(enabled)
            preference { it.copy(saveSummaries = enabled) }
        },
        onDeleteSummary = { id -> viewModelScope.launch { operations.withLock {
            runCatching { summaryRepository.delete(id) }.onFailure { error("Не удалось удалить итог разговора") }
        } } },
        onDeleteAllSummaries = { viewModelScope.launch { operations.withLock {
            runCatching { summaryRepository.deleteAll() }.onFailure { error("Не удалось очистить историю итогов") }
        } } },
        onInput = ::selectInput, onRefreshInputs = ::refreshInputs,
        onAsrModel = ::asrModel,
        onSaveContact = { contact -> viewModelScope.launch {
            runCatching { repository.upsert(contact.copy(updatedAt = System.currentTimeMillis())) }
                .onFailure { error("Не удалось сохранить контакт") }
        } },
        onDeleteContact = { id -> viewModelScope.launch { operations.withLock {
            if (state.value.enrollment?.contactId == id) discardEnrollmentLocked()
            runCatching { repository.delete(id); summaryBuffer.deleteContact(id); pipeline.deleteContact(id) }.onFailure { error("Не удалось удалить контакт") }
        } } },
        onStartEnrollment = { id -> requestMicrophone { startEnrollment(id) } },
        onStopEnrollment = ::stopEnrollment,
        onSaveEnrollment = ::saveEnrollment,
        onCancelEnrollment = ::cancelEnrollment,
        onTestVoice = { id -> requestMicrophone { testVoice(id) } },
        onBindSpeaker = { speaker, contact -> summaryBuffer.bindManual(speaker, contact); pipeline.bind(speaker, contact) },
        onRememberSpeaker = { speaker, contact -> rememberSpeaker(speaker, contact) },
        onUndoBinding = { pipeline.undo(); summaryBuffer.undoBinding(); refreshCaptions() },
        onInstallModel = { _ -> installModels() },
        onCancelInstall = { _ -> error("Модели уже входят в APK. Локальная проверка целостности завершится автоматически.") },
        onDismissError = { update { it.copy(error = null) } },
    )
    private fun refreshModels() {
        val tone = models.isInstalled("tone"); val camp = models.isInstalled("campplus"); val full = models.isInstalled("nemotron")
        val giga = models.isInstalled("gigaam-v4")
        update { it.copy(liteModeAvailable = camp, fullModeAvailable = full,
            models = listOf(
                UiModel("t-one", "T-one · русский", "Потоковые субтитры", "Локальная ONNX-модель, 8 кГц. Входит в APK; сегментные отметки времени приблизительные.", tone, selectableAsr = true),
                UiModel("campplus", "CAM++", "Знакомые голоса", "Голосовые векторы локально. Пороги требуют проверки на ваших голосах.", camp),
                UiModel("nemotron", "Nemotron · FULL", "До 8 собеседников", "LiteRT GPU FP32, low-latency, AOSC/FIFO. Совместимость и скорость проверяются на телефоне.", full),
                UiModel("gigaam-v4", "GigaAM-v4 · русский/английский", "Потоковое распознавание речи",
                    "ONNX CPU · шаг 160 мс. Проверка на этом телефоне продолжается; сравнение качества с T-one пока не завершено.",
                    giga, selectableAsr = true),
            )) }
    }
    private fun installModels() { viewModelScope.launch { operations.withLock {
        update { it.copy(busy = true) }
        runCatching { withContext(Dispatchers.IO) { models.installBundled() } }.onFailure { error("Не удалось установить модели") }
        refreshModels(); update { it.copy(busy = false) }
    } } }
    private fun refreshInputs() {
        val inputs = capture.inputs().map { UiAudioInput(it.id, it.name, it.detail) }
        update { it.copy(inputs = inputs) }
    }
    private fun asrModel(id: String) { viewModelScope.launch { operations.withLock {
        if (state.value.listening || state.value.paused) {
            error("Завершите разговор перед сменой модели распознавания")
            return@withLock
        }
        if (id !in setOf("t-one", "gigaam-v4")) { error("Эта модель распознавания недоступна"); return@withLock }
        val catalogId = if (id == "t-one") "tone" else "gigaam-v4"
        if (!models.isInstalled(catalogId)) { error("Сначала установите и проверьте выбранную модель распознавания"); return@withLock }
        settings.update { it.copy(asrModel = id) }
    } } }
    private fun refreshCaptions() {
        recordSummaryCaptions()
        val byId = contacts.associateBy { it.id }
        val captions = pipeline.visibleCaptions().map { caption ->
            val contact = byId[caption.contactId]
            val detected = caption.detectedSpeakerIds.distinct()
            val speakerChange = !caption.overlap && caption.speakerId == null && detected.size > 1
            val name = when {
                caption.overlap -> "Говорят одновременно"
                speakerChange -> "Смена голоса: ${detected.joinToString(", ", transform = pipeline::speakerName)}"
                else -> contact?.name ?: caption.speakerId?.let(pipeline::speakerName) ?: "Голос не определён"
            }
            UiCaption(caption.id, caption.speakerId, name, caption.text, caption.isFinal, caption.overlap, caption.uncertain,
                "%02d:%02d".format(caption.startMs / 60_000, caption.startMs / 1000 % 60), contact?.color ?: anonymousSpeakerColor(caption.speakerId),
                speakerChange = speakerChange)
        }
        update { it.copy(captions = captions, canUndoBinding = pipeline.store.canUndo) }
    }
    private fun anonymousSpeakerColor(speakerId: String?): Long {
        if (speakerId == null) return 0xFF68736D
        val colors = longArrayOf(0xFF276A62, 0xFF3769A5, 0xFF98602A, 0xFF81569F,
            0xFF9C4F70, 0xFF557534, 0xFF247985, 0xFF8C6348)
        val number = speakerId.substringAfterLast(':').toIntOrNull() ?: speakerId.hashCode()
        return colors[Math.floorMod(number - 1, colors.size)]
    }
    private fun recordSummaryCaptions() {
        summaryBuffer.record(pipeline.store.summarySnapshot(), pipeline::speakerName)
    }
    private fun start() { viewModelScope.launch { operations.withLock {
        if (state.value.listening || state.value.busy || state.value.enrollment != null) return@withLock
        update { it.copy(busy = true, error = null, status = "Запуск моделей…") }
        try {
            val chosenAsr = state.value.preferences.asrModel
            check(models.isInstalled(if (chosenAsr == "gigaam-v4") "gigaam-v4" else "tone")) { "Выбранная модель распознавания не установлена" }
            val mode = state.value.preferences.speakerMode
            val session: String
            val startSample: Long
            val resuming = state.value.paused && activeSession != null
            if (resuming) {
                session = activeSession!!
                startSample = lastCapturedSample + (android.os.SystemClock.elapsedRealtime() - pauseAtMs).coerceAtLeast(0) * 16
            } else {
                summaryBuffer.clear()
                conversationStartedAt = null
                session = pipeline.start(mode)
                activeSession = session
                lastCapturedSample = 0
                startSample = 0
            }
            check(screenVisible) { "Откройте экран приложения перед началом записи" }
            capture.startAt(session, validInput(), startSample) { chunk ->
                lastCapturedSample = chunk.startSample + chunk.pcm.size
                pipeline.accept(chunk)
            }
            if (!resuming) {
                conversationStartedAt = System.currentTimeMillis()
                conversationZoneId = java.time.ZoneId.systemDefault().id
                summaryBuffer.begin(summaryPreferenceEnabled)
                recordSummaryCaptions()
            }
            update { it.copy(listening = true, paused = false, busy = false, status = "Идёт разговор · обработка на телефоне") }
        } catch (_: Exception) {
            withContext(Dispatchers.IO) { capture.stop() }
            if (!state.value.paused) {
                summaryBuffer.clear(); conversationStartedAt = null
                pipeline.stop(); activeSession = null
            }
            update { it.copy(listening = false, busy = false, status = "Не удалось начать разговор",
                error = "Не удалось запустить выбранный режим. Проверьте микрофон; для FULL попробуйте LITE или «Только текст».") }
        }
    } } }
    private fun validInput(): Int? {
        val id = state.value.preferences.preferredInputId
        if (state.value.preferences.preferBuiltInInput) return checkNotNull(capture.builtInId()) {
            "Встроенный микрофон недоступен. Выберите аудиовход явно."
        }
        return if (id != null && capture.inputs().none { it.id == id }) {
            error("Выбранный микрофон недоступен. Запрошен встроенный микрофон телефона; проверьте фактический вход.")
            checkNotNull(capture.builtInId()) { "Встроенный микрофон недоступен. Выберите аудиовход явно." }
        } else id
    }
    fun stop() { if (stopping) return; stopping = true
        val endedAt = System.currentTimeMillis()
        capture.requestStop()
        viewModelScope.launch { operations.withLock {
            val startedAt = conversationStartedAt
            var enginesStopped = false
            var savedSummary = false
            update { it.copy(busy = true, status = "Завершение разговора…") }
            try {
                withContext(Dispatchers.IO) { capture.stop() }
                // Capture before the reader is cleared; onChanged also collects the final ASR flush.
                recordSummaryCaptions()
                pipeline.stop()
                enginesStopped = true
                if (activeSession != null && startedAt != null && summaryPreferenceEnabled) {
                    val input = summaryBuffer.snapshot(contacts, state.value.preferences.hideExcluded)
                    if (input.utterances.isNotEmpty()) {
                        update { it.copy(savingSummary = true, status = "Выбираем ключевые реплики на телефоне…") }
                        // All ASR/FULL native resources have been released before summary CPU work.
                        val summary = withContext(Dispatchers.Default) {
                            summarizer.summarize(input.utterances, startedAt, maxOf(endedAt, startedAt),
                                conversationZoneId, input.coverageNote)
                        }
                        if (summary != null && summaryPreferenceEnabled) {
                            summaryRepository.save(summary)
                            savedSummary = true
                        }
                    }
                }
            } catch (_: Exception) {
                pipeline.store.clear()
                error(if (enginesStopped) "Разговор завершён, но итог не сохранён. История предыдущих разговоров доступна."
                    else "При завершении записи возникла ошибка. Текст очищен; если микрофон недоступен, перезапустите приложение.")
            } finally {
                summaryBuffer.clear()
                conversationStartedAt = null
                activeSession = null
                update { it.copy(listening = false, paused = false, busy = false, savingSummary = false,
                    captions = emptyList(), signalLevel = 0f,
                    status = if (savedSummary) "Разговор завершён · ключевые реплики сохранены в истории" else "Разговор завершён · текст очищен") }
                stopping = false
            }
        } }
    }
    private fun mode(mode: SpeakerMode) { viewModelScope.launch { operations.withLock {
        if (state.value.enrollment != null) { error("Сначала завершите запись голосового образца"); return@withLock }
        val old = state.value.preferences.speakerMode
        if (old == mode) return@withLock
        update { it.copy(busy = true, status = "Переключение режима…") }
        try {
            if (state.value.listening || state.value.paused) pipeline.switchMode(mode)
            settings.update { it.copy(speakerMode = mode) }
            update { it.copy(status = if (it.listening) "Идёт разговор · обработка на телефоне" else "Готово к разговору") }
        } catch (failure: Exception) {
            update { it.copy(error = failure.message ?: "Не удалось переключить режим",
                status = if (pipeline.effectiveMode == SpeakerMode.TEXT_ONLY) "Текст работает · определение голосов недоступно" else "Предыдущий режим восстановлен") }
            settings.update { it.copy(speakerMode = pipeline.effectiveMode) }
        } finally { update { it.copy(busy = false) } }
    } } }
    private fun selectInput(id: Int?) { viewModelScope.launch { operations.withLock {
        if (state.value.enrollment?.recording == true) { error("Сначала завершите запись образца"); return@withLock }
        if (id != null && capture.inputs().none { it.id == id }) { error("Микрофон недоступен"); return@withLock }
        capture.selectInput(id)
        settings.update { it.copy(preferredInputId = id, preferBuiltInInput = id != null && id == capture.builtInId()) }
        // Requesting a route does not change outputs. Engine epoch resets on the next verified route if needed.
    } } }
    private fun startEnrollment(id: String) { viewModelScope.launch { operations.withLock {
        if (state.value.listening || state.value.paused || state.value.busy) { error("Завершите разговор перед записью профиля"); return@withLock }
        if (state.value.enrollment?.recording == true) { error("Сначала остановите текущую запись"); return@withLock }
        if (contacts.none { it.id == id }) { error("Сначала сохраните контакт"); return@withLock }
        update { it.copy(busy = true, error = null) }
        try {
            enrollment?.close()
            val recorder = EnrollmentRecorder(models).also { enrollment = it }
            recorder.onUpdate = progressUpdate@{ progress ->
                if (enrollment !== recorder) return@progressUpdate
                val wasRecording = state.value.enrollment?.recording == true
                update { it.copy(enrollment = progress) }
                if (wasRecording && !progress.recording) viewModelScope.launch {
                    operations.withLock {
                        if (enrollment === recorder && state.value.enrollment?.recording != true && probeTarget == null)
                            withContext(Dispatchers.IO) { capture.stop() }
                    }
                }
            }
            recorder.onError = ::error
            recorder.start(id)
            val session = "enroll-${java.util.UUID.randomUUID()}".also { enrollmentSession = it }
            check(screenVisible) { "Откройте экран приложения перед записью профиля" }
            capture.start(session, validInput(), recorder::accept)
        } catch (_: Exception) {
            withContext(Dispatchers.IO) { capture.stop() }
            val failed = enrollment
            enrollment = null
            runCatching { failed?.stop() }; failed?.close()
            update { it.copy(enrollment = null, signalLevel = 0f) }
            error("Не удалось начать запись образца. Проверьте микрофон и модели.")
        }
        update { it.copy(busy = false) }
    } } }
    private fun stopEnrollment() {
        if (probeTarget != null) { finishProbe(); return }
        viewModelScope.launch { operations.withLock {
            withContext(Dispatchers.IO) { capture.stop() }
            enrollment?.stop()
        } }
    }
    private fun saveEnrollment() { viewModelScope.launch { operations.withLock {
        if (state.value.enrollment?.canSave != true) { error("Нужно больше качественной речи"); return@withLock }
        update { it.copy(busy = true) }
        try {
            withContext(Dispatchers.IO) { capture.stop() }
            enrollment?.stop()
            val count = enrollment?.save(repository) ?: 0
            check(count > 0)
            enrollment?.close(); enrollment = null
            update { it.copy(enrollment = null, status = "Голосовой профиль сохранён · попробуйте новую фразу") }
        } catch (_: Exception) { error("Образец не сохранён. Запишите больше чистой речи одного человека.") }
        finally { update { it.copy(busy = false) } }
    } } }
    private fun cancelEnrollment() { viewModelScope.launch { operations.withLock { discardEnrollmentLocked() } } }
    private suspend fun discardEnrollmentLocked() {
        probeTimer?.cancel(); probeTimer = null; probeTarget = null
        withContext(Dispatchers.IO) { capture.stop() }
        probeRing.clear(); probeEvaluator?.close(); probeEvaluator = null
        val old = enrollment; enrollment = null
        runCatching { old?.stop() }; old?.close()
        update { it.copy(enrollment = null, signalLevel = 0f) }
    }
    private fun testVoice(id: String) { viewModelScope.launch { operations.withLock {
        if (state.value.listening || state.value.paused || state.value.busy || state.value.enrollment?.recording == true) {
            error("Сначала остановите запись или разговор"); return@withLock
        }
        if (profiles.none { it.contactId == id }) {
            error("У контакта ещё нет голосового профиля. Запишите образец с согласия собеседника."); return@withLock
        }
        enrollment?.close(); enrollment = null
        probeTarget = id; probeRing.clear()
        update { it.copy(enrollment = UiEnrollment(id, recording = true,
            qualityMessage = "Произнесите новую естественную фразу в течение шести секунд. Запись используется только для проверки и не сохраняется.", isProbe = true)) }
        try {
            check(screenVisible) { "Откройте экран приложения перед проверкой голоса" }
            capture.start("probe-${java.util.UUID.randomUUID()}", validInput()) { chunk ->
                probeRing.append(chunk)
                update { old -> old.copy(enrollment = old.enrollment?.copy(elapsedSeconds = (probeRing.durationMs / 1000).toInt(), signalLevel = old.signalLevel)) }
            }
            probeTimer = viewModelScope.launch { delay(6000); finishProbe() }
        } catch (_: Exception) {
            probeTarget = null; probeRing.clear()
            update { it.copy(enrollment = null, error = "Не удалось записать проверочную фразу") }
        }
    } } }
    private fun finishProbe() { viewModelScope.launch { operations.withLock {
        val id = probeTarget ?: return@withLock
        probeTarget = null; probeTimer?.cancel(); probeTimer = null
        withContext(Dispatchers.IO) { capture.stop() }
        val audio = probeRing.snapshot()
        probeRing.clear()
        update { it.copy(enrollment = it.enrollment?.copy(recording = false, busy = true, signalLevel = 0f,
            qualityMessage = "Сравниваем новую фразу с защищёнными профилями…")) }
        try {
            val target = contacts.firstOrNull { it.id == id } ?: throw IllegalStateException("Контакт удалён")
            check(audio != null)
            val probe = VoiceProbe(models).also { probeEvaluator = it }
            val result = probe.evaluate(audio, target, contacts, profiles)
            update { it.copy(enrollment = it.enrollment?.copy(busy = false, qualityMessage = result)) }
        } catch (_: Exception) {
            update { it.copy(enrollment = it.enrollment?.copy(busy = false, qualityMessage = "Не удалось проверить голос. Повторите запись в тихом месте.")) }
        } finally { audio?.pcm?.fill(0f); probeEvaluator?.close(); probeEvaluator = null }
    } } }
    private fun rememberSpeaker(speaker: String, contact: String) { viewModelScope.launch { operations.withLock {
        runCatching {
            val voices = pipeline.rememberSpeaker(speaker, contact)
            repository.saveProfiles(voices, consent = true)
            update { it.copy(status = "Голосовой профиль сохранён с согласия собеседника") }
        }.onFailure { error("Недостаточно чистой речи одного человека. Остановите разговор и запишите образец в карточке контакта.") }
    } } }
    private fun pause(message: String?) {
        capture.requestStop()
        viewModelScope.launch { operations.withLock {
        if (!state.value.listening) return@withLock
        pauseAtMs = android.os.SystemClock.elapsedRealtime()
        withContext(Dispatchers.IO) { capture.stop() }
        update { it.copy(listening = false, paused = true, signalLevel = 0f,
            status = "Разговор на паузе · микрофон освобождён", error = message ?: it.error) }
    } } }
    /** Foreground-only capture; a paused conversation remains volatile until ended or process death. */
    fun onForeground() { screenVisible = true }
    fun onBackground() {
        screenVisible = false
        // AudioRecord must stop now, even when operations is occupied compiling a GPU graph.
        // Serialized cleanup below can finish later; it cannot start another capture in the background.
        capture.requestStop()
        if (state.value.enrollment?.recording == true) stopEnrollment()
        if (state.value.listening) pause("Приложение было свёрнуто. Нажмите «Продолжить разговор», когда будете готовы.")
    }
    override fun onCleared() {
        power.removeThermalStatusListener(thermalListener)
        capture.close()
        summaryBuffer.clear(); conversationStartedAt = null
        probeTimer?.cancel(); probeTarget = null; probeRing.clear(); probeEvaluator?.close(); probeEvaluator = null
        val oldEnrollment = enrollment; enrollment = null
        // Complete native cleanup on the owning workers, even when another engine reports an error.
        CoroutineScope(Dispatchers.Default).launch {
            try { pipeline.stop() }
            finally { pipeline.close(); oldEnrollment?.close(); repository.close(); summaryRepository.close() }
        }
    }
}
