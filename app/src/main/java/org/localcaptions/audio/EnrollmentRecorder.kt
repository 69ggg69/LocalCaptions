package org.localcaptions.audio

import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min
import kotlin.math.sqrt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.EnrollmentIssue
import org.localcaptions.core.EnrollmentQualityEvaluator
import org.localcaptions.core.EnrollmentReport
import org.localcaptions.core.PcmRingBuffer
import org.localcaptions.core.SpeechSpan
import org.localcaptions.core.VoiceProfile
import org.localcaptions.data.ContactRepository
import org.localcaptions.ml.ModelRepository
import org.localcaptions.ml.SherpaEmbedding
import org.localcaptions.ml.SileroSpeechGate
import org.localcaptions.ui.UiEnrollment

/**
 * One consenting speaker, no other conversation. The host owns the only AudioCapture and feeds
 * this helper; it never opens a microphone or writes PCM to disk. Callbacks run on its worker.
 * VAD detects speech, not speaker identity or overlap. Registration cannot certify their absence.
 */
class EnrollmentRecorder(private val models: ModelRepository) : AutoCloseable {
    var onUpdate: (UiEnrollment) -> Unit = {}
    var onError: (String) -> Unit = {}

    private sealed interface Command {
        class Pcm(val chunk: AudioChunk) : Command
        class Work(val run: suspend () -> Unit, val cancel: () -> Unit) : Command
    }
    private val dispatcher = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "captions-enrollment")
    }.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + dispatcher)
    private val accepting = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    private val overflow = AtomicBoolean(false)
    private val commands = Channel<Command>(32, onUndeliveredElement = { command ->
        when (command) {
            is Command.Pcm -> command.chunk.pcm.fill(0f)
            is Command.Work -> command.cancel()
        }
    })
    private val ring = PcmRingBuffer(16000, 30)
    private val evaluator = EnrollmentQualityEvaluator()
    private var gate: SileroSpeechGate? = null
    private var state: UiEnrollment? = null
    private var report: EnrollmentReport? = null
    private var spans = emptyList<SpeechSpan>()
    private var recording = false
    private var receivedSamples = 0L
    private var lastAnalysisSample = 0L
    private var progressSpeechMs = 0L
    private var previousEnd: Long? = null
    private var sourceSession: String? = null

    init {
        scope.launch {
            try {
                for (command in commands) when (command) {
                    is Command.Work -> command.run()
                    is Command.Pcm -> try {
                        if (recording) process(command.chunk)
                    } catch (cancelled: CancellationException) { throw cancelled }
                    catch (_: Exception) { abort("Не удалось проверить запись голоса. Повторите запись в тихом месте.") }
                    finally { command.chunk.pcm.fill(0f) }
                }
            } finally {
                accepting.set(false)
                gate?.close(); gate = null
                ring.clear(); spans = emptyList(); report = null
                commands.cancel()
                dispatcher.close()
            }
        }.invokeOnCompletion {
            // Also covers closing immediately after construction, before the coroutine starts.
            commands.cancel()
            dispatcher.close()
        }
    }

    /** The host must obtain explicit consent before invoking start. A binding alone is insufficient. */
    suspend fun start(contactId: String) = onWorker {
        require(contactId.isNotBlank())
        accepting.set(false)
        recording = false
        gate?.close(); gate = null
        ring.clear(); spans = emptyList(); report = null
        receivedSamples = 0; lastAnalysisSample = 0; progressSpeechMs = 0
        previousEnd = null; sourceSession = null; overflow.set(false)
        state = UiEnrollment(contactId, busy = true, qualityMessage = "Подготовка проверки речи…")
        publish()
        try {
            check(models.isInstalled("campplus") && models.isInstalled("silero")) {
                "Установите и проверьте модели CAM++ и Silero перед записью профиля."
            }
            gate = SileroSpeechGate(File(models.directory("silero"), "silero_vad.onnx"))
            recording = true
            state = UiEnrollment(contactId, recording = true,
                qualityMessage = "Говорит только этот человек. Говорите естественно 20–30 секунд; остальные пусть помолчат.")
            accepting.set(true)
            publish()
        } catch (error: Exception) {
            abort(error.message ?: "Не удалось подготовить запись голоса.")
            throw error
        }
    }

    /** Nonblocking audio-thread entry. A defensive copy prevents sharing mutable PCM with ASR. */
    fun accept(chunk: AudioChunk) {
        if (!accepting.get() || closed.get()) return
        if (chunk.sampleRate != 16000 || chunk.pcm.size > 16000) {
            overflow.set(true)
            return
        }
        val owned = AudioChunk(chunk.sessionId, chunk.startSample, chunk.sampleRate, chunk.pcm.copyOf())
        if (!commands.trySend(Command.Pcm(owned)).isSuccess) {
            owned.pcm.fill(0f)
            overflow.set(true)
        }
    }

    /** Stop AudioCapture in the host too. Drains already accepted chunks before final assessment. */
    suspend fun stop() {
        accepting.set(false)
        onWorker {
            if (recording) try { finish() }
            catch (error: Exception) {
                abort("Не удалось проверить запись голоса. Повторите запись.")
                throw error
            }
        }
    }

    /** Saves several normalized samples after quality and consent gates; no raw audio is retained. */
    suspend fun save(repository: ContactRepository): Int = onWorker {
        check(!recording) { "Сначала остановите запись" }
        val current = checkNotNull(state) { "Сначала запишите голос" }
        check(report?.readyToSave == true && current.canSave) { "Нужно не менее 20 секунд пригодной речи" }
        val audio = checkNotNull(ring.snapshot()) { "Запись уже очищена. Запишите голос снова." }
        val vectors = mutableListOf<VoiceProfile>()
        state = current.copy(busy = true, canSave = false, qualityMessage = "Создание защищённых голосовых образцов…")
        publish()
        val speech = speechOnly(audio, spans)
        try {
            check(speech.size >= 16000 * 20) { "Недостаточно чистой речи для профиля" }
            SherpaEmbedding(File(models.directory("campplus"), "campplus.onnx")).use { engine ->
                var cursor = 0
                while (speech.size - cursor >= 24000) {
                    var length = min(48000, speech.size - cursor)
                    val remaining = speech.size - cursor - length
                    if (remaining in 1 until 24000 && length - (24000 - remaining) >= 24000)
                        length -= 24000 - remaining
                    val samples = speech.copyOfRange(cursor, cursor + length)
                    try {
                        val part = AudioChunk(audio.sessionId, 0, 16000, samples)
                        val quality = evaluator.evaluate(part, listOf(SpeechSpan(0, part.endMs)))
                        check(quality.usableForProfile) { "Один из образцов не прошёл проверку качества. Повторите запись." }
                        val vector = engine.extract(samples)
                        try {
                            vectors.add(VoiceProfile(contactId = current.contactId, modelId = engine.modelId,
                                modelVersion = engine.modelVersion, embedding = vector, quality = quality.quality))
                        } finally { vector.fill(0f) }
                    } finally { samples.fill(0f) }
                    cursor += length
                }
            }
            check(vectors.size >= 3) { "Недостаточно независимых голосовых образцов" }
            // Experimental consistency guard, not a calibrated identity probability. Prefer rerecording
            // inconsistent material to silently enrolling multiple people's voices into one contact.
            check(consistent(vectors)) { "Образцы слишком различаются. Запишите только одного человека в тихом месте." }
            repository.saveProfiles(vectors, consent = true)
            val count = vectors.size
            ring.clear(); spans = emptyList(); report = null
            state = current.copy(recording = false, canSave = false, busy = false, signalLevel = 0f,
                qualityMessage = "Сохранено образцов: $count. Проверьте голос на новой фразе.")
            publish()
            count
        } catch (error: Exception) {
            // Room rolls back the complete enrollment on validation, SQL or cancellation failure.
            state = current.copy(busy = false, canSave = true,
                qualityMessage = if (error is CancellationException) "Сохранение отменено" else
                    error.message ?: "Не удалось сохранить образцы. Повторите запись.")
            publish()
            if (error !is CancellationException) notifyError(state!!.qualityMessage)
            throw error
        } finally { speech.fill(0f); audio.pcm.fill(0f) }
    }

    private fun process(chunk: AudioChunk) {
        if (overflow.getAndSet(false)) {
            abort("Проверка голоса не успевает за микрофоном. Запись очищена; повторите её после остановки разговора.")
            return
        }
        if ((sourceSession != null && sourceSession != chunk.sessionId) ||
            (previousEnd != null && previousEnd != chunk.startSample)) {
            abort("В записи голоса пропущен звук или изменился вход. Повторите запись.")
            return
        }
        sourceSession = chunk.sessionId
        previousEnd = chunk.startSample + chunk.pcm.size
        val remaining = 480000L - receivedSamples
        if (remaining <= 0) { finish(); return }
        val accepted = if (chunk.pcm.size > remaining)
            AudioChunk(chunk.sessionId, chunk.startSample, 16000, chunk.pcm.copyOf(remaining.toInt())) else chunk
        try { ring.append(accepted); receivedSamples += accepted.pcm.size }
        finally { if (accepted !== chunk) accepted.pcm.fill(0f) }
        val level = if (chunk.pcm.isEmpty()) 0f else
            (sqrt(chunk.pcm.sumOf { it.toDouble() * it } / chunk.pcm.size) * 8).toFloat().coerceIn(0f, 1f)
        if (receivedSamples - lastAnalysisSample >= 32000) {
            val recent = ring.latest((receivedSamples - lastAnalysisSample) * 1000 / 16000)
            if (recent != null) try {
                val found = gate!!.speechSpans(recent.pcm, recent.startMs)
                val quality = evaluator.evaluate(recent, found)
                if (quality.issues.none { it != EnrollmentIssue.TOO_SHORT && it != EnrollmentIssue.NO_SPEECH })
                    progressSpeechMs += quality.cleanSpeechMs
            } finally { recent.pcm.fill(0f) }
            lastAnalysisSample = receivedSamples
        }
        state = state?.copy(recording = true, elapsedSeconds = (receivedSamples / 16000).toInt(),
            usableSeconds = (progressSpeechMs / 1000).toInt(), signalLevel = level, canSave = false)
        publish()
        if (receivedSamples >= 480000) { accepting.set(false); finish() }
    }

    private fun finish() {
        accepting.set(false)
        recording = false
        state = state?.copy(recording = false, busy = true, signalLevel = 0f,
            qualityMessage = "Проверяем речь и качество записи…")
        publish()
        if (overflow.getAndSet(false)) {
            abort("В записи пропущен звук. Повторите регистрацию голоса.")
            return
        }
        val audio = ring.snapshot()
        try {
            spans = if (audio == null) emptyList() else gate!!.speechSpans(audio.pcm, audio.startMs)
            report = if (audio == null) null else evaluator.evaluate(audio, spans)
            val result = report
            val message = when {
                result == null || EnrollmentIssue.NO_SPEECH in result.issues -> "Речь не обнаружена. Поднесите телефон ближе и повторите запись."
                EnrollmentIssue.CLIPPING in result.issues -> "Сигнал перегружен. Отодвиньте телефон и запишите голос снова."
                EnrollmentIssue.TOO_QUIET in result.issues -> "Голос слишком тихий. Поднесите телефон ближе и повторите запись."
                EnrollmentIssue.NOISY in result.issues -> "Слишком много фонового шума. Перейдите в тихое место."
                !result.readyToSave -> "Пригодной речи: ${result.cleanSpeechMs / 1000} с. Нужно не менее 20 с; повторите запись."
                else -> "Речь прошла проверку. Сохраняйте, только если говорил один человек и он согласен."
            }
            state = state?.copy(recording = false, busy = false, signalLevel = 0f,
                usableSeconds = ((result?.cleanSpeechMs ?: 0) / 1000).toInt(),
                canSave = result?.readyToSave == true, qualityMessage = message)
            publish()
        } finally { audio?.pcm?.fill(0f); gate?.close(); gate = null }
    }

    private fun abort(message: String) {
        accepting.set(false); recording = false
        ring.clear(); spans = emptyList(); report = null
        gate?.close(); gate = null
        state = state?.copy(recording = false, busy = false, canSave = false, signalLevel = 0f, qualityMessage = message)
        publish(); notifyError(message)
    }

    private fun speechOnly(audio: AudioChunk, intervals: List<SpeechSpan>): FloatArray {
        val mask = BooleanArray(audio.pcm.size)
        intervals.filterNot { it.overlap }.forEach { span ->
            val start = ((span.startMs * 16) - audio.startSample).coerceIn(0, mask.size.toLong()).toInt()
            val end = ((span.endMs * 16) - audio.startSample).coerceIn(0, mask.size.toLong()).toInt()
            if (end > start) mask.fill(true, start, end)
        }
        val compact = FloatArray(mask.count { it })
        var index = 0
        mask.indices.forEach { if (mask[it]) compact[index++] = audio.pcm[it] }
        return compact
    }

    private fun consistent(profiles: List<VoiceProfile>): Boolean {
        val vectors = profiles.map { it.embedding }
        return try {
            vectors.indices.all { a -> ((a + 1) until vectors.size).all { b ->
                vectors[a].size == vectors[b].size &&
                    vectors[a].indices.sumOf { (vectors[a][it] * vectors[b][it]).toDouble() } >= .55
            } }
        } finally { vectors.forEach { it.fill(0f) } }
    }

    private fun publish() { state?.let { value -> runCatching { onUpdate(value) } } }
    private fun notifyError(message: String) { runCatching { onError(message) } }

    private suspend fun <T> onWorker(block: suspend () -> T): T {
        check(!closed.get()) { "Регистрация голоса закрыта" }
        val result = CompletableDeferred<T>()
        commands.send(Command.Work(run = {
            try { result.complete(block()) }
            catch (error: Throwable) { result.completeExceptionally(error) }
        }, cancel = { result.completeExceptionally(CancellationException("Регистрация голоса закрыта")) }))
        return result.await()
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            accepting.set(false)
            commands.cancel()
            scope.cancel()
        }
    }
}
