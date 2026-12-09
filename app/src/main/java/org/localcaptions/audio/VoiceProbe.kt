package org.localcaptions.audio

import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.Contact
import org.localcaptions.core.ContactMatcher
import org.localcaptions.core.ContactType
import org.localcaptions.core.EnrollmentIssue
import org.localcaptions.core.EnrollmentQualityEvaluator
import org.localcaptions.core.SpeechSpan
import org.localcaptions.core.VoiceProfile
import org.localcaptions.ml.ModelRepository
import org.localcaptions.ml.SherpaEmbedding
import org.localcaptions.ml.SileroSpeechGate

/** Held-out voice check. No microphone ownership, persistent writes, model training or transcript. */
class VoiceProbe(private val models: ModelRepository) : AutoCloseable {
    private val worker = Executors.newSingleThreadExecutor { Thread(it, "captions-voice-test") }.asCoroutineDispatcher()
    private val closed = AtomicBoolean(false)

    suspend fun evaluate(
        audio: AudioChunk,
        targetContact: Contact,
        contacts: List<Contact>,
        profiles: List<VoiceProfile>,
    ): String {
        check(!closed.get()) { "Проверка голоса закрыта" }
        require(audio.sampleRate == 16000 && audio.pcm.size <= 160_000) { "Нужна запись до 10 секунд, 16 кГц" }
        val owned = AudioChunk(audio.sessionId, audio.startSample, 16000, audio.pcm.copyOf())
        return try { withContext(worker) { evaluateOnWorker(owned, targetContact, contacts, profiles) } }
        finally { owned.pcm.fill(0f) }
    }

    private fun evaluateOnWorker(audio: AudioChunk, selected: Contact,
                                 contacts: List<Contact>, profiles: List<VoiceProfile>): String {
        val target = contacts.firstOrNull { it.id == selected.id } ?: return "Контакт уже удалён. Выберите другой контакт."
        check(models.isInstalled("campplus") && models.isInstalled("silero")) {
            "Установите и проверьте модели CAM++ и Silero перед проверкой голоса."
        }
        SherpaEmbedding(File(models.directory("campplus"), "campplus.onnx")).use { engine ->
            val compatible = profiles.filter { it.modelId == engine.modelId && it.modelVersion == engine.modelVersion && it.quality.usable }
            if (compatible.none { it.contactId == target.id })
                return "У контакта нет пригодного профиля для текущей модели. Сначала запишите голосовой образец."
            SileroSpeechGate(File(models.directory("silero"), "silero_vad.onnx")).use { vad ->
                val spans = vad.speechSpans(audio.pcm, audio.startMs)
                val quality = EnrollmentQualityEvaluator().evaluate(audio, spans)
                when {
                    EnrollmentIssue.NO_SPEECH in quality.issues -> return "Речь не обнаружена. Произнесите новую естественную фразу ближе к телефону."
                    EnrollmentIssue.CLIPPING in quality.issues -> return "Сигнал перегружен. Отодвиньте телефон и повторите проверку."
                    EnrollmentIssue.TOO_QUIET in quality.issues -> return "Голос слишком тихий. Поднесите телефон ближе и повторите проверку."
                    !quality.usableForProfile -> return "Запись не прошла проверку качества. Повторите в тихом месте, без других говорящих."
                }
                val speech = compactSpeech(audio, spans)
                try {
                    val required = if (target.type == ContactType.EXCLUDED) 3 else 2
                    val window = 24_000 // 1.5 s of VAD-positive speech, with no duplicated evidence.
                    if (speech.size < required * window)
                        return "Недостаточно чистой речи. Говорите новую фразу все шесть секунд; остальные пусть помолчат."
                    val matcher = ContactMatcher()
                    var targetStable = false
                    var otherStable = false
                    var checked = 0
                    for (offset in 0..(speech.size - window) step window) {
                        val part = speech.copyOfRange(offset, offset + window)
                        try {
                            val vector = engine.extract(part)
                            try {
                                val match = matcher.identify(vector, engine.modelId, engine.modelVersion,
                                    contacts, compatible, cleanSpeechMs = 1500,
                                    observationMs = audio.startMs + (offset + window) * 1000L / 16000,
                                    automaticRecognition = true, hideExcluded = true)
                                checked++
                                // The latest stable evidence wins; a late ambiguous window revokes a prior
                                // positive result, rather than reporting success based on one lucky prefix.
                                targetStable = match?.stable == true && match.contactId == target.id
                                otherStable = match?.stable == true && match.contactId != target.id
                            } finally { vector.fill(0f) }
                        } finally { part.fill(0f) }
                    }
                    return when {
                        targetStable -> "Профиль «${target.name}» узнан на $checked проверочных фрагментах."
                        otherStable -> "Совпадение с выбранным контактом не подтверждено: голос больше похож на другой профиль. Проверьте образцы контактов."
                        else -> "Профиль «${target.name}» не подтверждён. Попробуйте ещё раз в тихом месте или дополните образцы голоса."
                    }
                } finally { speech.fill(0f) }
            }
        }
    }

    private fun compactSpeech(audio: AudioChunk, spans: List<SpeechSpan>): FloatArray {
        val mask = BooleanArray(audio.pcm.size)
        spans.filterNot { it.overlap }.forEach { span ->
            val from = (span.startMs * 16 - audio.startSample).coerceIn(0, mask.size.toLong()).toInt()
            val to = (span.endMs * 16 - audio.startSample).coerceIn(0, mask.size.toLong()).toInt()
            if (to > from) mask.fill(true, from, to)
        }
        val result = FloatArray(mask.count { it })
        var index = 0
        mask.indices.forEach { if (mask[it]) result[index++] = audio.pcm[it] }
        return result
    }

    override fun close() { if (closed.compareAndSet(false, true)) worker.close() }
}
