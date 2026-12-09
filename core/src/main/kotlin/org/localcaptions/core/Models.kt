package org.localcaptions.core

import java.util.UUID
import kotlin.math.sqrt

enum class SpeakerMode { LITE, FULL, TEXT_ONLY }
enum class ContactType { NORMAL, EXCLUDED }
enum class ThemeMode { SYSTEM, LIGHT, DARK }
enum class BindingSource { MANUAL, AUTOMATIC }
enum class BindingStatus { TENTATIVE, CONFIRMED }

data class Contact(
    val id: String = UUID.randomUUID().toString(),
    val name: String,
    val color: Long = 0xFF276A62,
    val note: String? = null,
    val type: ContactType = ContactType.NORMAL,
    val isSelf: Boolean = false,
    val createdAt: Long = System.currentTimeMillis(),
    val updatedAt: Long = createdAt,
) {
    init { require(id.isNotBlank()); require(name.isNotBlank()); require(name.length <= 120); require((note?.length ?: 0) <= 2000) }
    override fun toString() = "Contact(redacted)"
    companion object {
        fun self(name: String = "Мой голос") = Contact(name = name, type = ContactType.EXCLUDED, isSelf = true)
    }
}

data class ProfileQuality(
    val cleanSpeechMs: Long,
    val clippingFraction: Float = 0f,
    val overlap: Boolean = false,
    val accepted: Boolean = true,
) {
    val usable: Boolean get() = accepted && cleanSpeechMs >= 1500 &&
        clippingFraction.isFinite() && clippingFraction in 0f..0.01f && !overlap
}

/** Embeddings belong to one exact model version. Never print this sensitive value. */
class VoiceProfile(
    val id: String = UUID.randomUUID().toString(),
    val contactId: String,
    val modelId: String,
    val modelVersion: String,
    embedding: FloatArray,
    val quality: ProfileQuality,
    val createdAt: Long = System.currentTimeMillis(),
) {
    private val values = normalizeEmbedding(embedding)
    val embedding: FloatArray get() = values.copyOf()
    init { require(contactId.isNotBlank()); require(modelId.isNotBlank()); require(modelVersion.isNotBlank()) }
    override fun toString() = "VoiceProfile(redacted)"
}

fun normalizeEmbedding(value: FloatArray): FloatArray {
    require(value.isNotEmpty() && value.all { it.isFinite() }) { "Invalid voice vector" }
    val norm = sqrt(value.sumOf { it.toDouble() * it })
    require(norm > 1e-8) { "Empty voice vector" }
    return FloatArray(value.size) { (value[it] / norm).toFloat() }
}

class AudioChunk(val sessionId: String, val startSample: Long, val sampleRate: Int, val pcm: FloatArray) {
    init { require(startSample >= 0); require(sampleRate > 0) }
    val startMs: Long get() = startSample * 1000 / sampleRate
    val endMs: Long get() = (startSample + pcm.size) * 1000 / sampleRate
    override fun toString() = "AudioChunk(samples=${pcm.size}, sampleRate=$sampleRate)"
}

data class WordTiming(val text: String, val startMs: Long, val endMs: Long) {
    init { require(startMs >= 0 && endMs >= startMs) }
}

data class AsrResult(
    val segmentId: String,
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val words: List<WordTiming> = emptyList(),
    val isFinal: Boolean = false,
    /** False for engines supplying segment boundaries only; no invented word timestamps. */
    val exactWordTimings: Boolean = false,
) {
    init { require(startMs >= 0 && endMs >= startMs) }
    override fun toString() = "AsrResult(final=$isFinal, words=${words.size})"
}

data class SpeakerActivity(
    val sessionSpeakerId: String,
    val startMs: Long,
    val endMs: Long,
    val score: Float? = null,
    val overlap: Boolean = false,
) {
    init { require(startMs >= 0 && endMs >= startMs); require(score == null || score.isFinite()) }
}

data class SpeakerBinding(
    val sessionSpeakerId: String,
    val contactId: String?,
    val source: BindingSource,
    val status: BindingStatus = BindingStatus.CONFIRMED,
)

data class Caption(
    val id: String,
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val speakerId: String? = null,
    val contactId: String? = null,
    val isFinal: Boolean = false,
    val overlap: Boolean = false,
    val uncertain: Boolean = false,
    /** Sequential activity slots inside an unsplit interval; never identity or exclusion evidence. */
    val detectedSpeakerIds: List<String> = emptyList(),
) {
    init { require(startMs >= 0 && endMs >= startMs) }
    override fun toString() = "Caption(final=$isFinal, overlap=$overlap)"
}

data class AppPreferences(
    val speakerMode: SpeakerMode = SpeakerMode.LITE,
    val textSizeSp: Int = 26,
    val theme: ThemeMode = ThemeMode.SYSTEM,
    val hideExcluded: Boolean = true,
    val automaticRecognition: Boolean = true,
    val keepScreenOn: Boolean = true,
    val preferredInputId: Int? = null,
    val asrModel: String = "t-one",
    /** Android device IDs are transient; this policy survives reconnects and distinguishes Auto. */
    val preferBuiltInInput: Boolean = true,
    val saveSummaries: Boolean = true,
)
