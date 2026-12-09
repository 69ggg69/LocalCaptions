package org.localcaptions.core

import java.time.ZoneId
import java.util.UUID
import kotlin.math.sqrt

enum class SummarySourceKind(val label: String) {
    EXTRACTIVE("Ключевые реплики"),
    LOCAL_LLM("Локальное саммари"),
}

data class ConversationSummary(
    val id: String = UUID.randomUUID().toString(),
    val startedAt: Long,
    val endedAt: Long,
    val zoneId: String,
    val title: String,
    val body: String,
    val sourceKind: SummarySourceKind = SummarySourceKind.EXTRACTIVE,
    val engine: String = "extractive-ru-v1",
    val coverageNote: String? = null,
) {
    init {
        require(id.isNotBlank() && id.length <= 200)
        require(startedAt >= 0 && endedAt >= startedAt)
        ZoneId.of(zoneId)
        require(title.isNotBlank() && title.length <= 200)
        require(body.isNotBlank() && body.length <= 16_000)
        require(engine.isNotBlank() && engine.length <= 120)
        require((coverageNote?.length ?: 0) <= 2000)
    }
    override fun toString() = "ConversationSummary(source=$sourceKind, content=redacted)"
}

data class SummaryUtterance(
    val id: String,
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val speakerName: String? = null,
    val isFinal: Boolean = true,
) {
    init { require(startMs >= 0 && endMs >= startMs) }
    override fun toString() = "SummaryUtterance(final=$isFinal, content=redacted)"
}

interface ConversationSummarizer {
    fun summarize(
        utterances: List<SummaryUtterance>,
        startedAt: Long,
        endedAt: Long,
        zoneId: String,
        coverageNote: String? = null,
    ): ConversationSummary?
}

/**
 * Deterministic Russian extractive fallback. Frequency and MMR select verbatim quotations;
 * lexical hints prioritize decisions, deadlines, numbers and questions without asserting them.
 * No completion model, invented facts, inferred answers or synthesized decisions are involved.
 */
class RussianExtractiveSummarizer(
    private val maxSentences: Int = 8,
    private val maxInputCharacters: Int = 120_000,
) : ConversationSummarizer {
    init { require(maxSentences in 1..24); require(maxInputCharacters in 100..1_000_000) }
    private data class Candidate(val text: String, val speaker: String?, val start: Long,
                                 val position: Int, val tokens: Set<String>)

    override fun summarize(utterances: List<SummaryUtterance>, startedAt: Long, endedAt: Long,
                           zoneId: String, coverageNote: String?): ConversationSummary? {
        require(startedAt >= 0 && endedAt >= startedAt)
        ZoneId.of(zoneId)
        if (utterances.isEmpty()) return null
        // Keep one canonical revision, preferring final over any late/out-of-order partial.
        val canonical = linkedMapOf<String, SummaryUtterance>()
        var limited = utterances.size > MAX_UTTERANCES
        utterances.takeLast(MAX_UTTERANCES).forEach { value ->
            if (value.text.isBlank()) return@forEach
            val previous = canonical[value.id]
            if (previous == null || !previous.isFinal || value.isFinal) canonical[value.id] = value
        }
        val retained = mutableListOf<SummaryUtterance>()
        var characters = 0
        for (utterance in canonical.values.sortedWith(compareBy<SummaryUtterance> { it.startMs }.thenBy { it.id }).asReversed()) {
            val available = maxInputCharacters - characters
            if (available <= 0) { limited = true; break }
            val bounded = if (utterance.text.length > available) {
                limited = true
                utterance.copy(text = utterance.text.takeLast(available).substringAfter(' ', ""))
            } else utterance
            if (bounded.text.isNotBlank()) { retained.add(bounded); characters += bounded.text.length }
        }
        retained.reverse()
        val candidates = mutableListOf<Candidate>()
        val seen = hashSetOf<String>()
        for (utterance in retained) {
            for ((position, sentence) in sentences(utterance.text).withIndex()) {
                val key = normalized(sentence)
                if (!seen.add(key)) continue
                val tokens = TOKEN.findAll(sentence.lowercase()).map { stem(it.value) }
                    .filter { it !in STOP_WORDS && (it.length >= 3 || it.any(Char::isDigit)) }.take(100).toSet()
                if (tokens.isEmpty() || (sentence.length < 10 && !sentence.contains('?') && !NUMBER.containsMatchIn(sentence))) continue
                candidates.add(Candidate(sentence, utterance.speakerName?.takeIf { it.isNotBlank() }?.take(120),
                    utterance.startMs, position, tokens))
                if (candidates.size == MAX_CANDIDATES) { limited = true; break }
            }
            if (candidates.size == MAX_CANDIDATES) break
        }
        if (candidates.isEmpty()) return null
        val frequency = mutableMapOf<String, Int>()
        candidates.forEach { sentence -> sentence.tokens.forEach { frequency[it] = (frequency[it] ?: 0) + 1 } }
        val centrality = candidates.map { candidate ->
            candidate.tokens.sumOf { sqrt((frequency[it] ?: 0).toDouble()) } / sqrt(candidate.tokens.size.toDouble())
        }
        val maximum = centrality.max().coerceAtLeast(1.0)
        val relevance = candidates.mapIndexed { index, candidate ->
            .4 * centrality[index] / maximum +
                (if (DECISION.containsMatchIn(candidate.text)) .5 else 0.0) +
                (if (DEADLINE.containsMatchIn(candidate.text)) .4 else 0.0) +
                (if (NUMBER.containsMatchIn(candidate.text)) .2 else 0.0) +
                (if (candidate.text.contains('?') || QUESTION.containsMatchIn(candidate.text)) .25 else 0.0)
        }
        val selected = mutableListOf<Int>()
        val remaining = candidates.indices.toMutableSet()
        while (selected.size < maxSentences && remaining.isNotEmpty()) {
            val best = remaining.maxWithOrNull(compareBy<Int> { index ->
                val redundancy = selected.maxOfOrNull { other -> similarity(candidates[index].tokens, candidates[other].tokens) } ?: 0.0
                .75 * relevance[index] - .65 * redundancy
            }.thenBy { -it }) ?: break
            remaining.remove(best)
            // Near duplicates add no distinct information, even if ASR punctuation differs.
            if (selected.any { other ->
                val a = candidates[best]
                val b = candidates[other]
                similarity(a.tokens, b.tokens) > .85 && numbers(a.text) == numbers(b.text) &&
                    NEGATION.findAll(a.text.lowercase()).map { it.value }.toSet() ==
                    NEGATION.findAll(b.text.lowercase()).map { it.value }.toSet()
            }) continue
            selected.add(best)
        }
        if (selected.isEmpty()) return null
        val title = excerpt(candidates[selected.first()].text, 96)
        val chosen = selected.map { candidates[it] }.sortedWith(compareBy<Candidate> { it.start }.thenBy { it.position })
        val body = chosen.joinToString("\n") { sentence ->
            "• " + (sentence.speaker?.let { "$it: " } ?: "") + "«${sentence.text}»"
        }
        val notes = listOfNotNull(coverageNote?.takeIf { it.isNotBlank() },
            if (limited) "Использован ограниченный буфер доступных реплик; итог не охватывает весь разговор." else null,
            if (retained.any { !it.isFinal }) "Есть незавершённые реплики." else null).distinct()
        return ConversationSummary(startedAt = startedAt, endedAt = endedAt, zoneId = zoneId,
            title = title, body = body.take(16_000), sourceKind = SummarySourceKind.EXTRACTIVE,
            engine = "extractive-ru-v1", coverageNote = notes.joinToString(" ").take(2000).ifBlank { null })
    }

    private fun sentences(text: String): List<String> {
        val result = mutableListOf<String>()
        val compact = text.trim().replace(Regex("\\s+"), " ")
        var start = 0
        for (index in compact.indices) {
            val character = compact[index]
            val end = index == compact.lastIndex
            val punctuation = character in ".!?" && (end || compact[index + 1].isWhitespace())
            if (!end && !punctuation) continue
            if (!end && character == '.') {
                val lastToken = compact.substring(start, index + 1).substringAfterLast(' ').lowercase()
                if (lastToken in ABBREVIATIONS) continue
            }
            val sentence = compact.substring(start, index + 1).trim()
            if (sentence.isNotBlank()) {
                var rest = sentence
                while (rest.length > MAX_SENTENCE_CHARACTERS) {
                    val boundary = rest.lastIndexOf(' ', MAX_SENTENCE_CHARACTERS).takeIf { it >= 100 } ?: MAX_SENTENCE_CHARACTERS
                    result.add(rest.substring(0, boundary).trim())
                    rest = rest.substring(boundary).trimStart()
                }
                if (rest.isNotBlank()) result.add(rest)
            }
            start = index + 1
        }
        return result
    }

    private fun excerpt(text: String, limit: Int): String = if (text.length <= limit) text else
        text.take(limit).substringBeforeLast(' ', text.take(limit)).trimEnd() + "…"
    private fun normalized(text: String) = text.lowercase().replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim()
    private fun numbers(text: String) = Regex("\\d+(?:[.,:]\\d+)*").findAll(text).map { it.value }.toSet()
    private fun stem(token: String): String = if (token.length < 6 || token.any(Char::isDigit)) token else
        token.replace(Regex("(?:иями|ами|ями|ого|ему|ому|ыми|ими|ая|яя|ое|ее|ые|ие|ый|ий|ой|ам|ям|ах|ях|ов|ев|ом|ем|ы|и|а|я|у|ю|е|о)$"), "")
    private fun similarity(a: Set<String>, b: Set<String>): Double =
        a.intersect(b).size.toDouble() / (a.size + b.size - a.intersect(b).size).coerceAtLeast(1)

    private companion object {
        const val MAX_UTTERANCES = 10_000
        const val MAX_CANDIDATES = 1000
        const val MAX_SENTENCE_CHARACTERS = 500
        val TOKEN = Regex("[\\p{L}\\p{N}]+")
        val NUMBER = Regex("\\d")
        val NEGATION = Regex("(?iu)\\b(?:не|нет|без|нельзя)\\b")
        val DECISION = Regex("(?iu)\\b(?:решил[аи]?|решили|решено|договорились|согласовал[аи]?|назначил[аи]?|нужно|надо|сделаю|сделаем|запланировали|обещаю)\\b")
        val DEADLINE = Regex("(?iu)\\b(?:завтра|сегодня|послезавтра|понедельник\\p{L}*|вторник\\p{L}*|сред[ау]|четверг\\p{L}*|пятниц\\p{L}*|суббот\\p{L}*|воскресень\\p{L}*|недел\\p{L}*|месяц\\p{L}*|срок\\p{L}*|до\\s+\\d|к\\s+\\d)\\b|\\d{1,2}[:.]\\d{2}")
        val QUESTION = Regex("(?iu)^(?:кто|когда|где|почему|зачем|сколько|какой|какая|куда|откуда|можно ли)\\b")
        val ABBREVIATIONS = setOf("г.", "ул.", "д.", "стр.", "руб.", "тыс.", "млн.", "т.е.", "т.к.", "им.", "ч.", "мин.", "сек.", "кв.", "просп.")
        val STOP_WORDS = setOf("это", "как", "что", "чтобы", "для", "или", "так", "вот", "там", "тут", "уже", "ещё", "еще", "его", "она", "они", "оно", "мы", "вы", "ты", "был", "была", "были", "будет", "есть", "нет", "да", "ну", "же", "бы", "ли", "и", "а", "но", "в", "на", "с", "со", "по", "от", "из", "до", "за", "не", "ни", "то", "этот", "эта", "эти", "меня", "тебя", "себя", "мне", "нам", "вам", "ему", "при", "про", "всё", "все", "тоже", "просто", "только", "очень", "теперь")
    }
}
