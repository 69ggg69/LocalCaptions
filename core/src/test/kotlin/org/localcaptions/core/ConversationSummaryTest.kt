package org.localcaptions.core

import org.junit.Assert.*
import org.junit.Test

class ConversationSummaryTest {
    private val start = 1_798_000_000_000L
    private fun u(id: String, text: String, time: Long = 0, final: Boolean = true, speaker: String? = "Анна") =
        SummaryUtterance(id, time, time + 1000, text, speaker, final)
    private fun summarize(values: List<SummaryUtterance>, max: Int = 8, characters: Int = 120000) =
        RussianExtractiveSummarizer(max, characters).summarize(values, start, start + 60000, "Europe/Moscow")

    @Test fun finalRevisionWinsOverEarlierAndLatePartialsWithoutDuplicateQuotes() {
        val result = summarize(listOf(
            u("same", "Встретимся завтра", final = false),
            u("same", "Встретимся в субботу в 15:30.", final = true),
            u("same", "Встретимся завтра утром", final = false),
        ))!!
        assertTrue(result.body.contains("Встретимся в субботу в 15:30."))
        assertFalse(result.body.contains("завтра"))
        assertEquals(1, result.body.lines().size)
        assertNull(result.coverageNote)
    }

    @Test fun noSpeechOrOnlyFillersDoNotProduceInventedSummary() {
        assertNull(summarize(emptyList()))
        assertNull(summarize(listOf(u("a", "  "), u("b", "Да."), u("c", "Ну."))))
    }

    @Test fun deadlinesDecisionsNumbersAndQuestionsOutrankGenericSmalltalk() {
        val values = (0..12).map { u("weather$it", "Погода в городе сегодня приятная и прогулка была спокойной номер $it.", it * 1000L) } +
            listOf(u("decision", "Договорились отправить документы завтра к 15:30, оплатить 2400 рублей.", 20000),
                u("question", "Когда будет готов результат анализа?", 21000))
        val result = summarize(values, max = 3)!!
        assertTrue(result.body.contains("Договорились отправить документы завтра к 15:30, оплатить 2400 рублей."))
        assertTrue(result.body.contains("Когда будет готов результат анализа?"))
        assertEquals(SummarySourceKind.EXTRACTIVE, result.sourceKind)
        assertEquals("Ключевые реплики", result.sourceKind.label)
        assertEquals("extractive-ru-v1", result.engine)
    }

    @Test fun changedNumbersAndNegationAreNotDiscardedAsNearDuplicates() {
        val first = "Мы договорились обязательно забрать все подготовленные документы из районной поликлиники завтра ровно в 15:30."
        val second = first.replace("15:30", "16:30")
        val third = first.replace("обязательно забрать", "не забирать")
        val result = summarize(listOf(u("a", first), u("b", second, 1000), u("c", third, 2000)))!!
        assertTrue(result.body.contains("15:30"))
        assertTrue(result.body.contains("16:30"))
        assertTrue(result.body.contains("не забирать"))
    }

    @Test fun repeatedFinalPhrasesAreDeduplicatedAcrossSegments() {
        val phrase = "Нужно позвонить врачу завтра после обеда."
        val result = summarize((0..20).map { u("$it", phrase, it * 1000L) })!!
        assertEquals(1, result.body.lines().size)
        assertTrue(result.body.contains(phrase))
    }

    @Test fun outputQuotesOnlyOriginalStatementsAndNeverAnswersQuestions() {
        val statements = listOf("Когда врач назначит лекарство?", "Я пока не знаю ответа.", "Решение примем после обследования.")
        val result = summarize(statements.mapIndexed { i, text -> u("$i", text, i * 1000L) })!!
        val quotes = result.body.lines().map { it.substringAfter('«').substringBeforeLast('»') }
        assertTrue(quotes.all { it in statements })
        assertTrue(result.body.contains("Когда врач назначит лекарство?"))
        assertFalse(result.body.contains("Врач назначил"))
        assertTrue(result.body.contains("Анна:"))
    }

    @Test fun recordsRealConversationDatesAndTimezoneWithoutChangingThem() {
        val result = summarize(listOf(u("a", "Приём состоится в понедельник в 10:15.")))!!
        assertEquals(start, result.startedAt)
        assertEquals(start + 60000, result.endedAt)
        assertEquals("Europe/Moscow", result.zoneId)
        assertFalse(result.toString().contains("Приём"))
    }

    @Test fun boundedTailInputHasExplicitCoverageNoteAndNoOldDiscardedFacts() {
        val values = listOf(u("old", "Номер старого направления 7777.", 0)) +
            (1..30).map { u("$it", "Завтра нужно принести документы в регистратуру к 14:30, окно номер $it.", it * 1000L) }
        val result = summarize(values, max = 3, characters = 200)!!
        assertTrue(result.coverageNote!!.contains("ограниченный буфер"))
        assertFalse(result.body.contains("7777"))
        assertTrue(result.body.length < 2000)
    }

    @Test fun preservesRussianAbbreviationsDecimalAmountsDatesAndClockTime() {
        val phrase = "Оплатить 1234,50 руб. до 12.12.2026 в 15:30, затем позвонить врачу."
        val result = summarize(listOf(u("amount", phrase)))!!
        assertTrue(result.body.contains(phrase))
    }

    @Test fun partialOnlyConversationIsMarkedIncompleteAndLatestRevisionWins() {
        val result = summarize(listOf(u("a", "Завтра нужно", final = false),
            u("a", "Завтра нужно принести направление", final = false)))!!
        assertTrue(result.body.contains("Завтра нужно принести направление"))
        assertTrue(result.coverageNote!!.contains("незавершённые"))
    }

    @Test fun deterministicSelectionDoesNotDependOnRandomSummaryId() {
        val values = listOf(u("a", "Нужно купить лекарства завтра в 12:00."), u("b", "Сколько это будет стоить?", 1000))
        val first = summarize(values)!!
        val second = summarize(values)!!
        assertEquals(first.body, second.body)
        assertEquals(first.title, second.title)
        assertEquals(first.coverageNote, second.coverageNote)
    }

    @Test fun refusesInvalidConversationMetadata() {
        assertThrows(IllegalArgumentException::class.java) {
            RussianExtractiveSummarizer().summarize(listOf(u("a", "Нужно позвонить врачу.")), start + 1, start, "UTC")
        }
        assertThrows(java.time.DateTimeException::class.java) {
            RussianExtractiveSummarizer().summarize(listOf(u("a", "Нужно позвонить врачу.")), start, start + 1, "not/a/zone")
        }
    }
}
