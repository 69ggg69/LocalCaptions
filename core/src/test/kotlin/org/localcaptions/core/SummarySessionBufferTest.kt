package org.localcaptions.core

import org.junit.Assert.*
import org.junit.Test

class SummarySessionBufferTest {
    private val mother = Contact(id = "mother", name = "Мама", type = ContactType.EXCLUDED)
    private val guest = Contact(id = "guest", name = "Гость")
    private fun c(id: String, start: Long, speaker: String = "one", contact: String? = null,
                  text: String = "Важная реплика $id", final: Boolean = true) =
        Caption(id, start, start + 500, text, speaker, contact, isFinal = final)
    private fun record(buffer: SummarySessionBuffer, values: List<Caption>, bindings: List<SpeakerBinding> = emptyList()) =
        buffer.record(CaptionStoreSnapshot(values, bindings)) { "Собеседник ${if (it == "one") 1 else 2}" }

    @Test fun olderReaderCardsRemainInVolatileSessionInputAndFinalReplacesPartial() {
        val b = SummarySessionBuffer().apply { begin(true) }
        record(b, listOf(c("early", 0), c("latest", 1000, text = "Нужно", final = false)))
        record(b, listOf(c("latest", 1000, text = "Нужно позвонить врачу завтра.")))
        record(b, listOf(c("latest", 1000, text = "Нужно позвонить", final = false)))
        val values = b.snapshot(emptyList(), true).utterances
        assertEquals(listOf("early", "latest"), values.map { it.id })
        assertEquals("Нужно позвонить врачу завтра.", values.last().text)
        assertTrue(values.last().isFinal)
    }

    @Test fun lateManualExclusionAppliesToAllBufferedSpeechAndUndoRestoresIt() {
        val b = SummarySessionBuffer().apply { begin(true) }
        record(b, listOf(c("early", 0), c("answer", 1000, "two")))
        // The early caption no longer exists in the reader, but is still corrected consistently.
        b.bindManual("one", mother.id)
        record(b, listOf(c("answer", 1000, "two")), listOf(SpeakerBinding("one", mother.id, BindingSource.MANUAL)))
        assertEquals(listOf("answer"), b.snapshot(listOf(mother), true).utterances.map { it.id })
        b.undoBinding()
        assertEquals(listOf("early", "answer"), b.snapshot(listOf(mother), true).utterances.map { it.id })
        assertEquals("Собеседник 1", b.snapshot(listOf(mother), true).utterances.first().speakerName)
    }

    @Test fun manualUnbindingOverridesRecordedAutomaticIdentityAndUndoRestoresOriginal() {
        val b = SummarySessionBuffer().apply { begin(true) }
        record(b, listOf(c("a", 0, contact = guest.id)))
        b.bindManual("one", null)
        assertEquals("Собеседник 1", b.snapshot(listOf(guest), true).utterances.single().speakerName)
        b.undoBinding()
        assertEquals(guest.name, b.snapshot(listOf(guest), true).utterances.single().speakerName)
    }

    @Test fun deletedContactCannotBeResurrectedByUndoOrPreviouslyRecordedAutoLabels() {
        val b = SummarySessionBuffer().apply { begin(true) }
        record(b, listOf(c("a", 0, contact = guest.id)))
        b.bindManual("one", mother.id)
        b.deleteContact(mother.id)
        b.undoBinding()
        assertEquals("Собеседник 1", b.snapshot(listOf(guest), true).utterances.single().speakerName)
        b.deleteContact(guest.id)
        assertEquals("Собеседник 1", b.snapshot(emptyList(), true).utterances.single().speakerName)
    }

    @Test fun overlapAndUncertaintyStayVisibleWithoutFalseSinglePersonAttribution() {
        val b = SummarySessionBuffer().apply { begin(true) }
        record(b, listOf(c("hidden", 0, contact = mother.id),
            c("mixed", 1000, contact = mother.id).copy(overlap = true),
            c("uncertain", 2000, contact = mother.id).copy(uncertain = true)))
        val shown = b.snapshot(listOf(mother), true).utterances
        assertEquals(listOf("mixed", "uncertain"), shown.map { it.id })
        assertEquals("Говорят одновременно", shown[0].speakerName)
        assertEquals("Голос не определён", shown[1].speakerName)
        assertEquals(3, b.snapshot(listOf(mother), false).utterances.size)
    }

    @Test fun disablingErasesSpeechAndReenablingDoesNotRecoverOldReaderCards() {
        val b = SummarySessionBuffer().apply { begin(true) }
        record(b, listOf(c("before", 0)))
        b.setEnabled(false)
        assertTrue(b.snapshot(emptyList(), false).utterances.isEmpty())
        record(b, listOf(c("before", 0), c("disabled", 1000)))
        b.setEnabled(true)
        record(b, listOf(c("before", 0), c("disabled", 1000), c("after", 2000)))
        val result = b.snapshot(emptyList(), false)
        assertEquals(listOf("after"), result.utterances.map { it.id })
        assertTrue(result.coverageNote!!.contains("не на весь разговор"))
    }

    @Test fun boundsMemoryAndRepeatedReaderSnapshotsCannotReinsertEvictedOldCards() {
        val b = SummarySessionBuffer(maxCharacters = 100, maxCaptions = 2).apply { begin(true) }
        val all = listOf(c("a", 0), c("b", 1000), c("c", 2000))
        repeat(5) { record(b, all) }
        assertEquals(listOf("b", "c"), b.snapshot(emptyList(), false).utterances.map { it.id })
        assertTrue(b.snapshot(emptyList(), false).coverageNote!!.contains("лимит памяти"))
        b.clear()
        record(b, all)
        assertTrue(b.snapshot(emptyList(), false).utterances.isEmpty())
        b.begin(true)
        record(b, listOf(c("new", 0)))
        assertEquals(listOf("new"), b.snapshot(emptyList(), false).utterances.map { it.id })
        assertNull(b.snapshot(emptyList(), false).coverageNote)
    }
}
