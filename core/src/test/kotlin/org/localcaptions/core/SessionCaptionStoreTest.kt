package org.localcaptions.core

import org.junit.Assert.*
import org.junit.Test

class SessionCaptionStoreTest {
    private val mother = Contact(id = "mother", name = "Мама", type = ContactType.EXCLUDED)
    private val father = Contact(id = "father", name = "Папа", type = ContactType.EXCLUDED)
    private val guest = Contact(id = "guest", name = "Гость")
    private val contacts = listOf(mother, father, guest)
    private fun c(id: String, speaker: String? = "one", contact: String? = null, end: Long = 1000) =
        Caption(id, end - 500, end, "Текст $id", speaker, contact, isFinal = true)

    @Test fun manualExclusionAndUndoRestoreBufferedTextWithoutMutation() {
        val s = SessionCaptionStore()
        s.upsert(c("1")); s.upsert(c("2", "two"))
        s.bindManual("one", mother.id)
        assertEquals(listOf("2"), s.visibleCaptions(contacts).map { it.id })
        assertTrue(s.undoLastBinding())
        assertEquals(listOf("1", "2"), s.visibleCaptions(contacts).map { it.id })
        assertEquals("Текст 1", s.allCaptions().first().text)
    }
    @Test fun filtersSeveralExcludedVoicesIndependentlyAndToggleRestoresAll() {
        val s = SessionCaptionStore()
        s.upsert(c("1", contact = mother.id)); s.upsert(c("2", "two", father.id)); s.upsert(c("3", "three", guest.id))
        assertEquals(listOf("3"), s.visibleCaptions(contacts).map { it.id })
        assertEquals(3, s.visibleCaptions(contacts, false).size)
    }
    @Test fun contactTypeChangeAppliesImmediatelyToAvailableHistory() {
        val s = SessionCaptionStore()
        s.upsert(c("1", contact = mother.id))
        assertTrue(s.visibleCaptions(contacts).isEmpty())
        assertEquals(1, s.visibleCaptions(listOf(mother.copy(type = ContactType.NORMAL))).size)
    }
    @Test fun mixedAndUncertainSpeechRemainsVisibleEvenIfContactIsExcluded() {
        val s = SessionCaptionStore()
        s.upsert(c("1", contact = mother.id).copy(overlap = true))
        s.upsert(c("2", contact = mother.id).copy(uncertain = true))
        assertEquals(2, s.visibleCaptions(contacts).size)
    }
    @Test fun manualChoiceAndExplicitUnbindingTakePriorityOverAutomaticRecognition() {
        val s = SessionCaptionStore()
        s.bindManual("one", guest.id)
        assertFalse(s.bindAutomatic("one", mother.id))
        s.upsert(c("1"))
        assertEquals(guest.id, s.visibleCaptions(contacts).single().contactId)
        s.bindManual("one", null)
        assertFalse(s.bindAutomatic("one", mother.id))
        assertNull(s.allCaptions().single().contactId)
    }
    @Test fun automaticBindingNeverReassignsConfirmedPastAuthorship() {
        val s = SessionCaptionStore()
        s.upsert(c("1")); assertTrue(s.bindAutomatic("one", guest.id))
        assertFalse(s.bindAutomatic("one", mother.id))
        assertEquals(guest.id, s.allCaptions().single().contactId)
    }
    @Test fun revokedAutomaticIdentityDoesNotHideNewUncertainVoiceOrRewritePastText() {
        val s = SessionCaptionStore()
        s.bindAutomatic("one", mother.id)
        s.upsert(c("past"))
        assertTrue(s.revokeAutomatic("one"))
        s.upsert(c("future", end = 2000))
        assertEquals(mother.id, s.allCaptions().single { it.id == "past" }.contactId)
        assertNull(s.allCaptions().single { it.id == "future" }.contactId)
        assertEquals(listOf("future"), s.visibleCaptions(contacts).map { it.id })
        s.bindManual("one", guest.id)
        assertFalse(s.revokeAutomatic("one"))
        assertEquals(guest.id, s.binding("one")!!.contactId)
    }
    @Test fun deletionAnonymizesCurrentLabelsAndCannotBeUndone() {
        val s = SessionCaptionStore()
        s.upsert(c("1", contact = mother.id)); s.bindManual("one", mother.id)
        s.deleteContact(mother.id)
        assertNull(s.allCaptions().single().contactId)
        assertFalse(s.canUndo); assertFalse(s.undoLastBinding())
        assertEquals(1, s.visibleCaptions(contacts.filter { it.id != mother.id }).size)
    }
    @Test fun boundsHistoryByAgeCountAndCharactersIncludingSingleHugePartial() {
        val s = SessionCaptionStore(maxCaptions = 2, maxCharacters = 40, maxAgeMs = 1000)
        s.upsert(c("1", end = 1000)); s.upsert(c("2", end = 1500)); s.upsert(c("3", end = 2000))
        assertEquals(listOf("2", "3"), s.allCaptions().map { it.id })
        s.upsert(c("4", end = 3500).copy(text = "x".repeat(10000)))
        assertEquals(1, s.allCaptions().size); assertEquals(40, s.allCaptions().single().text.length)
        s.clear(); assertTrue(s.allCaptions().isEmpty())
    }
    @Test fun finalTextDoesNotRegressToLatePartial() {
        val s = SessionCaptionStore()
        s.upsert(c("1")); s.upsert(c("1").copy(text = "Неполный", isFinal = false))
        assertEquals("Текст 1", s.allCaptions().single().text)
    }
    @Test fun replacingTimedPartialDoesNotDuplicateOldGroups() {
        val s = SessionCaptionStore()
        s.replaceSegment("seg", listOf(c("seg:0").copy(isFinal = false), c("seg:10").copy(isFinal = false)))
        s.replaceSegment("seg", listOf(c("seg:0")))
        assertEquals(listOf("seg:0"), s.allCaptions().map { it.id })
    }
    @Test fun epochChangeDoesNotEquateDifferentEngineSpeakerLabels() {
        val ids = SpeakerIdRegistry("session")
        val old = ids.resolve("0")
        assertEquals(old, ids.resolve("0"))
        ids.newEpoch()
        val fresh = ids.resolve("0")
        assertNotEquals(old, fresh)
        assertEquals("Собеседник 1", ids.label(old))
        assertEquals("Собеседник 2", ids.label(fresh))
    }
    @Test fun audioTimestampsUseSampleClockWithoutWallClockDrift() {
        val chunk = AudioChunk("session", 48000, 48000, FloatArray(24000))
        assertEquals(1000L, chunk.startMs); assertEquals(1500L, chunk.endMs)
    }
}
