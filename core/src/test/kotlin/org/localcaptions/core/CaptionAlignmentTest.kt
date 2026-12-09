package org.localcaptions.core

import org.junit.Assert.*
import org.junit.Test

class CaptionAlignmentTest {
    private val aligner = CaptionAligner()
    private val result = AsrResult("segment", 0, 1000, "Как дела хорошо", isFinal = true)
    private fun a(id: String, start: Long, end: Long, overlap: Boolean = false) = SpeakerActivity(id, start, end, overlap = overlap)
    @Test fun assignsCleanSingleSpeakerWithSufficientCoverage() {
        assertEquals("one", aligner.align(result, listOf(a("one", 0, 900))).single().speakerId)
    }
    @Test fun partialCoverageStaysVisibleAndUncertain() {
        val c = aligner.align(result, listOf(a("one", 0, 500))).single()
        assertNull(c.speakerId); assertTrue(c.uncertain)
    }
    @Test fun untimedSpeakerChangeDoesNotGuessTextSplit() {
        val c = aligner.align(result, listOf(a("one", 0, 500), a("two", 500, 1000))).single()
        assertNull(c.speakerId); assertEquals(result.text, c.text); assertTrue(c.uncertain)
        assertEquals(listOf("one", "two"), c.detectedSpeakerIds)
        assertFalse(c.overlap)
    }
    @Test fun sequentialSlotsAreOnlyActivityMetadataAndNeverSuppressTheWholeText() {
        val excluded = Contact(id = "excluded", name = "Не показывать", type = ContactType.EXCLUDED)
        val c = aligner.align(result, listOf(a("one", 0, 400), a("two", 400, 700), a("one", 700, 1000))).single()
        assertEquals(listOf("one", "two"), c.detectedSpeakerIds)
        assertNull(c.speakerId)
        assertNull(c.contactId)
        val store = SessionCaptionStore()
        store.bindAutomatic("one", excluded.id)
        store.bindAutomatic("two", excluded.id)
        store.upsert(c)
        val visible = store.visibleCaptions(listOf(excluded), hideExcluded = true).single()
        assertEquals(result.text, visible.text)
        assertEquals(listOf("one", "two"), visible.detectedSpeakerIds)
        assertNull(visible.contactId)
    }
    @Test fun evenBriefOtherSpeakerPreventsEntireSegmentSuppression() {
        val c = aligner.align(result, listOf(a("one", 0, 990), a("two", 990, 1000))).single()
        assertNull(c.speakerId)
    }
    @Test fun overlapHasNoFalseSingleSpeakerAttribution() {
        val c = aligner.align(result, listOf(a("one", 0, 1000), a("two", 400, 600))).single()
        assertTrue(c.overlap); assertTrue(c.uncertain); assertNull(c.speakerId)
        assertTrue(c.detectedSpeakerIds.isEmpty())
    }
    @Test fun uncertainSingleSlotHasNoSpeakerChangeMetadata() {
        val c = aligner.align(result, listOf(a("one", 0, 300))).single()
        assertTrue(c.uncertain)
        assertNull(c.speakerId)
        assertTrue(c.detectedSpeakerIds.isEmpty())
    }
    @Test fun explicitModelOverlapFlagIsRespected() {
        assertTrue(aligner.align(result, listOf(a("one", 0, 1000, true))).single().overlap)
    }
    @Test fun duplicateActivityDoesNotDoubleCoverage() {
        val c = aligner.align(result, listOf(a("one", 0, 400), a("one", 0, 400))).single()
        assertNull(c.speakerId)
    }
    @Test fun reliableWordTimesPermitSplittingAtSpeakerBoundary() {
        val words = listOf(WordTiming("Как", 0, 200), WordTiming("дела", 200, 500), WordTiming("Хорошо", 600, 1000))
        val captions = aligner.align(result.copy(words = words, exactWordTimings = true),
            listOf(a("one", 0, 500), a("two", 500, 1000)))
        assertEquals(listOf("one", "two"), captions.map { it.speakerId })
        assertEquals(listOf("Как дела", "Хорошо"), captions.map { it.text })
        assertEquals(listOf(0L, 600L), captions.map { it.startMs })
    }
    @Test fun estimatedAndMalformedWordTimingsAreNotUsedToSplit() {
        val words = listOf(WordTiming("Как", 0, 700), WordTiming("дела", 200, 1000))
        val activities = listOf(a("one", 0, 500), a("two", 500, 1000))
        assertEquals(1, aligner.align(result.copy(words = words), activities).size)
        assertEquals(1, aligner.align(result.copy(words = words, exactWordTimings = true), activities).size)
    }
    @Test fun blankPartialDoesNotCreateEmptyCard() {
        assertTrue(aligner.align(result.copy(text = "  "), emptyList()).isEmpty())
    }
}
