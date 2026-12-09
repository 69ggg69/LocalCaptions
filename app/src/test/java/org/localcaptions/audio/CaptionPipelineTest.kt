package org.localcaptions.audio

import org.junit.After
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.*
import org.localcaptions.ml.ModelRepository
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/** Policy regressions exercise the real session store/alignment; no mocked inference or claims about model quality. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CaptionPipelineTest {
    private val pipeline = CaptionPipeline(ModelRepository(RuntimeEnvironment.getApplication()))
    @After fun close() { pipeline.close() }

    @Test fun delayedOverlapRestoresHiddenTextWithoutChangingConfirmedAuthor() {
        val excluded = Contact(name = "Мой голос", type = ContactType.EXCLUDED)
        pipeline.updateContacts(listOf(excluded), emptyList())
        activity().add(SpeakerActivity("speaker-a", 0, 3000, score = .95f))
        accept(AsrResult("utterance", 0, 3000, "Ответ собеседника", isFinal = true))
        pipeline.bind("speaker-a", excluded.id)
        assertTrue(pipeline.visibleCaptions().isEmpty())

        activity().add(SpeakerActivity("speaker-b", 1500, 2000, score = .9f, overlap = true))
        call("realign")
        val restored = pipeline.visibleCaptions().single()
        assertEquals("Ответ собеседника", restored.text)
        assertEquals("speaker-a", restored.speakerId)
        assertTrue(restored.overlap)
        assertTrue(restored.uncertain)
    }

    @Test fun textOnlyDoesNotDelayUnknownSpeechForAnImpossibleIdentityDecision() {
        val excluded = Contact(name = "Мой голос", type = ContactType.EXCLUDED)
        pipeline.updateContacts(listOf(excluded), emptyList())
        set("active", true)
        accept(AsrResult("now", 0, 1000, "Не задерживайте этот текст", isFinal = true))
        assertEquals("Не задерживайте этот текст", pipeline.visibleCaptions().single().text)
    }

    @Test fun anUnknownSimilarVoiceCannotInheritEarlierExcludedAutomaticBinding() {
        val excluded = Contact(name = "Мой голос", type = ContactType.EXCLUDED)
        pipeline.updateContacts(listOf(excluded), emptyList())
        // Even if clustering keeps the same speaker ID, only the first interval has accepted identity evidence.
        activity().add(SpeakerActivity("lite-id", 0, 4000, score = .95f))
        call("recordLiteVoiceEvidence", "lite-id", SpeechSpan(0, 2000))
        call("recordLiteAutoEvidence", "lite-id", excluded.id, SpeechSpan(0, 2000))
        accept(AsrResult("excluded", 0, 2000, "Скрытая собственная речь", isFinal = true))
        pipeline.store.bindAutomatic("lite-id", excluded.id)
        assertTrue(pipeline.visibleCaptions().isEmpty())

        accept(AsrResult("unknown", 2000, 4000, "Важный ответ другого человека", isFinal = true))
        val visible = pipeline.visibleCaptions().single()
        assertEquals("Важный ответ другого человека", visible.text)
        assertTrue(visible.uncertain)
        assertNull(visible.contactId)

        pipeline.store.revokeAutomatic("lite-id")
        call("realign")
        assertEquals(listOf("Важный ответ другого человека"), pipeline.visibleCaptions().map { it.text })
        assertEquals(excluded.id, pipeline.store.allCaptions().first { it.id == "excluded" }.contactId)
    }

    @Test fun weakFullActivityNeverHidesAutomaticallyExcludedSpeech() {
        val excluded = Contact(name = "Мой голос", type = ContactType.EXCLUDED)
        pipeline.updateContacts(listOf(excluded), emptyList())
        activity().add(SpeakerActivity("full-id", 0, 3000, score = .51f))
        call("recordFullAutoEvidence", "full-id", excluded.id, SpeechSpan(0, 3000))
        pipeline.store.bindAutomatic("full-id", excluded.id)
        accept(AsrResult("weak-full", 0, 3000, "Этот ответ нельзя скрывать", isFinal = true))
        val visible = pipeline.visibleCaptions().single()
        assertTrue(visible.uncertain)
        assertEquals("Этот ответ нельзя скрывать", visible.text)
    }

    @Test fun fullMismatchRevokesFutureIdentityWhileKeepingEarlierConfirmedContact() {
        val excluded = Contact(name = "Мой голос", type = ContactType.EXCLUDED)
        pipeline.updateContacts(listOf(excluded), emptyList())
        activity().add(SpeakerActivity("full-id", 0, 2000, score = .95f))
        call("recordFullAutoEvidence", "full-id", excluded.id, SpeechSpan(0, 2000))
        pipeline.store.bindAutomatic("full-id", excluded.id)
        accept(AsrResult("known", 0, 2000, "Скрытая собственная речь", isFinal = true))
        assertTrue(pipeline.visibleCaptions().isEmpty())

        call("revokeFullAutomatic", "full-id", 2000L)
        activity().add(SpeakerActivity("full-id", 2000, 4000, score = .95f))
        accept(AsrResult("unknown-full", 2000, 4000, "Ответ неизвестного человека", isFinal = true))
        assertEquals(listOf("Ответ неизвестного человека"), pipeline.visibleCaptions().map { it.text })
        assertEquals(excluded.id, pipeline.store.allCaptions().first { it.id == "known" }.contactId)
    }

    @Test fun expiredFullIdentityCannotHideFutureSpeech() {
        val excluded = Contact(name = "Мой голос", type = ContactType.EXCLUDED)
        pipeline.updateContacts(listOf(excluded), emptyList())
        call("recordFullAutoEvidence", "full-id", excluded.id, SpeechSpan(0, 2000))
        pipeline.store.bindAutomatic("full-id", excluded.id)
        activity().add(SpeakerActivity("full-id", 20000, 22000, score = .95f))
        accept(AsrResult("expired-identity", 20000, 22000, "Голос нужно проверить заново", isFinal = true))
        assertEquals("Голос нужно проверить заново", pipeline.visibleCaptions().single().text)
        assertTrue(pipeline.visibleCaptions().single().uncertain)
    }

    @Test fun agingResultsAlsoReleasesFirstSeenEntries() {
        set("latestMs", 100_000L)
        accept(AsrResult("expired", 0, 1000, "Старая реплика", isFinal = true))
        accept(AsrResult("current", 99_000, 100_000, "Текущая реплика", isFinal = true))
        val firstSeen = field("firstSeen") as Map<*, *>
        assertEquals(setOf("current"), firstSeen.keys)
    }

    @Test fun aCompetingSpeakerSplitsCleanEnrollmentEvidence() {
        activity().add(SpeakerActivity("target", 0, 25_000, score = .95f))
        activity().add(SpeakerActivity("interruption", 10_000, 11_000, score = .95f))
        @Suppress("UNCHECKED_CAST")
        val runs = call("cleanFullRuns", "target", 0L, .8f) as List<SpeechSpan>
        assertEquals(listOf(SpeechSpan(0, 10_000), SpeechSpan(11_000, 25_000)), runs)
        assertTrue(runs.none { it.endMs - it.startMs >= 20_000 })
    }

    @Test fun missingPcmCannotBeSplicedIntoAProfile() {
        set("sessionId", "session")
        @Suppress("UNCHECKED_CAST")
        val audio = field("recentAudio") as ArrayDeque<AudioChunk>
        audio.add(AudioChunk("session", 0, 16000, FloatArray(16000)))
        audio.add(AudioChunk("session", 32000, 16000, FloatArray(16000)))
        assertNull(call("samples", 0L, 3000L))
    }

    @Test fun restartingSpeakerModeResetsLiteDecisionClock() {
        set("lastLiteDecision", 600_000L)
        call("configureSpeaker", SpeakerMode.TEXT_ONLY)
        assertEquals(0L, field("lastLiteDecision"))
    }

    @Test fun normalPausePreservesVoiceButLongSilenceExpiresContinuity() {
        set("liteVoiceId", "speaker-a")
        set("litePreviousVector", floatArrayOf(1f, 0f))
        set("lastLiteEvidenceMs", 500L)
        call("processLite", AudioChunk("session", 16000, 16000, FloatArray(1600)))
        assertEquals("speaker-a", field("liteVoiceId"))
        call("processLite", AudioChunk("session", 320000, 16000, FloatArray(1600)))
        assertNull(field("liteVoiceId"))
        assertNull(field("litePreviousVector"))
    }

    @Suppress("UNCHECKED_CAST")
    private fun activity() = field("activities") as MutableList<SpeakerActivity>
    private fun accept(result: AsrResult) { call("acceptResult", result) }
    private fun field(name: String): Any? = CaptionPipeline::class.java.getDeclaredField(name).let { it.isAccessible = true; it.get(pipeline) }
    private fun set(name: String, value: Any) { CaptionPipeline::class.java.getDeclaredField(name).let { it.isAccessible = true; it.set(pipeline, value) } }
    private fun call(name: String, vararg args: Any): Any? = CaptionPipeline::class.java.declaredMethods
        .single { it.name == name && it.parameterCount == args.size }.let { it.isAccessible = true; it.invoke(pipeline, *args) }
}
