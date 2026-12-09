package org.localcaptions.core

import org.junit.Assert.*
import org.junit.Test

class ContactMatcherTest {
    private val mother = Contact(id = "mother", name = "Мой голос", type = ContactType.EXCLUDED)
    private val relative = Contact(id = "relative", name = "Родственник")
    private val quality = ProfileQuality(2500)
    private fun profile(contact: Contact, vector: FloatArray = floatArrayOf(1f, 0f), version: String = "1") =
        VoiceProfile(contactId = contact.id, modelId = "campplus", modelVersion = version, embedding = vector, quality = quality)
    private fun match(m: ContactMatcher, time: Long, contacts: List<Contact> = listOf(mother),
                      profiles: List<VoiceProfile> = listOf(profile(mother)), speech: Long = 2000,
                      overlap: Boolean = false, auto: Boolean = true, hide: Boolean = true,
                      query: FloatArray = floatArrayOf(1f, 0f)) =
        m.identify(query, "campplus", "1", contacts, profiles, speech, time, overlap, auto, hide)

    @Test fun exclusionRequiresThreeSeparatedCleanObservations() {
        val m = ContactMatcher()
        assertFalse(match(m, 0)!!.stable)
        assertFalse(match(m, 500)!!.stable)
        assertTrue(match(m, 1000)!!.stable)
    }
    @Test fun rapidDuplicateEvidenceDoesNotBuildConfidence() {
        val m = ContactMatcher()
        repeat(30) { assertFalse(match(m, it.toLong())!!.stable) }
    }
    @Test fun ordinaryContactStabilizesEarlier() {
        val m = ContactMatcher()
        assertFalse(match(m, 0, listOf(relative), listOf(profile(relative)))!!.stable)
        assertTrue(match(m, 500, listOf(relative), listOf(profile(relative)))!!.stable)
    }
    @Test fun closeRunnerUpPreventsFalseExclusion() {
        val contacts = listOf(mother, relative)
        val profiles = listOf(profile(mother), profile(relative, floatArrayOf(.98f, .2f)))
        assertNull(match(ContactMatcher(), 0, contacts, profiles))
    }
    @Test fun manySamplesForOneContactDoNotActAsRunnerUp() {
        val profiles = listOf(profile(mother), profile(mother, floatArrayOf(.99f, .1f)))
        assertNotNull(match(ContactMatcher(), 0, profiles = profiles))
    }
    @Test fun shortNoisyInterjectionCannotIdentifyOrStabilize() {
        val m = ContactMatcher()
        match(m, 0); match(m, 500)
        assertNull(match(m, 1000, speech = 200))
        assertFalse(match(m, 1500)!!.stable)
    }
    @Test fun overlapResetsPreviouslyAccumulatedEvidence() {
        val m = ContactMatcher()
        match(m, 0); match(m, 500)
        assertNull(match(m, 1000, overlap = true))
        assertFalse(match(m, 1500)!!.stable)
    }
    @Test fun excludedRecognitionRemainsActiveWithNormalNamesDisabled() {
        val m = ContactMatcher()
        assertNotNull(match(m, 0, auto = false))
        assertNull(match(m, 500, listOf(relative), listOf(profile(relative)), auto = false))
        assertNull(match(m, 1000, auto = false, hide = false))
    }
    @Test fun disabledNormalContactsStillCompeteAgainstExclusion() {
        assertNull(match(ContactMatcher(), 0, listOf(mother, relative),
            listOf(profile(mother), profile(relative, floatArrayOf(.98f, .2f))), auto = false))
    }
    @Test fun incompatibleDeletedAndRejectedProfilesAreIgnored() {
        assertNull(match(ContactMatcher(), 0, profiles = listOf(profile(mother, version = "2"))))
        assertNull(match(ContactMatcher(), 0, contacts = emptyList()))
        val rejected = VoiceProfile(contactId = mother.id, modelId = "campplus", modelVersion = "1",
            embedding = floatArrayOf(1f, 0f), quality = quality.copy(overlap = true))
        assertNull(match(ContactMatcher(), 0, profiles = listOf(rejected)))
    }
    @Test fun unrecognizedVoiceIsNotForcedToNearestContact() {
        assertNull(match(ContactMatcher(), 0, query = floatArrayOf(0f, 1f)))
    }
    @Test fun longPauseAndReversedTimeResetStability() {
        val m = ContactMatcher()
        match(m, 0); match(m, 500)
        assertFalse(match(m, 6000)!!.stable)
        assertFalse(match(m, 100)!!.stable)
    }
    @Test fun invalidVectorFailsConservatively() {
        assertNull(match(ContactMatcher(), 0, query = floatArrayOf(Float.NaN, 1f)))
        assertNull(match(ContactMatcher(), 0, query = floatArrayOf(0f, 0f)))
        assertNull(match(ContactMatcher(), 0, query = floatArrayOf(1f)))
    }
    @Test fun profileCopiesAndNormalizesSensitiveVector() {
        val raw = floatArrayOf(3f, 4f)
        val p = profile(mother, raw)
        raw.fill(0f)
        assertArrayEquals(floatArrayOf(.6f, .8f), p.embedding, .0001f)
        p.embedding.fill(0f)
        assertEquals(.6f, p.embedding[0], .0001f)
        assertEquals("VoiceProfile(redacted)", p.toString())
    }
}
