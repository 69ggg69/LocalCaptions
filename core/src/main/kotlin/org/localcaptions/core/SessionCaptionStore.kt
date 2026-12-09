package org.localcaptions.core

data class CaptionStoreSnapshot(val captions: List<Caption>, val bindings: List<SpeakerBinding>)

/** In-memory only; bounded independently by age, count and text size. Clear when a session ends. */
class SessionCaptionStore(
    private val maxCaptions: Int = 600,
    private val maxCharacters: Int = 120_000,
    private val maxAgeMs: Long = 30 * 60 * 1000L,
) {
    init { require(maxCaptions > 0 && maxCharacters > 0 && maxAgeMs > 0) }
    private val captions = linkedMapOf<String, Caption>()
    private val bindings = mutableMapOf<String, SpeakerBinding>()
    private data class Undo(val speakerId: String, val previous: SpeakerBinding?)
    private var undo: Undo? = null
    val canUndo: Boolean @Synchronized get() = undo != null

    @Synchronized fun upsert(caption: Caption) {
        if (caption.text.isBlank()) return
        // Input limits protect against unbounded partials as well as many final cards.
        val bounded = if (caption.text.length > maxCharacters) caption.copy(text = caption.text.take(maxCharacters)) else caption
        val previous = captions[caption.id]
        if (previous?.isFinal == true && !caption.isFinal) return
        val binding = caption.speakerId?.let { bindings[it] }
        captions[caption.id] = if (binding?.source == BindingSource.AUTOMATIC &&
            binding.status == BindingStatus.CONFIRMED && !caption.overlap && !caption.uncertain)
            bounded.copy(contactId = previous?.contactId ?: binding.contactId) else bounded
        trim(caption.endMs)
    }

    /** Replace one ASR segment atomically if timed word groups change during partial decoding. */
    @Synchronized fun replaceSegment(segmentId: String, aligned: List<Caption>) {
        val prefix = "$segmentId:"
        val finalExisting = captions.values.any { (it.id == segmentId || it.id.startsWith(prefix)) && it.isFinal }
        if (finalExisting && aligned.any { !it.isFinal }) return
        captions.keys.removeAll { it == segmentId || it.startsWith(prefix) }
        aligned.forEach(::upsert)
    }

    @Synchronized fun bindManual(speakerId: String, contactId: String?) {
        undo = Undo(speakerId, bindings[speakerId])
        bindings[speakerId] = SpeakerBinding(speakerId, contactId, BindingSource.MANUAL)
    }

    /** A manual choice, including an explicit unbinding, always wins. */
    @Synchronized fun bindAutomatic(speakerId: String, contactId: String): Boolean {
        if (bindings[speakerId]?.source == BindingSource.MANUAL) return false
        val existing = bindings[speakerId]
        if (existing?.contactId != null && existing.contactId != contactId) return false
        bindings[speakerId] = SpeakerBinding(speakerId, contactId, BindingSource.AUTOMATIC)
        captions.replaceAll { _, c ->
            if (c.speakerId == speakerId && c.contactId == null && !c.overlap && !c.uncertain)
                c.copy(contactId = contactId) else c
        }
        return true
    }

    /** Stops carrying a formerly recognized identity into new speech; confirmed old cards keep it. */
    @Synchronized fun revokeAutomatic(speakerId: String): Boolean {
        if (bindings[speakerId]?.source != BindingSource.AUTOMATIC) return false
        bindings.remove(speakerId)
        return true
    }

    @Synchronized fun undoLastBinding(): Boolean {
        val change = undo ?: return false
        if (change.previous == null) bindings.remove(change.speakerId)
        else bindings[change.speakerId] = change.previous
        undo = null
        return true
    }

    @Synchronized fun deleteContact(contactId: String) {
        bindings.entries.removeAll { it.value.contactId == contactId }
        captions.replaceAll { _, c -> if (c.contactId == contactId) c.copy(contactId = null) else c }
        // An undo must not resurrect a deleted biometric identity.
        undo = null
    }

    @Synchronized fun binding(speakerId: String): SpeakerBinding? = bindings[speakerId]

    /** Raw automatic identities plus current manual overrides, captured under one lock. Memory only. */
    @Synchronized fun summarySnapshot() = CaptionStoreSnapshot(captions.values.toList(), bindings.values.toList())

    @Synchronized fun allCaptions(): List<Caption> = captions.values.map { caption ->
        val manual = caption.speakerId?.let { bindings[it] }?.takeIf { it.source == BindingSource.MANUAL }
        if (manual != null) caption.copy(contactId = manual.contactId) else caption
    }.sortedWith(compareBy<Caption> { it.startMs }.thenBy { it.id })

    @Synchronized fun visibleCaptions(contacts: List<Contact>, hideExcluded: Boolean = true): List<Caption> {
        val excluded = contacts.filter { it.type == ContactType.EXCLUDED }.map { it.id }.toSet()
        val existing = contacts.map { it.id }.toSet()
        return allCaptions().map { if (it.contactId != null && it.contactId !in existing) it.copy(contactId = null) else it }
            .filter { !hideExcluded || it.contactId !in excluded || it.overlap || it.uncertain }
    }

    @Synchronized fun clear() { captions.clear(); bindings.clear(); undo = null }

    private fun trim(nowMs: Long) {
        captions.entries.removeAll { nowMs - it.value.endMs > maxAgeMs }
        var characters = captions.values.sumOf { it.text.length }
        while (captions.size > maxCaptions || characters > maxCharacters) {
            val oldest = captions.minByOrNull { it.value.endMs } ?: break
            characters -= oldest.value.text.length
            captions.remove(oldest.key)
        }
        // The text buffer is bounded; IDs/bindings are bounded too in long sessions.
        val active = captions.values.mapNotNull { it.speakerId }.toSet()
        if (bindings.size > maxCaptions * 2) bindings.keys.removeAll { it !in active && it != undo?.speakerId }
    }
}

/** Engine-local labels are never reused across a mode/input epoch. Numbering remains session-wide. */
class SpeakerIdRegistry(private val sessionId: String) {
    private var epoch = 0
    private var next = 1
    private val ids = mutableMapOf<String, String>()
    @Synchronized fun newEpoch() { epoch++; ids.clear() }
    @Synchronized fun resolve(engineSpeakerId: String): String = ids.getOrPut(engineSpeakerId) {
        val number = next++
        "$sessionId:$epoch:$number"
    }
    @Synchronized fun label(speakerId: String): String = speakerId.takeIf { it.startsWith("$sessionId:") }
        ?.substringAfterLast(':')?.toIntOrNull()?.takeIf { it in 1 until next }
        ?.let { "Собеседник $it" } ?: "Голос не определён"
}
