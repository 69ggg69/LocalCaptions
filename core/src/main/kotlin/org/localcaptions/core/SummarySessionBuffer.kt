package org.localcaptions.core

data class SummarySessionInput(val utterances: List<SummaryUtterance>, val coverageNote: String? = null)

/**
 * Volatile canonical session text, independent of the smaller reader/undo window. No disk or PCM.
 * Manual overrides are applied at finalization so a late correction affects older buffered speech.
 */
class SummarySessionBuffer(private val maxCharacters: Int = 1_000_000, private val maxCaptions: Int = 12_000) {
    init { require(maxCharacters > 0 && maxCaptions > 0) }
    private val captions = linkedMapOf<String, Caption>()
    private val labels = mutableMapOf<String, String>()
    private val manual = mutableMapOf<String, String?>()
    private data class Undo(val speaker: String, val existed: Boolean, val contact: String?)
    private var undo: Undo? = null
    private var active = false
    private var enabled = false
    private var trimmed = false
    private var partialCoverage = false
    private var characters = 0
    private var latestSeenEndMs = 0L
    private var minimumStartMs = 0L

    @Synchronized fun begin(enabled: Boolean) {
        clear()
        active = true
        this.enabled = enabled
        partialCoverage = !enabled
    }

    @Synchronized fun setEnabled(value: Boolean) {
        if (!active || value == enabled) return
        // Turning off destroys text immediately; enabling later cannot restore missing speech.
        if (!value) { captions.clear(); labels.clear(); manual.clear(); undo = null; characters = 0 }
        partialCoverage = true
        if (value) minimumStartMs = latestSeenEndMs
        enabled = value
    }

    @Synchronized fun record(snapshot: CaptionStoreSnapshot, speakerLabel: (String) -> String) {
        if (!active) return
        latestSeenEndMs = maxOf(latestSeenEndMs, snapshot.captions.maxOfOrNull { it.endMs } ?: 0)
        if (!enabled) return
        snapshot.bindings.filter { it.source == BindingSource.MANUAL && it.status == BindingStatus.CONFIRMED }
            .forEach { manual[it.sessionSpeakerId] = it.contactId }
        for (incoming in snapshot.captions) {
            if (incoming.startMs < minimumStartMs) continue
            if (incoming.text.isBlank()) continue
            val previous = captions[incoming.id]
            if (previous?.isFinal == true && !incoming.isFinal) continue
            val bounded = if (incoming.text.length > maxCharacters) {
                trimmed = true
                incoming.copy(text = incoming.text.takeLast(maxCharacters))
            } else incoming
            captions[incoming.id] = bounded
            characters += bounded.text.length - (previous?.text?.length ?: 0)
            incoming.speakerId?.let { labels.putIfAbsent(it, speakerLabel(it)) }
        }
        while (captions.size > maxCaptions || characters > maxCharacters) {
            val first = captions.entries.minWithOrNull(compareBy<Map.Entry<String, Caption>> { it.value.startMs }.thenBy { it.key }) ?: break
            captions.remove(first.key)
            characters -= first.value.text.length
            trimmed = true
        }
        val retainedSpeakers = captions.values.mapNotNull { it.speakerId }.toSet()
        labels.keys.retainAll(retainedSpeakers)
        // Manual overrides can outlive the reader but never outlive the bounded summary text.
        manual.keys.retainAll(retainedSpeakers + listOfNotNull(undo?.speaker))
    }

    @Synchronized fun bindManual(speaker: String, contact: String?) {
        if (!active || !enabled) return
        undo = Undo(speaker, manual.containsKey(speaker), manual[speaker])
        manual[speaker] = contact
    }

    @Synchronized fun undoBinding() {
        val change = undo ?: return
        if (change.existed) manual[change.speaker] = change.contact else manual.remove(change.speaker)
        undo = null
    }

    @Synchronized fun deleteContact(id: String) {
        captions.replaceAll { _, caption -> if (caption.contactId == id) caption.copy(contactId = null) else caption }
        manual.entries.filter { it.value == id }.forEach { manual[it.key] = null }
        undo = null
    }

    @Synchronized fun snapshot(contacts: List<Contact>, hideExcluded: Boolean): SummarySessionInput {
        if (!active || !enabled) return SummarySessionInput(emptyList())
        val byId = contacts.associateBy { it.id }
        val values = captions.values.sortedWith(compareBy<Caption> { it.startMs }.thenBy { it.id }).mapNotNull { caption ->
            val contactId = if (caption.speakerId != null && manual.containsKey(caption.speakerId)) manual[caption.speakerId] else caption.contactId
            val contact = byId[contactId]
            if (hideExcluded && contact?.type == ContactType.EXCLUDED && !caption.overlap && !caption.uncertain) return@mapNotNull null
            val name = when {
                caption.overlap -> "Говорят одновременно"
                caption.uncertain -> "Голос не определён"
                contact != null -> contact.name
                else -> caption.speakerId?.let { labels[it] } ?: "Голос не определён"
            }
            SummaryUtterance(caption.id, caption.startMs, caption.endMs, caption.text, name, caption.isFinal)
        }
        val notes = listOfNotNull(
            if (trimmed) "Достигнут лимит памяти: использованы только доступные последние реплики разговора." else null,
            if (partialCoverage) "Сохранение саммари было включено не на весь разговор." else null)
        return SummarySessionInput(values, notes.joinToString(" ").ifBlank { null })
    }

    @Synchronized fun clear() {
        captions.clear(); labels.clear(); manual.clear(); undo = null
        active = false; enabled = false; trimmed = false; partialCoverage = false; characters = 0
        latestSeenEndMs = 0; minimumStartMs = 0
    }
}
