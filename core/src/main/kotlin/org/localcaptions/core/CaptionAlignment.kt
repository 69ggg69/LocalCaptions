package org.localcaptions.core

import kotlin.math.max
import kotlin.math.min

/** Time matching only. Segment-only ASR is never arbitrarily split into guessed words. */
class CaptionAligner(private val minimumCoverage: Float = .75f) {
    init { require(minimumCoverage in .5f..1f) }
    private data class Assignment(val speaker: String?, val overlap: Boolean, val uncertain: Boolean,
        val detectedSpeakerIds: List<String> = emptyList())

    fun align(result: AsrResult, activities: List<SpeakerActivity>): List<Caption> {
        if (result.text.isBlank()) return emptyList()
        val timed = result.exactWordTimings && result.words.isNotEmpty() && result.words.all {
            it.startMs >= result.startMs && it.endMs <= result.endMs && it.endMs > it.startMs
        } && result.words.zipWithNext().all { (a, b) -> a.endMs <= b.startMs }
        if (!timed) {
            val a = assign(result.startMs, result.endMs, activities)
            return listOf(Caption(result.segmentId, result.startMs, result.endMs, result.text,
                a.speaker, isFinal = result.isFinal, overlap = a.overlap, uncertain = a.uncertain,
                detectedSpeakerIds = a.detectedSpeakerIds))
        }
        data class Group(val assignment: Assignment, val words: MutableList<WordTiming>)
        val groups = mutableListOf<Group>()
        result.words.forEach { word ->
            val a = assign(word.startMs, word.endMs, activities)
            if (groups.lastOrNull()?.assignment == a) groups.last().words.add(word)
            else groups.add(Group(a, mutableListOf(word)))
        }
        return groups.map { group ->
            val first = group.words.first()
            Caption("${result.segmentId}:${first.startMs}", first.startMs, group.words.last().endMs,
                group.words.joinToString(" ") { it.text }, group.assignment.speaker,
                isFinal = result.isFinal, overlap = group.assignment.overlap, uncertain = group.assignment.uncertain,
                detectedSpeakerIds = group.assignment.detectedSpeakerIds)
        }
    }

    private fun assign(start: Long, end: Long, activity: List<SpeakerActivity>): Assignment {
        if (end <= start) return Assignment(null, false, true)
        val relevant = activity.filter { it.endMs > start && it.startMs < end }
        val boundaries = (listOf(start, end) + relevant.flatMap {
            listOf(max(start, it.startMs), min(end, it.endMs))
        }).distinct().sorted()
        var mixed = false
        val durations = mutableMapOf<String, Long>()
        boundaries.zipWithNext().forEach { (a, b) ->
            val active = relevant.filter { it.startMs < b && it.endMs > a }
            val speakers = active.map { it.sessionSpeakerId }.distinct()
            if (speakers.size > 1 || active.any { it.overlap }) mixed = true
            if (speakers.size == 1 && active.none { it.overlap }) {
                durations[speakers.single()] = (durations[speakers.single()] ?: 0) + b - a
            }
        }
        // Even a short identified interruption prevents whole-segment suppression.
        if (mixed) return Assignment(null, true, true)
        if (durations.size > 1) return Assignment(null, false, true, durations.keys.toList())
        if (durations.isEmpty()) return Assignment(null, false, true)
        val best = durations.entries.single()
        return if (best.value.toDouble() / (end - start) >= minimumCoverage)
            Assignment(best.key, false, false) else Assignment(null, false, true)
    }
}
