package org.localcaptions.ml

/** Pure publication policy over model token boundaries. No acoustic state is changed here. */
internal object GigaAmPublication {
    fun nextSentenceBoundary(text: String, cursor: Int, ends: IntArray, endpoint: Boolean): Int? {
        for (index in ends.indices) {
            val start = if (index == 0) 0 else ends[index - 1]
            val end = ends[index]
            if (end <= cursor) continue
            val fragment = text.substring(maxOf(start, cursor), end)
            val terminal = fragment.indexOfLast { it == '.' || it == '!' || it == '?' }
            if (terminal < 0 || fragment.drop(terminal + 1).any { it.isLetterOrDigit() }) continue
            var boundary = end
            var next = index + 1
            // Consume complete ellipsis/quote punctuation tokens before deciding whether the next word begins.
            while (next < ends.size) {
                val previousEnd = if (next == 0) 0 else ends[next - 1]
                val following = text.substring(previousEnd, ends[next])
                if (following.isEmpty() || following.none { it.isLetterOrDigit() || it.isWhitespace() }) {
                    boundary = ends[next]; next++
                } else break
            }
            if (next == ends.size) {
                if (endpoint) return boundary
                continue
            }
            val nextStart = if (next == 0) 0 else ends[next - 1]
            // A dot followed directly by another digit is part of 15.30 / 09.12, not an endpoint.
            if (nextStart < text.length && text[nextStart].isWhitespace()) return boundary
        }
        return null
    }

    fun durationBoundary(text: String, cursor: Int, ends: IntArray, frames: IntArray,
        firstFrame: Int, maximumFrames: Int): Int? {
        for (index in frames.indices) {
            if (frames[index] - firstFrame < maximumFrames) continue
            val start = if (index == 0) 0 else ends[index - 1]
            val end = ends[index]
            for (position in maxOf(start, cursor + 1) until end) {
                if (text[position].isWhitespace()) return position
            }
        }
        return null
    }
}
