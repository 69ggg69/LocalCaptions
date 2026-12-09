package org.localcaptions.ml

import org.localcaptions.core.AsrResult
import org.localcaptions.core.AudioChunk

/** Stateful, synchronous inference. All calls belong on the same serialized worker. */
interface StreamingAsr : AutoCloseable {
    fun start(sessionId: String)
    fun acceptAudio(chunk: AudioChunk): List<AsrResult>
    fun partialResult(): AsrResult?
    fun finalResult(): AsrResult?
    fun flush(): List<AsrResult>
    fun reset()
}
