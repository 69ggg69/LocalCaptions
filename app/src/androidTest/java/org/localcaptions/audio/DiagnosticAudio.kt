package org.localcaptions.audio

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Bounded local WAV reader for explicitly authorized diagnostics. */
internal object DiagnosticAudio {
    fun readMono16kPcmWav(file: File): FloatArray {
        require(file.isFile && file.length() in 44L..64_000_000L) { "Expected a bounded readable PCM WAV" }
        val bytes = file.readBytes()
        try {
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF" && String(bytes, 8, 4, Charsets.US_ASCII) == "WAVE")
            var validFormat = false
            var dataOffset = -1
            var dataLength = 0
            var offset = 12
            while (offset + 8 <= bytes.size) {
                val id = String(bytes, offset, 4, Charsets.US_ASCII)
                val length = buffer.getInt(offset + 4)
                require(length >= 0 && offset + 8L + length <= bytes.size) { "Truncated WAV chunk" }
                if (id == "fmt ") {
                    require(length >= 16 && buffer.getShort(offset + 8).toInt() == 1 &&
                        buffer.getShort(offset + 10).toInt() == 1 && buffer.getInt(offset + 12) == 16000 &&
                        buffer.getShort(offset + 22).toInt() == 16) { "WAV must be mono PCM16 at 16000 Hz" }
                    validFormat = true
                }
                if (id == "data") { dataOffset = offset + 8; dataLength = length }
                offset += 8 + length + (length and 1)
            }
            require(validFormat && dataOffset >= 0 && dataLength > 0 && dataLength % 2 == 0)
            return FloatArray(dataLength / 2) { buffer.getShort(dataOffset + it * 2) / 32768f }
        } finally { bytes.fill(0) }
    }
}
