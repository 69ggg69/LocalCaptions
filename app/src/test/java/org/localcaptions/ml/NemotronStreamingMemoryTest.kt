package org.localcaptions.ml

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sin
import org.junit.Assert.*
import org.junit.Test
import org.localcaptions.ml.nemotron.MelFrontend

class NemotronStreamingMemoryTest {
    private fun table(name: String): FloatArray {
        val relative = "src/main/assets/models/nemotron/$name"
        val file = listOf(File(relative), File("app/$relative")).first { it.isFile }
        val b = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(b.remaining()).also { b.get(it) }
    }

    @Test fun discardingPastAudioPreservesEveryMelBitAndBoundsHistory() {
        val filters = table("frontend_mel128_257.bin")
        val hann = table("hann400.bin")
        val bounded = MelFrontend(filters, hann)
        val reference = MelFrontend(filters, hann)
        val audio = FloatArray(16_000 * 35) { i ->
            (sin(i * .123) * .1 + sin(i * .0345) * .03).toFloat()
        }
        reference.append(audio)
        var next = 0
        var checked = 0
        var offset = 0
        while (offset < audio.size) {
            val count = minOf(1600, audio.size - offset)
            bounded.append(audio, offset, count)
            offset += count
            while (bounded.isFinal(next + 103)) {
                val actual = FloatArray(104 * 128)
                val expected = FloatArray(actual.size)
                bounded.frames(next, 104, actual)
                reference.frames(next, 104, expected)
                assertArrayEquals("mel block $next", expected, actual, 0f)
                next += 72
                bounded.discardBefore(next)
                assertTrue("Audio history grows", bounded.retainedSamples < 20_000)
                assertTrue("Mel history grows", bounded.retainedFrames <= 32)
                checked++
            }
        }
        assertTrue("Not enough overlapping chunks checked", checked > 40)
        bounded.close()
        reference.close()
        val remaining = audio.size / 160 - next
        if (remaining > 0) {
            val actual = FloatArray(remaining * 128)
            val expected = FloatArray(actual.size)
            bounded.frames(next, remaining, actual)
            reference.frames(next, remaining, expected)
            assertArrayEquals(expected, actual, 0f)
        }
    }
}
