package org.localcaptions.ml

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.AudioChunk

/** Actual native inference, bundled weights and no network. Run on arm64 physical device. */
@RunWith(AndroidJUnit4::class)
class InferenceSmokeTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun tOneProducesStreamingPartialAndFinalRussianText() {
        val models = ModelRepository(context)
        models.installBundled()
        assertTrue(models.verify("tone"))
        val (_, samples8k) = reference()
        val sampleRate = 16000
        val samples = upsampleFixture(samples8k)
        val results = mutableListOf<org.localcaptions.core.AsrResult>()
        TOneAsr(models.directory("tone")).use { engine ->
            engine.start("smoke")
            var start = 0
            while (start < samples.size) {
                val end = minOf(start + sampleRate / 10, samples.size)
                results += engine.acceptAudio(AudioChunk("smoke", start.toLong(), sampleRate, samples.copyOfRange(start, end)))
                start = end
            }
            results += engine.flush()
            assertTrue("No partial updates", results.any { !it.isFinal && it.text.isNotBlank() })
            val final = results.filter { it.isFinal }.joinToString(" ") { it.text }
            assertTrue("Expected Russian fixture transcription", final.contains("бригада") && final.contains("жду"))
            assertTrue(results.all { !it.exactWordTimings && it.words.isEmpty() })
            assertTrue(engine.flush().isEmpty())
            val oldIds = results.map { it.segmentId }.toSet()
            engine.reset()
            assertNull(engine.partialResult())
            val next = engine.acceptAudio(AudioChunk("smoke", 100_000, sampleRate, samples)) + engine.flush()
            assertTrue("Reset reused existing caption IDs", next.none { it.segmentId in oldIds })
            assertTrue(next.all { it.startMs >= 100_000L * 1000 / sampleRate })
            engine.reset()
            engine.acceptAudio(AudioChunk("smoke", 0, 16000, samples.copyOfRange(0, 1600)))
            assertThrows(IllegalArgumentException::class.java) {
                engine.acceptAudio(AudioChunk("smoke", 1600, 8000, FloatArray(800)))
            }
        }
        Log.i("LocalCaptionsSmoke", "T-one partial/final native inference passed")
    }

    @Test fun camPlusProducesFiniteUnitEmbeddingsAndSileroDetectsSpeech() {
        val models = ModelRepository(context)
        models.installBundled()
        val (_, samples8k) = reference()
        val samples = upsampleFixture(samples8k)
        SherpaEmbedding(java.io.File(models.directory("campplus"), "campplus.onnx")).use { engine ->
            val vector = engine.extract(samples)
            assertEquals(192, vector.size)
            assertTrue(vector.all { it.isFinite() })
            assertEquals(1.0, kotlin.math.sqrt(vector.sumOf { it.toDouble() * it }), 1e-4)
        }
        TitaNetEmbedding(java.io.File(models.directory("titanet-small"), "titanet_small.onnx")).use { engine ->
            val vector = engine.extract(samples)
            assertEquals(192, vector.size)
            assertTrue(vector.all { it.isFinite() })
            assertEquals(1.0, kotlin.math.sqrt(vector.sumOf { it.toDouble() * it }), 1e-4)
        }
        SileroSpeechGate(java.io.File(models.directory("silero"), "silero_vad.onnx")).use { gate ->
            assertTrue("Reference voice not detected", gate.speechFraction(samples) > 0.3f)
            assertEquals(0f, gate.speechFraction(FloatArray(32000)), 0.01f)
        }
        Log.i("LocalCaptionsSmoke", "CAM++ unit embeddings + Silero speech/silence inference passed")
    }

    @Test fun nemotronGpuStreamsWithBoundedStateAndOverlapFlags() {
        val models = ModelRepository(context)
        models.installBundled()
        assertTrue(models.verify("nemotron"))
        val (_, samples8k) = reference()
        val samples = upsampleFixture(samples8k)
        val started = System.nanoTime()
        NemotronFullDiarizer(models.directory("nemotron")).use { engine ->
            engine.start("full-smoke")
            val activities = mutableListOf<org.localcaptions.core.SpeakerActivity>()
            for (start in samples.indices step 1600) {
                val chunk = samples.copyOfRange(start, minOf(start + 1600, samples.size))
                activities += engine.acceptAudio(AudioChunk("full-smoke", start.toLong(), 16000, chunk))
            }
            activities += engine.flush()
            assertTrue("Nemotron did not detect any reference speech", activities.isNotEmpty())
            assertTrue(activities.all { it.endMs > it.startMs && it.startMs >= 0 && (it.score ?: -1f) in 0f..1f })
            assertTrue(activities.map { it.sessionSpeakerId }.distinct().size <= 8)
            assertTrue(engine.flush().isEmpty())
            val oldIds = activities.map { it.sessionSpeakerId }.toSet()
            engine.start("full-smoke")
            val next = engine.acceptAudio(AudioChunk("full-smoke", 0, 16000, samples)) + engine.flush()
            assertTrue(next.none { it.sessionSpeakerId in oldIds })
        }
        Log.i("LocalCaptionsSmoke", "Nemotron FP32 GPU two streaming epochs passed in ${(System.nanoTime()-started)/1e6} ms")
    }

    private fun upsampleFixture(samples: FloatArray) = FloatArray(samples.size * 2) { index ->
        val first = index / 2
        if (index % 2 == 0) samples[first]
        else (samples[first] + samples[minOf(first + 1, samples.lastIndex)]) * 0.5f
    }

    private fun reference(): Pair<Int, FloatArray> {
        val bytes = context.assets.open("models/tone/0.wav").use { it.readBytes() }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF")
        var rate = 0
        var dataStart = 0
        var dataLength = 0
        var offset = 12
        while (offset + 8 <= bytes.size) {
            val name = String(bytes, offset, 4, Charsets.US_ASCII)
            val length = buffer.getInt(offset + 4)
            if (name == "fmt ") {
                require(buffer.getShort(offset + 8).toInt() == 1)
                require(buffer.getShort(offset + 10).toInt() == 1)
                rate = buffer.getInt(offset + 12)
                require(buffer.getShort(offset + 22).toInt() == 16)
            }
            if (name == "data") { dataStart = offset + 8; dataLength = length; break }
            offset += 8 + length + (length and 1)
        }
        require(rate > 0 && dataStart + dataLength <= bytes.size)
        return rate to FloatArray(dataLength / 2) { buffer.getShort(dataStart + it * 2) / 32768f }
    }
}
