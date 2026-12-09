package org.localcaptions.audio

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CopyOnWriteArrayList
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.AppPreferences
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.Caption
import org.localcaptions.core.SpeakerMode
import org.localcaptions.ml.ModelRepository

/** Real stateful engines and public fixture PCM, including GPU FULL. No live microphone is opened. */
@RunWith(AndroidJUnit4::class)
class PipelineSmokeTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun liteFullAndTextSwitchKeepAsrSessionAndReadCaptionsUntilExplicitStop() = runBlocking {
        withTimeout(180_000) {
            val models = ModelRepository(context).also { it.installBundled() }
            val pipeline = CaptionPipeline(models)
            val errors = CopyOnWriteArrayList<String>()
            pipeline.onError = { errors.add(it) }
            pipeline.updatePreferences(AppPreferences(hideExcluded = false))
            val samples = ReferenceAudio.utteranceWithTail(context)
            try {
                val session = pipeline.start(SpeakerMode.LITE)
                assertEquals(SpeakerMode.LITE, pipeline.effectiveMode)
                var cursor = 0L
                suspend fun feed() {
                    for (offset in samples.indices step 1600) {
                        val part = samples.copyOfRange(offset, minOf(offset + 1600, samples.size))
                        pipeline.accept(AudioChunk(session, cursor, 16000, part))
                        cursor += part.size
                        delay(100)
                    }
                }
                feed()
                val lite = awaitFinals(pipeline, 1)
                assertTrue(lite.all { it.id.startsWith(session) })
                assertTrue(lite.any { it.text.isNotBlank() })

                assertEquals(SpeakerMode.FULL, pipeline.switchMode(SpeakerMode.FULL))
                assertPreserved(lite, pipeline.visibleCaptions())
                feed()
                assertEquals("GPU FULL fell back during streaming", SpeakerMode.FULL, pipeline.effectiveMode)
                val full = awaitFinals(pipeline, lite.size + 1)
                assertPreserved(lite, full)
                assertTrue(full.all { it.id.startsWith(session) })

                assertEquals(SpeakerMode.TEXT_ONLY, pipeline.switchMode(SpeakerMode.TEXT_ONLY))
                assertPreserved(full, pipeline.visibleCaptions())
                feed()
                val textOnly = awaitFinals(pipeline, full.size + 1)
                assertPreserved(full, textOnly)
                assertTrue(textOnly.all { it.id.startsWith(session) })
                assertTrue("A paced public fixture should not break an engine", errors.isEmpty())

                pipeline.stop()
                assertTrue("Session text must be cleared on stop", pipeline.visibleCaptions().isEmpty())
                assertTrue(pipeline.store.allCaptions().isEmpty())
                val nextSession = pipeline.start(SpeakerMode.TEXT_ONLY)
                assertNotEquals(session, nextSession)
                assertTrue(pipeline.visibleCaptions().isEmpty())
                pipeline.stop()
            } finally { samples.fill(0f); runCatching { pipeline.stop() }; pipeline.close() }
        }
    }

    @Test fun overloadingInputDoesNotBlockCaptureAndReportsDroppedAudio() = runBlocking {
        withTimeout(60_000) {
            val models = ModelRepository(context).also { it.installBundled() }
            val pipeline = CaptionPipeline(models)
            val errors = CopyOnWriteArrayList<String>()
            pipeline.onError = { errors.add(it) }
            try {
                val session = pipeline.start(SpeakerMode.TEXT_ONLY)
                val silence = FloatArray(1600)
                val began = System.nanoTime()
                repeat(2000) { index -> pipeline.accept(AudioChunk(session, index * 1600L, 16000, silence)) }
                val feedMs = (System.nanoTime() - began) / 1_000_000
                assertTrue("Capture enqueue blocked for ${feedMs}ms", feedMs < 5000)
                assertTrue("Overload must be visible instead of accumulating an unlimited queue",
                    errors.any { it.contains("пропущен") })
                assertTrue(pipeline.store.allCaptions().size <= 600)
                pipeline.stop()
                assertTrue(pipeline.visibleCaptions().isEmpty())
            } finally { runCatching { pipeline.stop() }; pipeline.close() }
        }
    }

    private suspend fun awaitFinals(pipeline: CaptionPipeline, minimum: Int): List<Caption> = withTimeout(15_000) {
        var final = pipeline.visibleCaptions().filter { it.isFinal }
        while (final.size < minimum) {
            delay(100)
            final = pipeline.visibleCaptions().filter { it.isFinal }
        }
        final
    }

    private fun assertPreserved(before: List<Caption>, after: List<Caption>) {
        val current = after.associateBy { it.id }
        before.forEach { caption ->
            val retained = current[caption.id]
            assertNotNull("Mode switching discarded a caption", retained)
            assertEquals(caption.text, retained!!.text)
            assertEquals(caption.startMs, retained.startMs)
            assertEquals(caption.endMs, retained.endMs)
            if (caption.contactId != null) assertEquals(caption.contactId, retained.contactId)
        }
    }
}
