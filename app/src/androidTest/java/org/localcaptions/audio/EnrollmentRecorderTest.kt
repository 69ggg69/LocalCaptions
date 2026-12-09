package org.localcaptions.audio

import android.content.Context
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.AudioChunk
import org.localcaptions.core.Contact
import org.localcaptions.data.ContactRepository
import org.localcaptions.ml.ModelRepository
import org.localcaptions.ui.UiEnrollment

/** Official public model reference audio; no microphone, private conversation or transcript persistence. */
@RunWith(AndroidJUnit4::class)
class EnrollmentRecorderTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun consentingReferenceVoicePassesVadAndPersistsSeveralProtectedProfiles() = runBlocking {
        withTimeout(120_000) {
            val models = ModelRepository(context).also { it.installBundled() }
            val repository = ContactRepository(context)
            val contact = Contact(name = "Проверка регистрации")
            val recorder = EnrollmentRecorder(models)
            val updates = AtomicReference<UiEnrollment>()
            val errors = CopyOnWriteArrayList<String>()
            recorder.onUpdate = { updates.set(it) }
            recorder.onError = { errors.add(it) }
            val samples = ReferenceAudio.repeatedSpeech(context, 30)
            try {
                repository.upsert(contact)
                recorder.start(contact.id) // The public fixture is explicitly authorized test material.
                for (offset in samples.indices step 1600) {
                    recorder.accept(AudioChunk("enrollment-fixture", offset.toLong(), 16000,
                        samples.copyOfRange(offset, minOf(offset + 1600, samples.size))))
                    delay(100) // Exercise a live bounded queue without intentionally overloading it.
                }
                recorder.stop()
                val checked = updates.get()
                assertNotNull(checked)
                assertFalse(checked.recording)
                assertTrue("VAD found less than 20 seconds in the official reference", checked.usableSeconds >= 20)
                assertTrue("Quality gate rejected the official reference: ${checked.qualityMessage}", checked.canSave)
                assertTrue("Enrollment reported errors", errors.isEmpty())
                val saved = recorder.save(repository)
                assertTrue("Expected several independent enrollment windows", saved >= 3)
                val profiles = repository.profiles(contact.id)
                assertEquals(saved, profiles.size)
                assertTrue(profiles.all { it.modelId == "campplus" && it.quality.usable })
                assertFalse(updates.get().canSave)
                var duplicateRejected = false
                try { recorder.save(repository) } catch (_: IllegalStateException) { duplicateRejected = true }
                assertTrue("Saving twice must not reuse cleared raw audio", duplicateRejected)
                repository.delete(contact.id)
                assertTrue(repository.profiles(contact.id).isEmpty())
            } finally {
                samples.fill(0f)
                runCatching { recorder.stop() }
                recorder.close()
                repository.delete(contact.id)
                repository.close()
            }
        }
    }
}

internal object ReferenceAudio {
    /** Crop the first spoken phrase; the official WAV includes a long silence after it. */
    fun phrase(context: Context): FloatArray {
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
            require(length >= 0 && offset + 8L + length <= bytes.size)
            if (name == "fmt ") {
                require(buffer.getShort(offset + 8).toInt() == 1)
                require(buffer.getShort(offset + 10).toInt() == 1)
                require(buffer.getShort(offset + 22).toInt() == 16)
                rate = buffer.getInt(offset + 12)
            }
            if (name == "data") { dataStart = offset + 8; dataLength = length; break }
            offset += 8 + length + (length and 1)
        }
        require(rate == 8000 && dataStart > 0)
        val count = minOf(dataLength / 2, rate * 32 / 10)
        val input = FloatArray(count) { buffer.getShort(dataStart + it * 2) / 32768f }
        return FloatArray(input.size * 2) { index ->
            val first = index / 2
            if (index % 2 == 0) input[first]
            else (input[first] + input[minOf(first + 1, input.lastIndex)]) * .5f
        }.also { input.fill(0f); bytes.fill(0) }
    }

    fun repeatedSpeech(context: Context, seconds: Int): FloatArray {
        val phrase = phrase(context)
        return try { FloatArray(seconds * 16000) { phrase[it % phrase.size] } }
        finally { phrase.fill(0f) }
    }

    fun utteranceWithTail(context: Context): FloatArray {
        val speech = phrase(context)
        return FloatArray(6 * 16000).also { speech.copyInto(it); speech.fill(0f) }
    }
}
