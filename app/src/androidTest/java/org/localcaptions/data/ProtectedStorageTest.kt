package org.localcaptions.data

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.UUID
import javax.crypto.AEADBadTagException
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.Contact
import org.localcaptions.core.ProfileQuality
import org.localcaptions.core.ThemeMode
import org.localcaptions.core.VoiceProfile

/** Run on Android 14+; these intentionally exercise the actual Android Keystore and SQLite. */
@RunWith(AndroidJUnit4::class)
class ProtectedStorageTest {
    private val context: Context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun encryptionRandomizesCiphertextAndRejectsTamperingAndWrongIdentity() {
        val cipher = ProfileCipher()
        val data = "Чувствительный профиль".toByteArray()
        val first = cipher.encrypt(data, "profile-A")
        val second = cipher.encrypt(data, "profile-A")
        assertFalse(first.contentEquals(second))
        assertFalse(first.toString(Charsets.UTF_8).contains("профиль"))
        assertArrayEquals(data, cipher.decrypt(first, "profile-A"))
        assertThrows(AEADBadTagException::class.java) { cipher.decrypt(first, "profile-B") }
        val changed = first.copyOf().apply { this[lastIndex] = (last().toInt() xor 1).toByte() }
        assertThrows(AEADBadTagException::class.java) { cipher.decrypt(changed, "profile-A") }
    }

    @Test fun repositoryRoundTripsProfilesAndCascadesDeletionWithoutConsentBypass() = runBlocking {
        val repository = ContactRepository(context)
        val contact = Contact(id = UUID.randomUUID().toString(), name = "Тест хранилища", note = "Локальная заметка")
        try {
            repository.upsert(contact)
            assertEquals(contact.name, repository.contacts.first().single { it.id == contact.id }.name)
            val profile = VoiceProfile(contactId = contact.id, modelId = "test", modelVersion = "1",
                embedding = floatArrayOf(3f, 4f), quality = ProfileQuality(2500))
            var rejected = false
            try { repository.saveProfile(profile, consent = false) } catch (_: IllegalArgumentException) { rejected = true }
            assertTrue(rejected)
            assertTrue(repository.profiles(contact.id).isEmpty())
            repository.saveProfile(profile, consent = true)
            assertArrayEquals(floatArrayOf(.6f, .8f), repository.profiles(contact.id).single().embedding, .0001f)
            SQLiteDatabase.openDatabase(context.getDatabasePath("contacts.db").path, null, SQLiteDatabase.OPEN_READONLY).use { db ->
                db.rawQuery("SELECT encryptedName, encryptedNote FROM contacts WHERE id = ?", arrayOf(contact.id)).use { cursor ->
                    assertTrue(cursor.moveToFirst())
                    assertFalse(cursor.getBlob(0).contentEquals(contact.name.toByteArray()))
                    assertFalse(cursor.getBlob(1).contentEquals(contact.note!!.toByteArray()))
                }
                db.rawQuery("SELECT encryptedEmbedding FROM voice_profiles WHERE contactId = ?", arrayOf(contact.id)).use { cursor ->
                    assertTrue(cursor.moveToFirst())
                    assertEquals(1.toByte(), cursor.getBlob(0)[0]) // Versioned authenticated ciphertext envelope.
                    assertTrue(cursor.getBlob(0).size > 4 + 2 * 4)
                }
            }
            repository.delete(contact.id)
            assertTrue(repository.profiles(contact.id).isEmpty())
            assertFalse(repository.contacts.first().any { it.id == contact.id })
        } finally { repository.delete(contact.id); repository.close() }
    }

    @Test fun settingsPersistAcrossRepositoryInstancesAndClampTextSize() = runBlocking {
        val first = PreferenceRepository(context)
        val original = first.preferences.first()
        try {
            first.update { it.copy(theme = ThemeMode.DARK, textSizeSp = 99, preferredInputId = 123, preferBuiltInInput = false) }
            val persisted = PreferenceRepository(context).preferences.first()
            assertEquals(ThemeMode.DARK, persisted.theme)
            assertEquals(42, persisted.textSizeSp)
            assertEquals(123, persisted.preferredInputId)
            assertFalse(persisted.preferBuiltInInput)
            first.update { it.copy(preferredInputId = null) }
            assertNull(first.preferences.first().preferredInputId)
            assertFalse("Explicit system automatic must persist independently of an absent device ID",
                PreferenceRepository(context).preferences.first().preferBuiltInInput)
            first.update { it.copy(preferBuiltInInput = true) }
            assertTrue("Built-in policy must survive reconnects without a saved transient device ID",
                PreferenceRepository(context).preferences.first().preferBuiltInInput)
            first.update { it.copy(saveSummaries = false) }
            assertFalse("Summary persistence can be disabled independently of capture preferences",
                PreferenceRepository(context).preferences.first().saveSummaries)
            first.update { it.copy(saveSummaries = true) }
            assertTrue(PreferenceRepository(context).preferences.first().saveSummaries)
        } finally { first.update { original } }
    }

    @Test fun enrollmentBatchRollsBackOnInvalidSampleAndSqlConstraintFailure() = runBlocking {
        val repository = ContactRepository(context)
        val contact = Contact(name = "Проверка транзакции")
        fun profile(accepted: Boolean = true) = VoiceProfile(contactId = contact.id,
            modelId = "test", modelVersion = "1", embedding = floatArrayOf(3f, 4f),
            quality = ProfileQuality(2500, accepted = accepted))
        try {
            repository.upsert(contact)
            val first = profile()
            var validationFailed = false
            try { repository.saveProfiles(listOf(first, profile(accepted = false)), consent = true) }
            catch (_: IllegalArgumentException) { validationFailed = true }
            assertTrue(validationFailed)
            assertTrue("Earlier inserts in an invalid batch must roll back", repository.profiles(contact.id).isEmpty())
            val second = profile()
            repository.saveProfiles(listOf(first, second), consent = true)
            assertEquals(2, repository.profiles(contact.id).size)
            val third = profile()
            var constraintFailed = false
            try { repository.saveProfiles(listOf(third, first), consent = true) }
            catch (_: android.database.sqlite.SQLiteConstraintException) { constraintFailed = true }
            assertTrue(constraintFailed)
            val stored = repository.profiles(contact.id).map { it.id }.toSet()
            assertEquals(setOf(first.id, second.id), stored)
            assertFalse(stored.contains(third.id))
        } finally { repository.delete(contact.id); repository.close() }
    }
}
