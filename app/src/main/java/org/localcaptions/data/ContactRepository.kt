package org.localcaptions.data

import android.content.Context
import androidx.room.Room
import androidx.room.withTransaction
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withContext
import org.localcaptions.core.Contact
import org.localcaptions.core.ContactType
import org.localcaptions.core.ProfileQuality
import org.localcaptions.core.VoiceProfile

/** Contacts and consented vectors only. Raw enrollment audio and transcripts are never persisted. */
class ContactRepository(context: Context) : AutoCloseable {
    private val database = Room.databaseBuilder(context.applicationContext, ContactDatabase::class.java, "contacts.db")
        .setJournalMode(androidx.room.RoomDatabase.JournalMode.TRUNCATE)
        .addMigrations(MIGRATION_1_2)
        .build()
    private val dao = database.contacts()
    private val cipher = ProfileCipher()

    val contacts: Flow<List<Contact>> = dao.observeContacts().map { rows -> rows.map(::decode) }.flowOn(Dispatchers.IO)
    val voiceProfiles: Flow<List<VoiceProfile>> = dao.observeProfiles().map { rows -> rows.map(::decode) }.flowOn(Dispatchers.IO)
    fun observeContacts(): Flow<List<Contact>> = contacts

    suspend fun upsert(contact: Contact) = withContext(Dispatchers.IO) {
        dao.upsertContact(ContactEntity(contact.id,
            cipher.encrypt(contact.name.toByteArray(Charsets.UTF_8), "contact-name:${contact.id}"),
            contact.note?.let { cipher.encrypt(it.toByteArray(Charsets.UTF_8), "contact-note:${contact.id}") },
            contact.color, contact.type.name, contact.isSelf, contact.createdAt, contact.updatedAt))
    }

    suspend fun delete(contactId: String) = withContext(Dispatchers.IO) {
        // FK cascade removes all encrypted samples and embeddings with the contact.
        dao.deleteContact(contactId)
    }

    suspend fun profiles(contactId: String): List<VoiceProfile> = withContext(Dispatchers.IO) {
        dao.profiles(contactId).map(::decode)
    }

    suspend fun allProfiles(): List<VoiceProfile> = withContext(Dispatchers.IO) { dao.allProfiles().map(::decode) }

    /** A manual name binding is not consent to store a biometric profile. */
    suspend fun saveProfile(profile: VoiceProfile, consent: Boolean) = saveProfiles(listOf(profile), consent)

    /** A multi-window enrollment is all-or-nothing, including validation and SQL failures. */
    suspend fun saveProfiles(profiles: List<VoiceProfile>, consent: Boolean) = withContext(Dispatchers.IO) {
        require(consent) { "Speaker consent required" }
        require(profiles.isNotEmpty()) { "No voice samples supplied" }
        database.withTransaction { profiles.forEach { insertProtectedProfile(it) } }
    }

    private suspend fun insertProtectedProfile(profile: VoiceProfile) {
        require(profile.quality.usable) { "Voice sample is not suitable for enrollment" }
        val embedding = profile.embedding
        require(embedding.size <= MAX_DIMENSIONS)
        val bytes = ByteBuffer.allocate(4 + embedding.size * 4).order(ByteOrder.LITTLE_ENDIAN).apply {
            putInt(embedding.size); embedding.forEach(::putFloat)
        }.array()
        try {
            dao.insertProfile(ProfileEntity(profile.id, profile.contactId, profile.modelId, profile.modelVersion,
                cipher.encrypt(bytes, profileContext(profile.id, profile.contactId, profile.modelId, profile.modelVersion)),
                profile.quality.cleanSpeechMs, profile.quality.clippingFraction, profile.quality.overlap,
                profile.quality.accepted, profile.createdAt))
        } finally { bytes.fill(0); embedding.fill(0f) }
    }

    suspend fun deleteProfile(profileId: String) = withContext(Dispatchers.IO) { dao.deleteProfile(profileId) }

    private fun decode(row: ContactEntity) = Contact(
        id = row.id,
        name = cipher.decrypt(row.encryptedName, "contact-name:${row.id}").toString(Charsets.UTF_8),
        note = row.encryptedNote?.let { cipher.decrypt(it, "contact-note:${row.id}").toString(Charsets.UTF_8) },
        color = row.color, type = ContactType.valueOf(row.type), isSelf = row.isSelf,
        createdAt = row.createdAt, updatedAt = row.updatedAt,
    )

    private fun decode(row: ProfileEntity): VoiceProfile {
        val bytes = cipher.decrypt(row.encryptedEmbedding,
            profileContext(row.id, row.contactId, row.modelId, row.modelVersion))
        try {
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val size = buffer.int
            require(size in 1..MAX_DIMENSIONS && bytes.size == 4 + size * 4) { "Invalid protected profile" }
            val vector = FloatArray(size) { buffer.float }
            return try { VoiceProfile(row.id, row.contactId, row.modelId, row.modelVersion, vector,
                ProfileQuality(row.cleanSpeechMs, row.clippingFraction, row.overlap, row.accepted), row.createdAt) }
            finally { vector.fill(0f) }
        } finally { bytes.fill(0) }
    }

    override fun close() { database.close() }

    private fun profileContext(id: String, contactId: String, model: String, version: String) =
        // Length prefixes make authentication contexts unambiguous even with arbitrary IDs.
        listOf("profile-v1", id, contactId, model, version).joinToString("") { "${it.length}:$it" }

    private companion object { const val MAX_DIMENSIONS = 8192 }
}
