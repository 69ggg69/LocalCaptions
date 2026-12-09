package org.localcaptions.data

import android.content.Context
import androidx.room.Room
import androidx.room.RoomDatabase
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withContext
import org.localcaptions.core.ConversationSummary
import org.localcaptions.core.SummarySourceKind

/** Only explicitly enabled conversation summaries persist. Never accepts PCM or raw transcripts. */
class SummaryRepository(context: Context) : AutoCloseable {
    private val database = Room.databaseBuilder(context.applicationContext, ContactDatabase::class.java, "contacts.db")
        .setJournalMode(RoomDatabase.JournalMode.TRUNCATE)
        .addMigrations(MIGRATION_1_2)
        .build()
    private val dao = database.summaries()
    private val cipher = ProfileCipher()

    val summaries: Flow<List<ConversationSummary>> = dao.observeSummaries()
        .map { rows -> rows.map(::decode) }.flowOn(Dispatchers.IO)
    val latest: Flow<ConversationSummary?> = dao.observeLatest().map { it?.let(::decode) }.flowOn(Dispatchers.IO)

    suspend fun save(summary: ConversationSummary) = withContext(Dispatchers.IO) {
        dao.upsert(SummaryEntity(summary.id, summary.startedAt, summary.endedAt, summary.zoneId,
            protect(summary.title, summary.id, "title"),
            protect(summary.body, summary.id, "body"),
            summary.sourceKind.name, summary.engine,
            summary.coverageNote?.let { protect(it, summary.id, "coverage") }))
    }

    suspend fun delete(id: String) = withContext(Dispatchers.IO) { dao.delete(id) }
    suspend fun deleteAll() = withContext(Dispatchers.IO) { dao.deleteAll() }

    private fun decode(row: SummaryEntity) = ConversationSummary(row.id, row.startedAt, row.endedAt,
        row.zoneId, unprotect(row.encryptedTitle, row.id, "title"), unprotect(row.encryptedBody, row.id, "body"),
        SummarySourceKind.valueOf(row.sourceKind), row.engine,
        row.encryptedCoverageNote?.let { unprotect(it, row.id, "coverage") })

    private fun unprotect(bytes: ByteArray, id: String, field: String): String {
        val clear = cipher.decrypt(bytes, aad(id, field))
        return try { clear.toString(Charsets.UTF_8) } finally { clear.fill(0) }
    }

    private fun protect(value: String, id: String, field: String): ByteArray {
        val bytes = value.toByteArray(Charsets.UTF_8)
        return try { cipher.encrypt(bytes, aad(id, field)) } finally { bytes.fill(0) }
    }
    private fun aad(id: String, field: String) = "summary-v1:${id.length}:$id:${field.length}:$field"
    override fun close() { database.close() }
}
