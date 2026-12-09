package org.localcaptions.data

import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.RoomDatabase
import androidx.room.Upsert
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import kotlinx.coroutines.flow.Flow

@Entity(tableName = "contacts")
internal data class ContactEntity(
    @PrimaryKey val id: String,
    val encryptedName: ByteArray,
    val encryptedNote: ByteArray?,
    val color: Long,
    val type: String,
    val isSelf: Boolean,
    val createdAt: Long,
    val updatedAt: Long,
)

@Entity(tableName = "voice_profiles", foreignKeys = [ForeignKey(
    entity = ContactEntity::class, parentColumns = ["id"], childColumns = ["contactId"], onDelete = ForeignKey.CASCADE
)], indices = [Index("contactId")])
internal data class ProfileEntity(
    @PrimaryKey val id: String,
    val contactId: String,
    val modelId: String,
    val modelVersion: String,
    val encryptedEmbedding: ByteArray,
    val cleanSpeechMs: Long,
    val clippingFraction: Float,
    val overlap: Boolean,
    val accepted: Boolean,
    val createdAt: Long,
)

@Dao
internal interface ContactDao {
    @Query("SELECT * FROM contacts ORDER BY createdAt") fun observeContacts(): Flow<List<ContactEntity>>
    @Query("SELECT * FROM voice_profiles ORDER BY createdAt") fun observeProfiles(): Flow<List<ProfileEntity>>
    @Query("SELECT * FROM voice_profiles WHERE contactId = :contactId ORDER BY createdAt")
    suspend fun profiles(contactId: String): List<ProfileEntity>
    @Query("SELECT * FROM voice_profiles ORDER BY createdAt") suspend fun allProfiles(): List<ProfileEntity>
    @Upsert suspend fun upsertContact(contact: ContactEntity)
    @Insert(onConflict = OnConflictStrategy.ABORT) suspend fun insertProfile(profile: ProfileEntity)
    @Query("DELETE FROM contacts WHERE id = :contactId") suspend fun deleteContact(contactId: String)
    @Query("DELETE FROM voice_profiles WHERE id = :profileId") suspend fun deleteProfile(profileId: String)
}

@Entity(tableName = "conversation_summaries", indices = [Index("endedAt")])
internal data class SummaryEntity(
    @PrimaryKey val id: String,
    val startedAt: Long,
    val endedAt: Long,
    val zoneId: String,
    val encryptedTitle: ByteArray,
    val encryptedBody: ByteArray,
    val sourceKind: String,
    val engine: String,
    val encryptedCoverageNote: ByteArray?,
)

@Dao
internal interface SummaryDao {
    @Query("SELECT * FROM conversation_summaries ORDER BY endedAt DESC, startedAt DESC, id DESC")
    fun observeSummaries(): Flow<List<SummaryEntity>>
    @Query("SELECT * FROM conversation_summaries ORDER BY endedAt DESC, startedAt DESC, id DESC LIMIT 1")
    fun observeLatest(): Flow<SummaryEntity?>
    @Upsert suspend fun upsert(summary: SummaryEntity)
    @Query("DELETE FROM conversation_summaries WHERE id = :id") suspend fun delete(id: String)
    @Query("DELETE FROM conversation_summaries") suspend fun deleteAll()
}

internal val MIGRATION_1_2 = object : Migration(1, 2) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("""CREATE TABLE IF NOT EXISTS `conversation_summaries` (
            `id` TEXT NOT NULL, `startedAt` INTEGER NOT NULL, `endedAt` INTEGER NOT NULL,
            `zoneId` TEXT NOT NULL, `encryptedTitle` BLOB NOT NULL, `encryptedBody` BLOB NOT NULL,
            `sourceKind` TEXT NOT NULL, `engine` TEXT NOT NULL, `encryptedCoverageNote` BLOB,
            PRIMARY KEY(`id`))""")
        db.execSQL("CREATE INDEX IF NOT EXISTS `index_conversation_summaries_endedAt` ON `conversation_summaries` (`endedAt`)")
    }
}

@Database(entities = [ContactEntity::class, ProfileEntity::class, SummaryEntity::class], version = 2, exportSchema = true)
internal abstract class ContactDatabase : RoomDatabase() {
    abstract fun contacts(): ContactDao
    abstract fun summaries(): SummaryDao
}
