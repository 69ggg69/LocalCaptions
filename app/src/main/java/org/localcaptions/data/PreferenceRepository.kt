package org.localcaptions.data

import android.content.Context
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import org.localcaptions.core.AppPreferences
import org.localcaptions.core.SpeakerMode
import org.localcaptions.core.ThemeMode

private val Context.captionPreferences by preferencesDataStore("settings",
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() })

class PreferenceRepository(context: Context) {
    private val store = context.applicationContext.captionPreferences
    val preferences: Flow<AppPreferences> = store.data.catch { error ->
        if (error is IOException) emit(emptyPreferences()) else throw error
    }.map(::decode)

    suspend fun update(transform: (AppPreferences) -> AppPreferences) {
        store.edit { values ->
            val next = transform(decode(values))
            values[MODE] = next.speakerMode.name
            values[SIZE] = next.textSizeSp.coerceIn(18, 42)
            values[THEME] = next.theme.name
            values[HIDE] = next.hideExcluded
            values[AUTO] = next.automaticRecognition
            values[SCREEN] = next.keepScreenOn
            values[BUILT_IN] = next.preferBuiltInInput
            values[SUMMARIES] = next.saveSummaries
            values[ASR] = next.asrModel
            val inputId = next.preferredInputId
            if (inputId == null) values.remove(INPUT) else values[INPUT] = inputId
        }
    }

    private fun decode(p: Preferences) = AppPreferences(
        speakerMode = p[MODE]?.let { runCatching { SpeakerMode.valueOf(it) }.getOrNull() } ?: SpeakerMode.LITE,
        textSizeSp = (p[SIZE] ?: 26).coerceIn(18, 42),
        theme = p[THEME]?.let { runCatching { ThemeMode.valueOf(it) }.getOrNull() } ?: ThemeMode.SYSTEM,
        hideExcluded = p[HIDE] ?: true,
        automaticRecognition = p[AUTO] ?: true,
        keepScreenOn = p[SCREEN] ?: true,
        preferredInputId = p[INPUT],
        asrModel = p[ASR] ?: "t-one",
        preferBuiltInInput = p[BUILT_IN] ?: true,
        saveSummaries = p[SUMMARIES] ?: true,
    )

    private companion object {
        val MODE = stringPreferencesKey("speaker_mode")
        val SIZE = intPreferencesKey("text_size_sp")
        val THEME = stringPreferencesKey("theme")
        val HIDE = booleanPreferencesKey("hide_excluded")
        val AUTO = booleanPreferencesKey("automatic_recognition")
        val SCREEN = booleanPreferencesKey("keep_screen_on")
        val INPUT = intPreferencesKey("input_id")
        val ASR = stringPreferencesKey("asr_model")
        val BUILT_IN = booleanPreferencesKey("prefer_built_in_input")
        val SUMMARIES = booleanPreferencesKey("save_summaries")
    }
}
