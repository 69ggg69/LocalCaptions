package org.localcaptions.ui

import org.localcaptions.core.AppPreferences
import org.localcaptions.core.Contact
import org.localcaptions.core.ConversationSummary
import org.localcaptions.core.SpeakerMode
import org.localcaptions.core.ThemeMode

data class UiCaption(
    val id: String,
    val speakerId: String? = null,
    val speakerName: String = "Голос не определён",
    val text: String,
    val isFinal: Boolean = true,
    val overlap: Boolean = false,
    val uncertain: Boolean = false,
    val timeLabel: String = "",
    val color: Long = 0xFF276A62,
    val speakerChange: Boolean = false,
)

data class UiAudioInput(
    val id: Int?,
    val name: String,
    val detail: String = "",
    val available: Boolean = true,
)

data class UiModel(
    val id: String,
    val name: String,
    val purpose: String,
    val detail: String,
    val installed: Boolean = false,
    val downloadable: Boolean = false,
    val downloading: Boolean = false,
    val progress: Float? = null,
    val selectableAsr: Boolean = false,
)

data class UiEnrollment(
    val contactId: String,
    val recording: Boolean = false,
    val elapsedSeconds: Int = 0,
    val usableSeconds: Int = 0,
    val signalLevel: Float = 0f,
    val qualityMessage: String = "Говорите естественно в тихом месте. Собираем 20–30 секунд чистой речи.",
    val canSave: Boolean = false,
    val busy: Boolean = false,
    val isProbe: Boolean = false,
)

data class AppUiState(
    val preferences: AppPreferences = AppPreferences(),
    val listening: Boolean = false,
    val busy: Boolean = false,
    val status: String = "Готово к разговору",
    val error: String? = null,
    val captions: List<UiCaption> = emptyList(),
    val contacts: List<Contact> = emptyList(),
    val profileCounts: Map<String, Int> = emptyMap(),
    val inputs: List<UiAudioInput> = emptyList(),
    val actualInput: String = "Маршрут определится после начала записи",
    val models: List<UiModel> = emptyList(),
    val enrollment: UiEnrollment? = null,
    val canUndoBinding: Boolean = false,
    val fullModeAvailable: Boolean = false,
    val liteModeAvailable: Boolean = false,
    val signalLevel: Float = 0f,
    val diagnosticSummary: String = "Технические метрики появятся во время разговора",
    val paused: Boolean = false,
    val summaries: List<ConversationSummary> = emptyList(),
    val savingSummary: Boolean = false,
)

/** All persistent changes and audio work belong to the host, never to composables. */
data class AppActions(
    val onStart: () -> Unit = {},
    val onStop: () -> Unit = {},
    val onMode: (SpeakerMode) -> Unit = {},
    val onTextSize: (Int) -> Unit = {},
    val onTheme: (ThemeMode) -> Unit = {},
    val onHideExcluded: (Boolean) -> Unit = {},
    val onAutomaticRecognition: (Boolean) -> Unit = {},
    val onKeepScreenOn: (Boolean) -> Unit = {},
    val onInput: (Int?) -> Unit = {},
    val onRefreshInputs: () -> Unit = {},
    val onAsrModel: (String) -> Unit = {},
    val onSaveContact: (Contact) -> Unit = {},
    val onDeleteContact: (String) -> Unit = {},
    val onStartEnrollment: (String) -> Unit = {},
    val onStopEnrollment: () -> Unit = {},
    val onSaveEnrollment: () -> Unit = {},
    val onCancelEnrollment: () -> Unit = {},
    val onTestVoice: (String) -> Unit = {},
    val onBindSpeaker: (String, String?) -> Unit = { _, _ -> },
    val onRememberSpeaker: (String, String) -> Unit = { _, _ -> },
    val onUndoBinding: () -> Unit = {},
    val onInstallModel: (String) -> Unit = {},
    val onCancelInstall: (String) -> Unit = {},
    val onDismissError: () -> Unit = {},
    val onPause: () -> Unit = {},
    val onSaveSummaries: (Boolean) -> Unit = {},
    val onDeleteSummary: (String) -> Unit = {},
    val onDeleteAllSummaries: () -> Unit = {},
)
