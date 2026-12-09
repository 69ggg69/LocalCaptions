package org.localcaptions.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.Saver
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.activity.compose.BackHandler
import kotlinx.coroutines.flow.collectLatest
import org.localcaptions.core.Contact
import org.localcaptions.core.ContactType
import org.localcaptions.core.SpeakerMode
import org.localcaptions.core.ThemeMode

private val Teal = Color(0xFF176B61)
private val LightColors = lightColorScheme(
    primary = Teal, onPrimary = Color.White, primaryContainer = Color(0xFFCCEDE4),
    secondary = Color(0xFF4D635E), background = Color(0xFFF6F8F5), surface = Color(0xFFF6F8F5),
    surfaceContainer = Color(0xFFEDF1EC), surfaceContainerHigh = Color(0xFFE7ECE6),
)
private val DarkColors = darkColorScheme(
    primary = Color(0xFF8FD5C3), onPrimary = Color(0xFF00382F), primaryContainer = Color(0xFF155047),
    secondary = Color(0xFFB4CCC4), background = Color(0xFF111613), surface = Color(0xFF111613),
    surfaceContainer = Color(0xFF1C241F), surfaceContainerHigh = Color(0xFF27302A),
)

private val ContactSaver = Saver<Contact?, List<Any>>(
    save = { contact ->
        if (contact == null) listOf(false)
        else listOf(true, contact.id, contact.name, contact.color, contact.note.orEmpty(), contact.type.name,
            contact.isSelf, contact.createdAt, contact.updatedAt)
    },
    restore = { value ->
        if (value[0] == false) null else Contact(id = value[1] as String, name = value[2] as String,
            color = value[3] as Long, note = (value[4] as String).ifBlank { null },
            type = ContactType.valueOf(value[5] as String), isSelf = value[6] as Boolean,
            createdAt = value[7] as Long, updatedAt = value[8] as Long)
    },
)

@Composable
private fun hasCompactHeight(): Boolean =
    with(LocalDensity.current) { LocalWindowInfo.current.containerSize.height.toDp() < 480.dp }

@Composable
fun CaptionsApp(state: AppUiState, actions: AppActions) {
    val dark = when (state.preferences.theme) {
        ThemeMode.SYSTEM -> isSystemInDarkTheme()
        ThemeMode.LIGHT -> false
        ThemeMode.DARK -> true
    }
    MaterialTheme(colorScheme = if (dark) DarkColors else LightColors) {
        val compactHeight = hasCompactHeight()
        val largeText = LocalDensity.current.fontScale >= 1.5f
        val compactChrome = compactHeight || largeText
        var screen by rememberSaveable { mutableIntStateOf(0) }
        var editingContact by rememberSaveable(stateSaver = ContactSaver) { mutableStateOf<Contact?>(null) }
        var editVisible by rememberSaveable { mutableStateOf(false) }
        var bindingSpeaker by remember { mutableStateOf<UiCaption?>(null) }
        var microphoneVisible by rememberSaveable { mutableStateOf(false) }
        var enrollmentConsent by remember { mutableStateOf<Contact?>(null) }
        var pendingSpeaker by rememberSaveable { mutableStateOf<String?>(null) }
        val sessionActive = state.listening || state.paused
        val reading = sessionActive && screen == 0
        ReaderImmersion(reading && !editVisible && !microphoneVisible && state.enrollment == null)
        BackHandler(enabled = sessionActive && screen != 0) { screen = 0 }
        LaunchedEffect(sessionActive) { if (!sessionActive) bindingSpeaker = null }

        Surface(Modifier.fillMaxSize()) {
            if (reading) CaptionReader(state, actions,
                speaker = bindingSpeaker,
                onSpeaker = { bindingSpeaker = it }, onCloseSpeaker = { bindingSpeaker = null },
                onCreateContact = { caption ->
                    pendingSpeaker = caption.speakerId; bindingSpeaker = null; editingContact = null; editVisible = true
                },
                onSettings = { bindingSpeaker = null; screen = 2 }, onContacts = { bindingSpeaker = null; screen = 1 },
                onHistory = { bindingSpeaker = null; screen = 3 },
                onMicrophone = { actions.onRefreshInputs(); microphoneVisible = true })
            else Scaffold(
                topBar = {
                    Column(Modifier.statusBarsPadding().padding(horizontal = 20.dp, vertical = if (compactChrome) 6.dp else 12.dp)) {
                        if (sessionActive) TextButton(onClick = { screen = 0 }) { Text("← К чтению") }
                        else Text("Рядом", style = if (compactChrome) MaterialTheme.typography.titleLarge else MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                        if (!compactChrome && !sessionActive) Text("Живые субтитры · на вашем телефоне", style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                },
                bottomBar = {
                    if (sessionActive) { /* Settings return directly to the running reader. */ }
                    else if (compactChrome) Surface(tonalElevation = 3.dp) {
                        Row(Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            listOf("Разговор", "Контакты", "Настройки", "История").forEachIndexed { index, label ->
                                TextButton(onClick = { screen = index }, modifier = Modifier.weight(1f).heightIn(min = 48.dp)
                                    .semantics { selected = screen == index }) {
                                    Text(label, style = if (largeText) MaterialTheme.typography.labelMedium else MaterialTheme.typography.labelLarge,
                                        fontWeight = if (screen == index) FontWeight.Bold else FontWeight.Normal,
                                        color = if (screen == index) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
                                }
                            }
                        }
                    } else {
                        NavigationBar {
                            listOf("Разговор", "Контакты", "Настройки", "История").forEachIndexed { index, label ->
                                NavigationBarItem(selected = screen == index, onClick = { screen = index },
                                    icon = { Text(listOf("Аа", "Люди", "⋯", "Итоги")[index], fontWeight = FontWeight.Bold) },
                                    label = { Text(label) }, alwaysShowLabel = true)
                            }
                        }
                    }
                },
            ) { inset ->
                Column(Modifier.fillMaxSize().padding(inset)) {
                    state.error?.let { error ->
                        Surface(color = MaterialTheme.colorScheme.errorContainer) {
                            Column(Modifier.fillMaxWidth().heightIn(max = if (compactChrome) 100.dp else 200.dp).verticalScroll(rememberScrollState()).padding(16.dp)) {
                                Text(error, color = MaterialTheme.colorScheme.onErrorContainer,
                                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
                                TextButton(onClick = actions.onDismissError) { Text("Понятно") }
                            }
                        }
                    }
                    when (screen) {
                        0 -> ConversationScreen(state, actions, onModels = { screen = 2 },
                            onMicrophone = { actions.onRefreshInputs(); microphoneVisible = true },
                            onSpeaker = { bindingSpeaker = it },
                            onOwnVoice = { editingContact = Contact(name = "Мой голос", isSelf = true, type = ContactType.EXCLUDED); editVisible = true })
                        1 -> ContactsScreen(state, onAdd = { editingContact = null; editVisible = true },
                            onEdit = { editingContact = it; editVisible = true }, onEnroll = { enrollmentConsent = it })
                        2 -> SettingsScreen(state, actions, onMicrophone = { actions.onRefreshInputs(); microphoneVisible = true }, onHistory = { screen = 3 })
                        3 -> HistoryScreen(state, actions)
                    }
                }
            }
        }

        if (editVisible) ContactEditor(editingContact, onClose = { editVisible = false; pendingSpeaker = null },
            onSave = { contact ->
                actions.onSaveContact(contact)
                pendingSpeaker?.let { actions.onBindSpeaker(it, contact.id) }
                pendingSpeaker = null
                editVisible = false
            }, onDelete = { actions.onDeleteContact(it); editVisible = false },
            onEnroll = if (editingContact?.id in state.contacts.map { it.id }) {
                { contact -> editVisible = false; enrollmentConsent = contact }
            } else null,
            profileCount = state.profileCounts[editingContact?.id] ?: 0)

        bindingSpeaker?.takeIf { !reading }?.let { caption ->
            SpeakerSheet(caption, state.contacts, actions, onClose = { bindingSpeaker = null },
                onCreate = {
                    pendingSpeaker = caption.speakerId
                    bindingSpeaker = null
                    editingContact = null
                    editVisible = true
                })
        }
        if (microphoneVisible) MicrophoneSheet(state, actions) { microphoneVisible = false }
        enrollmentConsent?.let { contact ->
            ConsentDialog(contact, onDismiss = { enrollmentConsent = null }, onConfirm = {
                enrollmentConsent = null
                actions.onStartEnrollment(contact.id)
            })
        }
        state.enrollment?.let { EnrollmentDialog(it, state.contacts.firstOrNull { c -> c.id == it.contactId }, actions) }
        if (reading && state.error != null) AlertDialog(onDismissRequest = actions.onDismissError,
            title = { Text("Сообщение о разговоре") },
            text = { Text(state.error, modifier = Modifier.heightIn(max = 240.dp).verticalScroll(rememberScrollState())
                .semantics { liveRegion = LiveRegionMode.Assertive }) },
            confirmButton = { TextButton(onClick = actions.onDismissError) { Text("Понятно") } })
    }
}

@Composable
private fun ConversationScreen(
    state: AppUiState, actions: AppActions, onModels: () -> Unit, onMicrophone: () -> Unit,
    onSpeaker: (UiCaption) -> Unit, onOwnVoice: () -> Unit,
) {
    val list = rememberLazyListState()
    var followTail by rememberSaveable { mutableStateOf(true) }
    val userDragging by list.interactionSource.collectIsDraggedAsState()
    var toolsVisible by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(state.captions.isEmpty(), state.listening) {
        if (state.captions.isEmpty() && !state.listening) { list.scrollToItem(0); followTail = true }
    }
    LaunchedEffect(userDragging) { if (userDragging) followTail = false }
    LaunchedEffect(list) {
        snapshotFlow { list.isScrollInProgress to list.canScrollForward }.collectLatest { (scrolling, more) ->
            if (!scrolling && !more) followTail = true
        }
    }
    LaunchedEffect(state.captions.size, state.captions.lastOrNull()?.text, followTail) {
        if (followTail && state.captions.isNotEmpty()) list.scrollToItem(state.captions.size + 1)
    }
    Column(Modifier.fillMaxSize()) {
        ConversationToolbar(state, actions, onMicrophone, onControls = { toolsVisible = true })
        LazyColumn(state = list, modifier = Modifier.weight(1f).fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)) {
            item(key = "controls") {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    ToggleRow("Скрывать речь исключённых контактов", state.preferences.hideExcluded, actions.onHideExcluded,
                        if (state.preferences.speakerMode == SpeakerMode.TEXT_ONLY) "В режиме «Только текст» голоса не различаются: видна вся речь"
                        else "При неуверенном определении речь остаётся видимой")
                    if (state.canUndoBinding) OutlinedButton(onClick = actions.onUndoBinding, modifier = Modifier.fillMaxWidth()) { Text("Отменить последнее назначение имени") }
                    HorizontalDivider()
                    Text("РАЗГОВОР", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    if (state.captions.isEmpty()) {
                        Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
                            Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                                Text(if (state.listening) "Слушаю. Скажите что-нибудь…" else if (state.paused) "Разговор приостановлен" else "Понимать друг друга проще", style = MaterialTheme.typography.headlineSmall)
                                Text(if (state.paused) "Микрофон выключен. Нажмите «Продолжить разговор», когда будете готовы."
                                    else "Нажмите «Начать разговор». Здесь появится речь собеседников крупным текстом. Звук обрабатывается локально.")
                                if (state.contacts.none { it.isSelf }) TextButton(onClick = onOwnVoice) { Text("Настроить «Мой голос»") }
                            }
                        }
                    }
                }
            }
            items(state.captions, key = { it.id }) { caption -> CaptionCard(caption, state.preferences.textSizeSp, onSpeaker) }
            item(key = "ephemeral") {
                // Keep the tail beside actual words; a large-font footer can otherwise fill the viewport.
                Spacer(Modifier.height(4.dp))
            }
        }
        if (!followTail && state.captions.isNotEmpty()) TextButton(onClick = { followTail = true }, modifier = Modifier.fillMaxWidth()) { Text("↓ К новым репликам") }
        Text("Во время разговора — только текст. Коснитесь экрана, чтобы открыть управление.",
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
            style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
        Text(if (state.preferences.saveSummaries) "После завершения сохраним краткий итог на этом телефоне." else "Краткие итоги не сохраняются.",
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp), style = MaterialTheme.typography.bodySmall)
        if (state.savingSummary) Text("Готовим итог завершённого разговора…",
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp).semantics { liveRegion = LiveRegionMode.Polite },
            style = MaterialTheme.typography.bodySmall)
        Surface(tonalElevation = 2.dp) {
            Button(onClick = if (state.listening) actions.onStop else actions.onStart,
                enabled = !state.busy || state.listening,
                colors = if (state.listening) ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error) else ButtonDefaults.buttonColors(),
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp).heightIn(min = 60.dp),
                shape = RoundedCornerShape(18.dp), contentPadding = PaddingValues(16.dp)) {
                Text(if (state.listening) "■  Остановить разговор" else if (state.busy) "Подготовка…" else if (state.paused) "Продолжить разговор" else "Начать разговор",
                    style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            }
        }
        if (state.paused) TextButton(onClick = actions.onStop, enabled = !state.busy, modifier = Modifier.fillMaxWidth()) { Text("Завершить разговор") }
    }
    if (toolsVisible) ConversationTools(state, actions, onMicrophone = { toolsVisible = false; onMicrophone() },
        onModels = { toolsVisible = false; onModels() }, onClose = { toolsVisible = false })
}

private fun modeName(mode: SpeakerMode) = when (mode) {
    SpeakerMode.LITE -> "Знакомые голоса"
    SpeakerMode.FULL -> "Все собеседники"
    SpeakerMode.TEXT_ONLY -> "Только текст"
}

@Composable
private fun ConversationToolbar(state: AppUiState, actions: AppActions, onMicrophone: () -> Unit, onControls: () -> Unit) {
    val compact = hasCompactHeight()
    val largeText = LocalDensity.current.fontScale >= 1.5f
    val shortStatus = when {
        state.busy -> "Подготовка…"
        state.listening -> "● Запись"
        state.paused -> "Пауза"
        else -> "Готово"
    }
    val route = if (state.actualInput.startsWith("Маршрут определится") || state.actualInput.startsWith("Фактический вход определяется") ||
        state.actualInput.startsWith("Фактический вход пока")) "Вход пока не определён" else state.actualInput
    Surface(tonalElevation = 2.dp) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp)) {
            if (!compact) Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextButton(onClick = onMicrophone, modifier = Modifier.weight(1f), contentPadding = PaddingValues(vertical = 4.dp)) {
                    Column(Modifier.fillMaxWidth()) {
                        val status = if (largeText) shortStatus else state.status
                        Text(if (state.preferences.speakerMode == SpeakerMode.TEXT_ONLY) "Только текст · $status" else status,
                            style = MaterialTheme.typography.labelMedium, modifier = Modifier.semantics {
                                liveRegion = LiveRegionMode.Polite
                                contentDescription = state.status
                            })
                        Text(if (largeText) route else "Микрофон: $route", style = MaterialTheme.typography.bodyMedium)
                    }
                }
                FontSizeButtons(state, actions)
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (!compact) {
                    listOf(SpeakerMode.LITE to "Знакомые голоса", SpeakerMode.FULL to "Все собеседники").forEach { (mode, label) ->
                        FilterChip(selected = state.preferences.speakerMode == mode, onClick = { actions.onMode(mode) },
                            enabled = !state.busy && (mode != SpeakerMode.FULL || state.fullModeAvailable),
                            label = { Text(label) }, modifier = Modifier.weight(1f).heightIn(min = 48.dp))
                    }
                }
                OutlinedButton(onClick = onControls, modifier = (if (compact) Modifier.weight(.6f) else Modifier).heightIn(min = 48.dp)
                    .semantics { contentDescription = "Режим: ${modeName(state.preferences.speakerMode)}. Изменить настройки разговора" }, contentPadding = PaddingValues(8.dp)) {
                    Text(if (compact) when (state.preferences.speakerMode) {
                        SpeakerMode.LITE -> "Близкие"
                        SpeakerMode.FULL -> "Все"
                        SpeakerMode.TEXT_ONLY -> "Текст"
                    } else "Ещё", style = MaterialTheme.typography.labelLarge)
                }
                if (compact) TextButton(onClick = onMicrophone, modifier = Modifier.weight(1f), contentPadding = PaddingValues(4.dp)) {
                    Column {
                        Text(shortStatus, style = MaterialTheme.typography.labelSmall,
                            modifier = Modifier.semantics { contentDescription = state.status })
                        Text(route, style = MaterialTheme.typography.labelMedium)
                    }
                }
                if (compact) FontSizeButtons(state, actions)
            }
        }
    }
}

@Composable
private fun FontSizeButtons(state: AppUiState, actions: AppActions) {
    OutlinedButton(onClick = { actions.onTextSize((state.preferences.textSizeSp - 2).coerceAtLeast(18)) },
        enabled = state.preferences.textSizeSp > 18, contentPadding = PaddingValues(8.dp), modifier = Modifier.widthIn(min = 48.dp)
            .semantics { contentDescription = "Уменьшить размер субтитров" }) { Text("A−") }
    OutlinedButton(onClick = { actions.onTextSize((state.preferences.textSizeSp + 2).coerceAtMost(42)) },
        enabled = state.preferences.textSizeSp < 42, contentPadding = PaddingValues(8.dp), modifier = Modifier.widthIn(min = 48.dp)
            .semantics { contentDescription = "Увеличить размер субтитров" }) { Text("A+") }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ConversationTools(state: AppUiState, actions: AppActions, onMicrophone: () -> Unit, onModels: () -> Unit, onClose: () -> Unit) {
    ModalBottomSheet(onDismissRequest = onClose) {
        Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Управление разговором", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            Text(state.status)
            ModeSelector(state, actions)
            Text("Шум и одновременная речь ухудшают определение голосов. При сомнении речь остаётся видимой.")
            if (state.preferences.speakerMode == SpeakerMode.LITE && state.profileCounts.values.sum() == 0)
                Text("Для узнавания близких добавьте голосовые образцы в контактах.")
            if (state.preferences.speakerMode == SpeakerMode.LITE && !state.liteModeAvailable)
                Text("Модель узнавания голосов ещё не установлена. Без неё доступен текст.")
            OutlinedButton(onClick = onMicrophone, modifier = Modifier.fillMaxWidth()) { Text("Микрофон: ${state.actualInput}") }
            if (state.listening) SignalMeter(state.signalLevel)
            ToggleRow("Скрывать речь исключённых контактов", state.preferences.hideExcluded, actions.onHideExcluded,
                if (state.preferences.speakerMode == SpeakerMode.TEXT_ONLY) "В режиме «Только текст» видна вся речь" else "Неуверенные и смешанные реплики остаются видимыми")
            if (!state.fullModeAvailable) TextButton(onClick = onModels) { Text("Доступность моделей и режима «Все собеседники»") }
            TextButton(onClick = onClose, modifier = Modifier.fillMaxWidth()) { Text("Готово") }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ModeSelector(state: AppUiState, actions: AppActions) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        listOf(SpeakerMode.LITE to "Знакомые голоса", SpeakerMode.FULL to "Все собеседники", SpeakerMode.TEXT_ONLY to "Только текст").forEach { (mode, title) ->
            FilterChip(selected = state.preferences.speakerMode == mode, onClick = { actions.onMode(mode) }, label = { Text(title) },
                enabled = !state.busy && (mode != SpeakerMode.FULL || state.fullModeAvailable),
                modifier = Modifier.heightIn(min = 48.dp))
        }
    }
    Text(when (state.preferences.speakerMode) {
        SpeakerMode.LITE -> "Экономный режим · узнавание знакомых голосов"
        SpeakerMode.FULL -> "Максимум · различение знакомых и новых собеседников"
        SpeakerMode.TEXT_ONLY -> "Распознавание речи без определения собеседников"
    }, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun CaptionCard(caption: UiCaption, textSize: Int, onSpeaker: (UiCaption) -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.size(10.dp).background(Color(caption.color), CircleShape))
                TextButton(onClick = { onSpeaker(caption) }, enabled = caption.speakerId != null,
                    contentPadding = PaddingValues(horizontal = 0.dp), modifier = Modifier.weight(1f)) {
                    Text(caption.speakerName, modifier = Modifier.fillMaxWidth(), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                }
                if (caption.timeLabel.isNotBlank()) Text(caption.timeLabel, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (caption.overlap) Text("Говорят одновременно", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
            else if (caption.uncertain) Text("Голос определён неуверенно", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(caption.text, fontSize = textSize.sp, lineHeight = (textSize * 1.35f).sp,
                color = MaterialTheme.colorScheme.onSurface, modifier = Modifier.fillMaxWidth())
            if (!caption.isFinal) Text("Речь продолжается…", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
internal fun ToggleRow(title: String, checked: Boolean, onChange: (Boolean) -> Unit, detail: String? = null) {
    Row(Modifier.fillMaxWidth().clickable { onChange(!checked) }.padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            detail?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        Switch(checked = checked, onCheckedChange = onChange, modifier = Modifier.semantics { contentDescription = title })
    }
}

@Composable
internal fun SignalMeter(level: Float) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text("Уровень микрофона", style = MaterialTheme.typography.labelMedium)
        LinearProgressIndicator(progress = { level.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth().height(8.dp))
    }
}
