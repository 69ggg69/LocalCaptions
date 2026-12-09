package org.localcaptions.ui

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.view.WindowInsets
import android.view.WindowInsetsController
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import org.localcaptions.core.Contact
import org.localcaptions.core.ContactType
import org.localcaptions.core.SpeakerMode

private tailrec fun Context.readerActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.readerActivity()
    else -> null
}

@Composable
internal fun ReaderImmersion(enabled: Boolean) {
    val window = LocalContext.current.readerActivity()?.window
    DisposableEffect(window, enabled) {
        val controller = window?.insetsController
        val previousBehavior = controller?.systemBarsBehavior
        if (enabled) {
            controller?.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            controller?.hide(WindowInsets.Type.systemBars())
        } else controller?.show(WindowInsets.Type.systemBars())
        onDispose {
            controller?.show(WindowInsets.Type.systemBars())
            previousBehavior?.let { controller?.systemBarsBehavior = it }
        }
    }
}

/** Reader has no persistent chrome. Panels are siblings of the list, so they cannot cover its text. */
@Composable
internal fun CaptionReader(
    state: AppUiState, actions: AppActions, speaker: UiCaption?, onSpeaker: (UiCaption) -> Unit,
    onCloseSpeaker: () -> Unit, onCreateContact: (UiCaption) -> Unit,
    onSettings: () -> Unit, onContacts: () -> Unit, onHistory: () -> Unit, onMicrophone: () -> Unit,
) {
    val list = rememberLazyListState()
    val scope = rememberCoroutineScope()
    var controls by rememberSaveable { mutableStateOf(false) }
    var followTail by rememberSaveable { mutableStateOf(true) }
    val dragging by list.interactionSource.collectIsDraggedAsState()
    val openControls = { onCloseSpeaker(); controls = true }
    val accessibilityActions = listOf(CustomAccessibilityAction("Открыть управление разговором") { openControls(); true })

    BackHandler {
        when {
            speaker != null -> onCloseSpeaker()
            controls -> controls = false
            else -> controls = true
        }
    }
    LaunchedEffect(dragging) { if (dragging) followTail = false }
    LaunchedEffect(list) {
        snapshotFlow { list.isScrollInProgress to list.canScrollForward }.collectLatest { (scrolling, more) ->
            if (!scrolling && !more) followTail = true
        }
    }
    LaunchedEffect(state.captions.size, state.captions.lastOrNull()?.text, followTail, controls, speaker?.speakerId) {
        if (followTail && state.captions.isNotEmpty()) list.scrollToItem(state.captions.size)
    }

    BoxWithConstraints(Modifier.fillMaxSize().imePadding().testTag("caption-reader").semantics {
        contentDescription = "Лента субтитров"
        customActions = accessibilityActions
    }) {
        val panelHeight = maxHeight * .45f
        Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f).fillMaxWidth().pointerInput(Unit) {
            // Tap detection is cancelled by a scroll; a consumed speaker-button tap never opens this menu.
            detectTapGestures(onTap = { openControls() })
        }) {
            LazyColumn(state = list, modifier = Modifier.fillMaxSize().testTag("reader-transcript"),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)) {
                items(state.captions, key = { it.id }) { caption ->
                    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Box(Modifier.size(10.dp).background(Color(caption.color), CircleShape))
                            TextButton(onClick = { controls = false; onSpeaker(caption) }, enabled = caption.speakerId != null && !caption.speakerChange,
                                contentPadding = PaddingValues(vertical = 8.dp), modifier = Modifier.fillMaxWidth()) {
                                Text(if (caption.overlap) "Говорят одновременно" else if (caption.speakerChange) caption.speakerName else if (caption.uncertain) "Голос не определён" else caption.speakerName,
                                    Modifier.fillMaxWidth(), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                            }
                        }
                        Text(caption.text, fontSize = state.preferences.textSizeSp.sp,
                            lineHeight = (state.preferences.textSizeSp * 1.35f).sp,
                            modifier = Modifier.fillMaxWidth().testTag("reader-text-${caption.id}").semantics { customActions = accessibilityActions })
                    }
                }
                item(key = "reader-tail") { Spacer(Modifier.height(4.dp)) }
            }
        }
        when {
            speaker != null -> ReaderSpeakerPanel(speaker, state.contacts, actions, Modifier.heightIn(max = panelHeight),
                onCloseSpeaker, onCreate = { onCreateContact(speaker) })
            controls -> ReaderControlsPanel(state, actions, Modifier.heightIn(max = panelHeight),
                onClose = { controls = false }, onSettings = onSettings, onContacts = onContacts, onHistory = onHistory, onMicrophone = onMicrophone,
                followTail = followTail, onLatest = { followTail = true; scope.launch { list.scrollToItem(state.captions.size) }; controls = false })
        }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ReaderControlsPanel(
    state: AppUiState, actions: AppActions, modifier: Modifier, onClose: () -> Unit,
    onSettings: () -> Unit, onContacts: () -> Unit, onHistory: () -> Unit, onMicrophone: () -> Unit,
    followTail: Boolean, onLatest: () -> Unit,
) {
    Surface(modifier.fillMaxWidth().testTag("reader-controls-panel"), tonalElevation = 6.dp, shadowElevation = 6.dp) {
        Column {
            PanelHeading("Управление", onClose)
            Column(Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp).padding(bottom = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(state.status, style = MaterialTheme.typography.bodyMedium)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { if (state.paused) actions.onStart() else actions.onPause(); onClose() },
                        enabled = state.listening || !state.busy, modifier = Modifier.weight(1f).heightIn(min = 48.dp)) {
                        Text(if (state.paused) "Продолжить разговор" else "Приостановить")
                    }
                    OutlinedButton(onClick = actions.onStop, modifier = Modifier.weight(1f).heightIn(min = 48.dp)) { Text("Завершить разговор") }
                }
                if (!followTail) OutlinedButton(onClick = onLatest, modifier = Modifier.fillMaxWidth()) { Text("К новым репликам") }
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Текст ${state.preferences.textSizeSp}", Modifier.weight(1f))
                    OutlinedButton(onClick = { actions.onTextSize((state.preferences.textSizeSp - 2).coerceAtLeast(18)) }, enabled = state.preferences.textSizeSp > 18,
                        modifier = Modifier.semantics { contentDescription = "Уменьшить размер субтитров" }) { Text("A−") }
                    OutlinedButton(onClick = { actions.onTextSize((state.preferences.textSizeSp + 2).coerceAtMost(42)) }, enabled = state.preferences.textSizeSp < 42,
                        modifier = Modifier.semantics { contentDescription = "Увеличить размер субтитров" }) { Text("A+") }
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    listOf(SpeakerMode.LITE to "Знакомые голоса", SpeakerMode.FULL to "Все собеседники", SpeakerMode.TEXT_ONLY to "Только текст").forEach { (mode, title) ->
                        FilterChip(selected = state.preferences.speakerMode == mode, onClick = { actions.onMode(mode) }, label = { Text(title) },
                            enabled = !state.busy && (mode != SpeakerMode.FULL || state.fullModeAvailable), modifier = Modifier.heightIn(min = 48.dp))
                    }
                }
                ToggleRow("Скрывать речь исключённых контактов", state.preferences.hideExcluded, actions.onHideExcluded)
                if (state.canUndoBinding) OutlinedButton(onClick = actions.onUndoBinding, modifier = Modifier.fillMaxWidth()) { Text("Отменить последнее назначение имени") }
                OutlinedButton(onClick = onMicrophone, modifier = Modifier.fillMaxWidth()) { Text("Микрофон: ${state.actualInput}") }
                OutlinedButton(onClick = onSettings, modifier = Modifier.fillMaxWidth()) { Text("Настройки") }
                OutlinedButton(onClick = onHistory, modifier = Modifier.fillMaxWidth()) { Text("История") }
                OutlinedButton(onClick = onContacts, modifier = Modifier.fillMaxWidth()) { Text("Контакты") }
            }
        }
    }
}

@Composable
private fun PanelHeading(title: String, onClose: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(title, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        TextButton(onClick = onClose) { Text("К тексту") }
    }
}

@Composable
private fun ReaderSpeakerPanel(
    caption: UiCaption, contacts: List<Contact>, actions: AppActions, modifier: Modifier, onClose: () -> Unit, onCreate: () -> Unit,
) {
    var query by rememberSaveable(caption.speakerId) { mutableStateOf("") }
    var rememberContact by remember { mutableStateOf<Contact?>(null) }
    Surface(modifier.fillMaxWidth().testTag("reader-speaker-panel"), tonalElevation = 6.dp, shadowElevation = 6.dp) {
        Column {
            PanelHeading("Подписать голос", onClose)
            LazyColumn(Modifier.weight(1f, fill = false).fillMaxWidth(), contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)) {
                item {
                    Text("Имя изменится только в этом разговоре. Голосовой профиль сохраняется отдельно.", style = MaterialTheme.typography.bodySmall)
                    OutlinedTextField(query, { query = it }, label = { Text("Найти контакт") }, singleLine = true, modifier = Modifier.fillMaxWidth())
                }
                items(contacts.filter { it.name.contains(query, ignoreCase = true) }, key = { it.id }) { contact ->
                    TextButton(onClick = { caption.speakerId?.let { actions.onBindSpeaker(it, contact.id) }; onClose() }, modifier = Modifier.fillMaxWidth()) {
                        Column(Modifier.fillMaxWidth()) {
                            Text(contact.name, style = MaterialTheme.typography.titleMedium)
                            if (contact.type == ContactType.EXCLUDED) Text("Не показывать речь", style = MaterialTheme.typography.bodySmall)
                        }
                    }
                    if (!caption.overlap) TextButton(onClick = { rememberContact = contact }, modifier = Modifier.fillMaxWidth()) { Text("Дополнить образцы: ${contact.name}") }
                }
                item { OutlinedButton(onClick = onCreate, modifier = Modifier.fillMaxWidth()) { Text("Создать контакт и назначить имя") } }
                item { TextButton(onClick = { caption.speakerId?.let { actions.onBindSpeaker(it, null) }; onClose() }, modifier = Modifier.fillMaxWidth()) { Text("Снять привязку имени") } }
                if (contacts.isEmpty()) item { Text("Контактов пока нет", style = MaterialTheme.typography.bodyMedium) }
            }
        }
    }
    rememberContact?.let { contact ->
        AlertDialog(onDismissRequest = { rememberContact = null }, title = { Text("Дополнить профиль ${contact.name}?") },
            text = { Text("Подтверждаю согласие собеседника на сохранение голосового профиля. Подойдут только достаточные чистые фрагменты его речи; смешанная речь не сохраняется.") },
            confirmButton = { TextButton(onClick = { caption.speakerId?.let { actions.onRememberSpeaker(it, contact.id) }; rememberContact = null; onClose() }) { Text("Есть согласие · сохранить") } },
            dismissButton = { TextButton(onClick = { rememberContact = null }) { Text("Отмена") } })
    }
}
