package org.localcaptions.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.localcaptions.core.ConversationSummary
import org.localcaptions.core.SummarySourceKind
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

private val SummaryDateFormat = DateTimeFormatter.ofPattern("d MMMM uuuu", Locale.forLanguageTag("ru-RU"))
private val SummaryTimeFormat = DateTimeFormatter.ofPattern("HH:mm", Locale.forLanguageTag("ru-RU"))
private val SummaryDayTimeFormat = DateTimeFormatter.ofPattern("d MMMM uuuu HH:mm", Locale.forLanguageTag("ru-RU"))

private data class SummaryTiming(val date: String, val interval: String, val zone: String)

private fun summaryTiming(summary: ConversationSummary): SummaryTiming = runCatching {
    val zone = ZoneId.of(summary.zoneId)
    val start = Instant.ofEpochMilli(summary.startedAt).atZone(zone)
    val end = Instant.ofEpochMilli(summary.endedAt).atZone(zone)
    val interval = if (start.toLocalDate() == end.toLocalDate())
        "${start.format(SummaryTimeFormat)} – ${end.format(SummaryTimeFormat)}"
    else "${start.format(SummaryDayTimeFormat)} – ${end.format(SummaryDayTimeFormat)}"
    val offset = if (start.offset == end.offset) "UTC${start.offset.id.replace("Z", "+00:00")}"
    else "UTC${start.offset.id} → UTC${end.offset.id}"
    SummaryTiming(start.format(SummaryDateFormat), interval, offset)
}.getOrElse { SummaryTiming("Дата недоступна", "Время недоступно", "") }

@Composable
internal fun HistoryScreen(state: AppUiState, actions: AppActions) {
    var selectedId by rememberSaveable { mutableStateOf<String?>(null) }
    var deletingId by rememberSaveable { mutableStateOf<String?>(null) }
    var clearing by rememberSaveable { mutableStateOf(false) }
    val selected = state.summaries.firstOrNull { it.id == selectedId }
    BackHandler(enabled = selected != null) { selectedId = null }

    if (selected != null) SummaryDetail(selected, onBack = { selectedId = null }, onDelete = { deletingId = selected.id })
    else LazyColumn(Modifier.fillMaxSize().testTag("summary-history"), contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("История разговоров", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                Text("Здесь хранятся только краткие итоги на этом телефоне. Полная стенограмма и звук не сохраняются.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                ToggleRow("Сохранять новые итоги", state.preferences.saveSummaries, actions.onSaveSummaries,
                    "Итог создаётся после завершения разговора. Изменение настройки не удаляет прежние итоги.")
                if (state.summaries.isNotEmpty()) OutlinedButton(onClick = { clearing = true }, modifier = Modifier.fillMaxWidth()) { Text("Очистить историю") }
            }
        }
        if (state.savingSummary) item {
            Card {
                Row(Modifier.fillMaxWidth().padding(16.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    CircularProgressIndicator(Modifier.size(24.dp))
                    Text("Готовим итог завершённого разговора…", modifier = Modifier.weight(1f).semantics { liveRegion = LiveRegionMode.Polite })
                }
            }
        }
        if (state.summaries.isEmpty() && !state.savingSummary) item {
            Card {
                Column(Modifier.fillMaxWidth().padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text(if (state.preferences.saveSummaries) "Итогов пока нет" else "Сохранение итогов выключено", style = MaterialTheme.typography.titleLarge)
                    Text(if (state.preferences.saveSummaries) "После завершения разговора здесь появится его краткий итог с датой и временем."
                        else "Новые разговоры не попадут в историю. Чтобы сохранять краткие итоги, включите переключатель выше.")
                }
            }
        }
        items(state.summaries.sortedByDescending { it.startedAt }, key = { it.id }) { summary ->
            val timing = summaryTiming(summary)
            Card(Modifier.fillMaxWidth().testTag("summary-card-${summary.id}")) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(timing.date, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                    Text(timing.interval, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text(summary.title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                    Text(summary.sourceKind.label, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                    Text(summary.body, maxLines = 3, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.bodyMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = { selectedId = summary.id }, modifier = Modifier.weight(1f).testTag("summary-open-${summary.id}")
                            .semantics { contentDescription = "Открыть итог: ${summary.title}, ${timing.date}, ${timing.interval}" }) { Text("Открыть итог") }
                        TextButton(onClick = { deletingId = summary.id }, modifier = Modifier.weight(1f).testTag("summary-delete-${summary.id}")
                            .semantics { contentDescription = "Удалить итог: ${summary.title}, ${timing.date}, ${timing.interval}" }) { Text("Удалить") }
                    }
                }
            }
        }
    }

    deletingId?.let { id ->
        val target = state.summaries.firstOrNull { it.id == id }
        if (target != null) AlertDialog(onDismissRequest = { deletingId = null }, title = { Text("Удалить итог?") },
            text = {
                val timing = summaryTiming(target)
                Text("${target.title}\n${timing.date}, ${timing.interval}\n\nИтог будет удалён с этого телефона. Восстановить его не получится.",
                    modifier = Modifier.heightIn(max = 260.dp).verticalScroll(rememberScrollState()))
            }, confirmButton = { TextButton(onClick = {
                actions.onDeleteSummary(id)
                deletingId = null
                if (selectedId == id) selectedId = null
            }) { Text("Удалить", color = MaterialTheme.colorScheme.error) } },
            dismissButton = { TextButton(onClick = { deletingId = null }) { Text("Отмена") } })
    }
    if (clearing) AlertDialog(onDismissRequest = { clearing = false }, title = { Text("Удалить все итоги?") },
        text = { Text("Все сохранённые итоги разговоров будут удалены с этого телефона. Восстановить их не получится. Настройка сохранения новых итогов останется прежней.") },
        confirmButton = { TextButton(onClick = { clearing = false; selectedId = null; actions.onDeleteAllSummaries() }) { Text("Удалить все", color = MaterialTheme.colorScheme.error) } },
        dismissButton = { TextButton(onClick = { clearing = false }) { Text("Отмена") } })
}

@Composable
private fun SummaryDetail(summary: ConversationSummary, onBack: () -> Unit, onDelete: () -> Unit) {
    val timing = summaryTiming(summary)
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp).testTag("summary-detail"),
        verticalArrangement = Arrangement.spacedBy(14.dp)) {
        TextButton(onClick = onBack) { Text("← К истории") }
        Text(timing.date, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
        Text(timing.interval, style = MaterialTheme.typography.titleMedium)
        if (timing.zone.isNotBlank()) Text("Время разговора · ${timing.zone}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(summary.title, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
        Text(summary.sourceKind.label, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
        Text(when (summary.sourceKind) {
            SummarySourceKind.EXTRACTIVE -> "Автоматически выбраны важные реплики без перефразирования. Это выдержки из распознанной речи."
            SummarySourceKind.LOCAL_LLM -> "Краткий итог составлен языковой моделью на этом телефоне."
        }, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        summary.coverageNote?.takeIf { it.isNotBlank() }?.let { note ->
            Surface(color = MaterialTheme.colorScheme.secondaryContainer, shape = MaterialTheme.shapes.medium) {
                Text(note, Modifier.fillMaxWidth().padding(12.dp), style = MaterialTheme.typography.bodyMedium)
            }
        }
        HorizontalDivider()
        Text(summary.body, style = MaterialTheme.typography.bodyLarge)
        Spacer(Modifier.height(8.dp))
        OutlinedButton(onClick = onDelete, modifier = Modifier.fillMaxWidth()) { Text("Удалить итог") }
        Spacer(Modifier.height(12.dp))
    }
}
