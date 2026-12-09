package org.localcaptions.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.localcaptions.core.ThemeMode
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun SettingsScreen(state: AppUiState, actions: AppActions, onMicrophone: () -> Unit, onHistory: () -> Unit) {
    var installConsent by remember { mutableStateOf<UiModel?>(null) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) {
        Text("Удобно вам", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
        Text("Размер субтитров · ${state.preferences.textSizeSp}", style = MaterialTheme.typography.titleMedium)
        Slider(value = state.preferences.textSizeSp.toFloat(), onValueChange = { actions.onTextSize((it / 2f).roundToInt() * 2) },
            valueRange = 18f..42f, steps = 11, modifier = Modifier.semantics {
                contentDescription = "Размер текста субтитров"
                stateDescription = "${state.preferences.textSizeSp}"
            })
        Surface(color = MaterialTheme.colorScheme.surfaceContainer, shape = MaterialTheme.shapes.large) {
            Text("Хорошо вас слышу глазами", modifier = Modifier.fillMaxWidth().padding(16.dp),
                fontSize = state.preferences.textSizeSp.sp, lineHeight = (state.preferences.textSizeSp * 1.35f).sp)
        }
        Text("Тема", style = MaterialTheme.typography.titleMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            listOf(ThemeMode.SYSTEM to "Как в системе", ThemeMode.LIGHT to "Светлая", ThemeMode.DARK to "Тёмная").forEach { (theme, name) ->
                FilterChip(selected = state.preferences.theme == theme, onClick = { actions.onTheme(theme) }, label = { Text(name) }, modifier = Modifier.heightIn(min = 48.dp))
            }
        }
        ToggleRow("Не выключать экран во время разговора", state.preferences.keepScreenOn, actions.onKeepScreenOn)
        HorizontalDivider()
        Text("Голоса и микрофон", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        ToggleRow("Узнавать обычные контакты автоматически", state.preferences.automaticRecognition, actions.onAutomaticRecognition,
            "Исключённые голоса проверяются отдельно, пока включено скрытие их речи")
        ToggleRow("Скрывать речь исключённых контактов", state.preferences.hideExcluded, actions.onHideExcluded,
            "Неопределённая и смешанная речь остаётся доступной")
        OutlinedButton(onClick = onMicrophone, modifier = Modifier.fillMaxWidth(), contentPadding = PaddingValues(16.dp)) {
            Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Выбрать микрофон", style = MaterialTheme.typography.titleMedium)
                Text("Фактический вход: ${state.actualInput}")
            }
        }
        Text("Телефон использует аудиовход отдельно от слухового аппарата. Подключённый Bluetooth-приёмник без микрофонного входа не появится в списке.",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        HorizontalDivider()
        Text("Модели на телефоне", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Загрузите один раз с вашего согласия. После установки распознавание работает без интернета.", color = MaterialTheme.colorScheme.onSurfaceVariant)
        val asrModels = state.models.filter { it.selectableAsr }
        if (asrModels.isNotEmpty()) {
            Text("Распознавание текста", style = MaterialTheme.typography.titleMedium)
            Text("Модель распознавания меняется перед новым разговором. Режим определения голосов можно менять во время разговора.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            asrModels.forEach { model ->
                val canSelect = model.installed && !state.busy && !state.listening && !state.paused
                Row(Modifier.fillMaxWidth().clickable(enabled = canSelect) { actions.onAsrModel(model.id) },
                    verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    RadioButton(selected = state.preferences.asrModel == model.id, onClick = { actions.onAsrModel(model.id) },
                        enabled = canSelect, modifier = Modifier.semantics { contentDescription = model.name })
                    Column(Modifier.weight(1f)) {
                        Text(model.name)
                        if (!model.installed) Text("Сначала установите модель", style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }
        if (state.models.isEmpty()) Text("Каталог моделей недоступен. Перезапустите приложение или проверьте установку.")
        state.models.forEach { model ->
            Card {
                Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(model.name, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
                    Text(model.purpose, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                    Text(model.detail, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text(when {
                        model.downloading -> "Загрузка и проверка целостности…"
                        model.installed -> "Установлена · доступна офлайн"
                        model.downloadable -> "Не установлена"
                        else -> "Недоступна в этой сборке"
                    }, style = MaterialTheme.typography.labelLarge)
                    if (model.downloading) {
                        model.progress?.let { progress ->
                            LinearProgressIndicator(progress = { progress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
                            Text("${(progress.coerceIn(0f, 1f) * 100).roundToInt()}%", style = MaterialTheme.typography.labelMedium)
                        } ?: LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        OutlinedButton(onClick = { actions.onCancelInstall(model.id) }, modifier = Modifier.fillMaxWidth()) { Text("Отменить загрузку") }
                    } else if (!model.installed && model.downloadable) {
                        Button(onClick = { installConsent = model }, modifier = Modifier.fillMaxWidth()) { Text("Загрузить модель") }
                    }
                }
            }
        }
        HorizontalDivider()
        Text("История разговоров", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        ToggleRow("Сохранять краткие итоги после завершения", state.preferences.saveSummaries, actions.onSaveSummaries,
            "Только на этом телефоне. Итог может содержать выбранные реплики; полный текст разговора и звук не сохраняются.")
        OutlinedButton(onClick = onHistory, modifier = Modifier.fillMaxWidth()) { Text("Открыть историю итогов") }
        HorizontalDivider()
        Text("Приватность", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Без аккаунта и облачного распознавания. Полная стенограмма и звук не сохраняются после завершения. Если включены краткие итоги, их можно удалить в истории. Голосовые профили защищены локальным хранилищем; удалить их можно вместе с контактом.")
        Text("Диагностика", style = MaterialTheme.typography.titleMedium)
        Text(state.diagnosticSummary, style = MaterialTheme.typography.bodyMedium)
        Text("Только технические показатели: без текста разговора, аудио и голосовых векторов.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(12.dp))
    }
    installConsent?.let { model ->
        AlertDialog(onDismissRequest = { installConsent = null }, title = { Text("Загрузить ${model.name}?") },
            text = { Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(model.detail)
                Text("Понадобятся интернет и свободное место на телефоне. Дождитесь окончания загрузки и проверки целостности. Речь и контакты не передаются.")
            } },
            confirmButton = { TextButton(onClick = { installConsent = null; actions.onInstallModel(model.id) }) { Text("Загрузить") } },
            dismissButton = { TextButton(onClick = { installConsent = null }) { Text("Отмена") } })
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun MicrophoneSheet(state: AppUiState, actions: AppActions, onClose: () -> Unit) {
    ModalBottomSheet(onDismissRequest = onClose) {
        Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 20.dp).padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Микрофон для субтитров", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            Text("Фактически: ${state.actualInput}", style = MaterialTheme.typography.titleMedium)
            Text("Выбор запрашивает маршрут у Android. После начала записи проверяем реальный вход.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (state.inputs.isEmpty()) Text("Доступных входов пока нет. Дайте разрешение на микрофон при начале разговора и обновите список.")
            state.inputs.forEach { input ->
                Row(Modifier.fillMaxWidth().clickable(enabled = input.available) { actions.onInput(input.id); onClose() }.padding(vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    RadioButton(selected = state.preferences.preferredInputId == input.id,
                        onClick = { actions.onInput(input.id); onClose() }, enabled = input.available,
                        modifier = Modifier.semantics { contentDescription = input.name })
                    Column(Modifier.weight(1f)) {
                        Text(input.name, style = MaterialTheme.typography.titleMedium)
                        if (input.detail.isNotBlank()) Text(input.detail, style = MaterialTheme.typography.bodyMedium)
                        if (!input.available) Text("Вход сейчас недоступен", style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
            OutlinedButton(onClick = actions.onRefreshInputs, modifier = Modifier.fillMaxWidth()) { Text("Обновить список входов") }
            TextButton(onClick = onClose, modifier = Modifier.fillMaxWidth()) { Text("Готово") }
        }
    }
}
