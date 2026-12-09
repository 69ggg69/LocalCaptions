package org.localcaptions.ui

import android.graphics.Bitmap
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.unit.Density
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.localcaptions.core.AppPreferences
import org.localcaptions.core.Contact
import org.localcaptions.core.ContactType
import org.localcaptions.core.ConversationSummary
import org.localcaptions.core.SpeakerMode
import org.localcaptions.core.ThemeMode
import java.time.Instant

/** Device tests target accessibility and consent boundaries, independently of ML assets. */
class CaptionsUiTest {
    @get:Rule val compose = createComposeRule()

    @Test fun largestTextAtDoubleSystemScaleRemainsScrollableAcrossThemes() {
        var state by mutableStateOf(AppUiState(listening = true, preferences = AppPreferences(textSizeSp = 42, theme = ThemeMode.LIGHT),
            captions = listOf(UiCaption(id = "one", speakerId = "speaker-one", text = "Встречаемся сегодня после обеда."))))
        compose.setContent {
            val density = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(density.density, 2f)) {
                CaptionsApp(state, AppActions(onTheme = { state = state.copy(preferences = state.preferences.copy(theme = it)) }))
            }
        }
        capturePublicFixture("large-font-light-before-caption-assert.png")
        compose.onNodeWithText("Встречаемся сегодня после обеда.").assertIsDisplayed()
        compose.onNodeWithTag("reader-text-one").performTouchInput { click(center) }
        compose.onNodeWithText("Настройки").performScrollTo().performClick()
        compose.onNodeWithText("Хорошо вас слышу глазами").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("Тёмная").performScrollTo().performClick()
        compose.runOnIdle { assertEquals(ThemeMode.DARK, state.preferences.theme) }
        compose.onNodeWithText("Хорошо вас слышу глазами").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("← К чтению").performClick()
        capturePublicFixture("large-font-dark-before-caption-assert.png")
        compose.onNodeWithText("Встречаемся сегодня после обеда.").assertIsDisplayed()
    }

    @Test fun excludedSpeechToggleCallsHost() {
        var hidden: Boolean? = null
        compose.setContent { CaptionsApp(AppUiState(), AppActions(onHideExcluded = { hidden = it })) }
        compose.onNodeWithContentDescription("Скрывать речь исключённых контактов").performScrollTo().performClick()
        compose.runOnIdle { assertEquals(false, hidden) }
    }

    @Test fun newSelfContactDefaultsToExcludedWithoutRecording() {
        var saved: Contact? = null
        var recordCalls = 0
        compose.setContent { CaptionsApp(AppUiState(), AppActions(onSaveContact = { saved = it }, onStartEnrollment = { recordCalls++ })) }
        compose.onNodeWithText("Контакты").performClick()
        compose.onNodeWithText("+ Добавить контакт").performClick()
        compose.onNodeWithText("Имя или обозначение").performTextInput("Анна")
        compose.onNodeWithContentDescription("Мой голос").performScrollTo().performClick()
        compose.onNodeWithContentDescription("Не показывать речь").assertIsOn()
        compose.onNodeWithText("Сохранить контакт").performClick()
        compose.runOnIdle {
            assertEquals("Анна", saved?.name)
            assertEquals(ContactType.EXCLUDED, saved?.type)
            assertTrue(saved?.isSelf == true)
            assertEquals(0, recordCalls)
        }
    }

    @Test fun enrollmentRequiresExplicitConsent() {
        val contact = Contact(name = "Ирина")
        var enrolled: String? = null
        compose.setContent { CaptionsApp(AppUiState(contacts = listOf(contact)), AppActions(onStartEnrollment = { enrolled = it })) }
        compose.onNodeWithText("Контакты").performClick()
        compose.onNodeWithText("Записать голос").performScrollTo().performClick()
        compose.onNodeWithText("Начать запись").assertIsNotEnabled()
        compose.runOnIdle { assertNull(enrolled) }
        compose.onNodeWithText("Собеседник согласен на создание и хранение голосового профиля").performScrollTo().performClick()
        compose.onNodeWithText("Начать запись").assertIsEnabled().performClick()
        compose.runOnIdle { assertEquals(contact.id, enrolled) }
    }

    @Test fun savingLowQualityEnrollmentIsDisabled() {
        compose.setContent {
            CaptionsApp(AppUiState(enrollment = UiEnrollment(contactId = "test", usableSeconds = 2, canSave = false)), AppActions())
        }
        compose.onNodeWithText("Сохранить голосовой профиль").performScrollTo().assertIsNotEnabled()
    }

    @Test fun aVoiceProbeCannotSaveOrModifyTheProfile() {
        compose.setContent {
            CaptionsApp(AppUiState(enrollment = UiEnrollment(contactId = "test", isProbe = true,
                elapsedSeconds = 6, qualityMessage = "Голос совпадает с профилем")), AppActions())
        }
        compose.onNodeWithText("Проверка голоса новой фразой").assertIsDisplayed()
        compose.onNodeWithText("Голос совпадает с профилем").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("Сохранить голосовой профиль").assertDoesNotExist()
        compose.onNodeWithText("Перезаписать образец").assertDoesNotExist()
        compose.onNodeWithText("Готово").performScrollTo().assertIsDisplayed()
    }

    @Test fun pausedConversationOffersSeparateResumeAndFinishActions() {
        var resumed = 0
        var finished = 0
        compose.setContent {
            CaptionsApp(AppUiState(paused = true, status = "Разговор приостановлен"),
                AppActions(onStart = { resumed++ }, onStop = { finished++ }))
        }
        compose.onNodeWithTag("caption-reader").performTouchInput { click(center) }
        compose.onNodeWithText("Продолжить разговор").performScrollTo().performClick()
        compose.runOnIdle { assertEquals(1, resumed); assertEquals(0, finished) }
        compose.onNodeWithTag("caption-reader").performTouchInput { click(center) }
        compose.onNodeWithText("Завершить разговор").performScrollTo().performClick()
        compose.runOnIdle { assertEquals(1, finished) }
    }

    @Test fun fullModeCanBeSelectedDirectlyFromTheMainScreen() {
        var selected: SpeakerMode? = null
        compose.setContent {
            CaptionsApp(AppUiState(fullModeAvailable = true), AppActions(onMode = { selected = it }))
        }
        compose.onNodeWithText("Знакомые голоса").assertIsDisplayed()
        compose.onNodeWithText("Все собеседники").assertIsDisplayed().performClick()
        compose.runOnIdle { assertEquals(SpeakerMode.FULL, selected) }
    }

    @Test fun readerHasOnlySpeakersAndTextUntilTheUserRequestsControls() {
        compose.setContent {
            CaptionsApp(AppUiState(listening = true, captions = listOf(
                UiCaption("one", "speaker-one", "Собеседник 1", "Спокойно читаем разговор.", isFinal = false, timeLabel = "12:34"))), AppActions())
        }
        compose.onNodeWithText("Спокойно читаем разговор.").assertIsDisplayed()
        compose.onNodeWithText("Собеседник 1").assertIsDisplayed()
        listOf("Рядом", "Настройки", "Контакты", "История", "A+", "Знакомые голоса", "Остановить разговор", "12:34", "Речь продолжается…", "К новым репликам").forEach {
            compose.onNodeWithText(it).assertDoesNotExist()
        }
        compose.onNodeWithTag("reader-text-one").performTouchInput { click(center) }
        compose.onNodeWithTag("reader-controls-panel").assertIsDisplayed()
        compose.onNodeWithText("К тексту").performClick()
        compose.onNodeWithTag("reader-controls-panel").assertDoesNotExist()
        compose.onNodeWithText("Спокойно читаем разговор.").assertIsDisplayed()
    }

    @Test fun sequentialSpeakerMetadataShowsAnUnsplitTextWithoutBindingOrContactNames() {
        val label = "Смена голоса: Собеседник 1, Собеседник 2"
        var bindingCalls = 0
        compose.setContent {
            CaptionsApp(AppUiState(listening = true, contacts = listOf(Contact(name = "Личное имя", type = ContactType.EXCLUDED)),
                captions = listOf(UiCaption(id = "change", text = "Как дела? Всё хорошо.", speakerName = label,
                    uncertain = true, speakerChange = true))), AppActions(onBindSpeaker = { _, _ -> bindingCalls++ }))
        }
        compose.onNodeWithText(label).assertIsDisplayed().assertIsNotEnabled()
        compose.onNodeWithText("Как дела? Всё хорошо.").assertIsDisplayed()
        compose.onNodeWithText("Голос не определён").assertDoesNotExist()
        compose.onNodeWithText("Личное имя").assertDoesNotExist()
        compose.onNodeWithText(label).performTouchInput { click(center) }
        compose.onNodeWithTag("reader-speaker-panel").assertDoesNotExist()
        compose.runOnIdle { assertEquals(0, bindingCalls) }
    }

    @Test fun uncertainSingleSpeakerStillHidesTheUnconfirmedContactName() {
        compose.setContent {
            CaptionsApp(AppUiState(listening = true, captions = listOf(
                UiCaption("uncertain", "slot-one", "Личное имя", "Неуверенная привязка остаётся видимой.", uncertain = true))), AppActions())
        }
        compose.onNodeWithText("Голос не определён").assertIsDisplayed()
        compose.onNodeWithText("Личное имя").assertDoesNotExist()
        compose.onNodeWithText("Неуверенная привязка остаётся видимой.").assertIsDisplayed()
    }

    @Test fun speakerPanelIsBoundedAndLiveTextKeepsUpdating() {
        var state by mutableStateOf(AppUiState(listening = true, contacts = List(12) { Contact(id = "contact-$it", name = "Контакт $it") },
            captions = listOf(UiCaption("one", "speaker-one", "Собеседник 1", "Первая реплика разговора."))))
        compose.setContent { CaptionsApp(state, AppActions()) }
        compose.onNodeWithText("Собеседник 1").performClick()
        compose.onNodeWithTag("reader-controls-panel").assertDoesNotExist()
        val reader = compose.onNodeWithTag("caption-reader").fetchSemanticsNode().boundsInRoot
        val panel = compose.onNodeWithTag("reader-speaker-panel").fetchSemanticsNode().boundsInRoot
        assertTrue("Speaker menu must leave at least half the reader visible", panel.height <= reader.height * .5f)
        compose.runOnIdle { state = state.copy(captions = listOf(state.captions.single().copy(text = "Новая реплика продолжает появляться."))) }
        compose.onNodeWithText("Новая реплика продолжает появляться.").assertIsDisplayed()
        capturePublicFixture("reader-speaker-panel-live-update.png")
        compose.onNodeWithText("К тексту").performClick()
        compose.onNodeWithTag("reader-speaker-panel").assertDoesNotExist()
    }

    @Test fun scrollingTheReaderDoesNotOpenControls() {
        compose.setContent {
            CaptionsApp(AppUiState(listening = true, captions = List(24) { UiCaption("line-$it", "speaker-one", "Собеседник 1", "Общедоступная тестовая реплика номер $it.") }), AppActions())
        }
        compose.onNodeWithTag("reader-transcript").performTouchInput { swipeDown() }
        compose.onNodeWithTag("reader-controls-panel").assertDoesNotExist()
        compose.onNodeWithTag("reader-speaker-panel").assertDoesNotExist()
    }

    @Test fun readerControlsAreAvailableThroughTalkBackCustomAction() {
        compose.setContent { CaptionsApp(AppUiState(listening = true), AppActions()) }
        val actions = compose.onNodeWithTag("caption-reader").fetchSemanticsNode().config[SemanticsActions.CustomActions]
        compose.runOnIdle {
            val action = actions.single { it.label == "Открыть управление разговором" }
            assertTrue(action.action())
        }
        compose.onNodeWithTag("reader-controls-panel").assertIsDisplayed()
    }

    @Test fun endingTheSessionRemainsAvailableWhileTheEngineIsBusy() {
        var ended = 0
        var paused = 0
        compose.setContent { CaptionsApp(AppUiState(listening = true, busy = true), AppActions(onStop = { ended++ }, onPause = { paused++ })) }
        compose.onNodeWithTag("caption-reader").performTouchInput { click(center) }
        compose.onNodeWithText("Приостановить").performScrollTo().assertIsEnabled().performClick()
        compose.runOnIdle { assertEquals(1, paused) }
        compose.onNodeWithTag("caption-reader").performTouchInput { click(center) }
        compose.onNodeWithText("Завершить разговор").performScrollTo().assertIsEnabled().performClick()
        compose.runOnIdle { assertEquals(1, ended) }
    }

    @Test fun historyShowsSavedLocalDatesAndRequiresConfirmationForDeletion() {
        val summary = summaryFixture("fixture")
        var deleted: String? = null
        compose.setContent { CaptionsApp(AppUiState(summaries = listOf(summary)), AppActions(onDeleteSummary = { deleted = it })) }
        compose.onNodeWithText("История").performClick()
        compose.onNodeWithText("8 декабря 2026").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("18:10 – 18:15").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("Ключевые реплики").performScrollTo().assertIsDisplayed()
        compose.onNodeWithTag("summary-open-fixture").performScrollTo().performClick()
        compose.onNodeWithTag("summary-detail").assertExists()
        compose.onNodeWithText("Удалить итог").performScrollTo().performClick()
        compose.runOnIdle { assertNull(deleted) }
        compose.onNodeWithText("Отмена").performClick()
        compose.runOnIdle { assertNull(deleted) }
        compose.onNodeWithText("Удалить итог").performScrollTo().performClick()
        compose.onNodeWithText("Удалить").performClick()
        compose.runOnIdle { assertEquals(summary.id, deleted) }
    }

    @Test fun clearingHistoryIsConfirmedAndSavingCanBeDisabledSeparately() {
        var clearCalls = 0
        var save: Boolean? = null
        compose.setContent {
            CaptionsApp(AppUiState(summaries = listOf(summaryFixture("fixture"))),
                AppActions(onDeleteAllSummaries = { clearCalls++ }, onSaveSummaries = { save = it }))
        }
        compose.onNodeWithText("История").performClick()
        compose.onNodeWithContentDescription("Сохранять новые итоги").performScrollTo().performClick()
        compose.runOnIdle { assertEquals(false, save); assertEquals(0, clearCalls) }
        compose.onNodeWithText("Очистить историю").performScrollTo().performClick()
        compose.onNodeWithText("Отмена").performClick()
        compose.runOnIdle { assertEquals(0, clearCalls) }
        compose.onNodeWithText("Очистить историю").performScrollTo().performClick()
        compose.onNodeWithText("Удалить все").performClick()
        compose.runOnIdle { assertEquals(1, clearCalls) }
    }

    @Test fun historyOpensOnDemandAndReturnsToTheContinuingReader() {
        var state by mutableStateOf(AppUiState(listening = true, summaries = listOf(summaryFixture("fixture")),
            captions = listOf(UiCaption("one", "speaker-one", "Собеседник 1", "Текущий разговор продолжается."))))
        compose.setContent { CaptionsApp(state, AppActions()) }
        compose.onNodeWithText("История").assertDoesNotExist()
        compose.onNodeWithTag("reader-text-one").performTouchInput { click(center) }
        compose.onNodeWithText("История").performScrollTo().performClick()
        compose.onNodeWithText("История разговоров").assertIsDisplayed()
        compose.runOnIdle { state = state.copy(captions = listOf(state.captions.single().copy(text = "Новые слова поступили во время просмотра истории."))) }
        compose.onNodeWithText("← К чтению").performClick()
        compose.onNodeWithText("Новые слова поступили во время просмотра истории.").assertIsDisplayed()
        compose.onNodeWithText("История").assertDoesNotExist()
    }

    private fun summaryFixture(id: String) = ConversationSummary(id = id,
        startedAt = Instant.parse("2026-12-08T15:10:00Z").toEpochMilli(),
        endedAt = Instant.parse("2026-12-08T15:15:00Z").toEpochMilli(), zoneId = "Europe/Moscow",
        title = "Встреча после обеда", body = "Договорились встретиться завтра после обеда.",
        coverageNote = "Итог включает только уверенно распознанные реплики.")

    /** These images contain only this test's public fixture, never a microphone or saved contacts. */
    private fun capturePublicFixture(name: String) {
        compose.waitForIdle()
        val bitmap = compose.onRoot().captureToImage().asAndroidBitmap()
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val folder = File(context.noBackupFilesDir, "test-screenshots").apply { check(isDirectory || mkdirs()) }
        File(folder, name).outputStream().use { output -> check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, output)) }
    }
}
