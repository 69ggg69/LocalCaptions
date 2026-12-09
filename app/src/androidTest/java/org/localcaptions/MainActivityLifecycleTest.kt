package org.localcaptions

import android.Manifest
import android.content.pm.PackageManager
import android.media.AudioManager
import android.os.SystemClock
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.core.SpeakerMode
import org.localcaptions.data.PreferenceRepository
import org.localcaptions.ui.AppActions

/** Real foreground lifecycle and microphone ownership. Never stores PCM, text, logs or screenshots. */
@RunWith(AndroidJUnit4::class)
class MainActivityLifecycleTest {
    @Test fun backgroundPausesCaptureAndForegroundRequiresExplicitResume() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        // Run AudioCaptureDeviceTest first: that test uses the normal Android permission dialog.
        // This lifecycle check does not grant recording permission through shell or hidden APIs.
        assumeTrue("Run after the normal microphone permission test and allow recording in Android",
            context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED)
        val manager = context.getSystemService(AudioManager::class.java)
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var model: CaptionsViewModel
            lateinit var actions: AppActions
            scenario.onActivity { activity ->
                model = ViewModelProvider(activity)[CaptionsViewModel::class.java]
                actions = model.actions { permitted -> permitted() }
            }
            await("Initial model preparation did not finish", timeoutMs = 90_000) { !model.state.value.busy }
            val originalMode = model.state.value.preferences.speakerMode
            val originalSummarySetting = model.state.value.preferences.saveSummaries
            try {
                scenario.onActivity { actions.onSaveSummaries(false) }
                await("Summary persistence did not turn off for the physical microphone test") {
                    !model.state.value.preferences.saveSummaries
                }
                scenario.onActivity { actions.onStop() }
                await("Previous session did not finish") {
                    !model.state.value.busy && !model.state.value.listening && !model.state.value.paused
                }
                scenario.onActivity { actions.onMode(SpeakerMode.TEXT_ONLY) }
                await("TEXT_ONLY preference was not applied") {
                    !model.state.value.busy && model.state.value.preferences.speakerMode == SpeakerMode.TEXT_ONLY
                }
                scenario.onActivity { actions.onStart() }
                await("Foreground recording did not start") { model.state.value.listening && !model.state.value.busy }
                await("AudioRecord did not become active") { manager.activeRecordingConfigurations.isNotEmpty() }

                scenario.moveToState(Lifecycle.State.CREATED)
                await("Background failed to pause and release the microphone") {
                    model.state.value.paused && !model.state.value.listening && manager.activeRecordingConfigurations.isEmpty()
                }
                scenario.moveToState(Lifecycle.State.RESUMED)
                scenario.onActivity { activity ->
                    assertSame("Foreground recreation replaced the retained conversation model", model,
                        ViewModelProvider(activity)[CaptionsViewModel::class.java])
                }
                Thread.sleep(500)
                assertTrue("Foreground must preserve the paused conversation", model.state.value.paused)
                assertFalse("Foreground must not start recording automatically", model.state.value.listening)
                assertTrue(manager.activeRecordingConfigurations.isEmpty())

                scenario.onActivity { actions.onStart() }
                await("Explicit resume did not restart capture") { model.state.value.listening && !model.state.value.paused }
                await("Resumed AudioRecord did not become active") { manager.activeRecordingConfigurations.isNotEmpty() }
                scenario.onActivity { actions.onPause() }
                await("Manual pause did not release capture") {
                    model.state.value.paused && !model.state.value.listening && manager.activeRecordingConfigurations.isEmpty()
                }
                assertNull("Intentional manual pause should not create an error", model.state.value.error)
                scenario.onActivity { actions.onStop() }
                await("Finish did not clear the paused session") {
                    !model.state.value.busy && !model.state.value.paused && !model.state.value.listening &&
                        model.state.value.captions.isEmpty() && manager.activeRecordingConfigurations.isEmpty()
                }
            } finally {
                scenario.moveToState(Lifecycle.State.RESUMED)
                scenario.onActivity { actions.onStop() }
                await("Microphone cleanup did not finish") { !model.state.value.busy && !model.state.value.listening }
                runBlocking { PreferenceRepository(context).update { it.copy(speakerMode = originalMode, saveSummaries = originalSummarySetting) } }
            }
        }
    }

    private fun await(message: String, timeoutMs: Long = 15_000, condition: () -> Boolean) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (!condition() && SystemClock.elapsedRealtime() < deadline) Thread.sleep(25)
        assertTrue(message, condition())
    }
}
