package org.localcaptions.audio

import android.Manifest
import android.content.Context
import android.media.AudioManager
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.localcaptions.MainActivity
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/** Physical microphone/clock integration. No captured samples or speech ever leave memory. */
@RunWith(AndroidJUnit4::class)
class AudioCaptureDeviceTest {
    @Test fun builtinInputRecordsContinuousMonoWithoutChangingOutputMode() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val manager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val mode = manager.mode
        val output = manager.communicationDevice?.id
        val count = AtomicInteger()
        val done = CountDownLatch(1)
        val capture = AudioCapture(context)
        var next = 0L
        var failure: String? = null
        var route = ""
        capture.onRoute = { route = it }
        capture.onError = { failure = it }
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            try {
                if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
                    instrumentation.uiAutomation.serviceInfo = instrumentation.uiAutomation.serviceInfo.apply {
                        flags = flags or android.accessibilityservice.AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS
                    }
                    scenario.onActivity { it.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 910) }
                    val deadline = android.os.SystemClock.elapsedRealtime() + 8000
                    while (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != android.content.pm.PackageManager.PERMISSION_GRANTED &&
                        android.os.SystemClock.elapsedRealtime() < deadline) {
                        val root = instrumentation.uiAutomation.rootInActiveWindow
                        findForegroundAllow(root)?.performAction(android.view.accessibility.AccessibilityNodeInfo.ACTION_CLICK)
                        Thread.sleep(100)
                    }
                    assertEquals("Allow microphone in the normal Android permission dialog", android.content.pm.PackageManager.PERMISSION_GRANTED,
                        context.checkSelfPermission(Manifest.permission.RECORD_AUDIO))
                }
                scenario.onActivity {
                    capture.start("microphone-clock-test", capture.builtInId()) { chunk ->
                        if (chunk.startSample != next || chunk.sampleRate != 16000 || chunk.sessionId != "microphone-clock-test") failure = "Non-contiguous PCM clock"
                        next = chunk.startSample + chunk.pcm.size
                        // Do not preserve captured PCM, compute recognition or print it.
                        if (count.incrementAndGet() >= 10) done.countDown()
                    }
                }
                assertTrue("Microphone did not produce PCM", done.await(8, TimeUnit.SECONDS))
                assertNull(failure)
                assertTrue("Actual route not reported", route.isNotBlank())
                assertEquals(mode, manager.mode)
                assertEquals(output, manager.communicationDevice?.id)
                assertTrue(capture.inputs().any { it.id == capture.builtInId() })
                var stopRequestMs = Long.MAX_VALUE
                scenario.onActivity {
                    val began = android.os.SystemClock.elapsedRealtime()
                    capture.requestStop()
                    stopRequestMs = android.os.SystemClock.elapsedRealtime() - began
                }
                assertTrue("Foreground stop must not wait for the full reader-thread join: ${stopRequestMs}ms",
                    stopRequestMs < 1000)
                // Allow a callback that was already executing when requestStop was called to finish.
                Thread.sleep(200)
                val stoppedCount = count.get()
                Thread.sleep(500)
                assertEquals("PCM continued or restarted after the immediate stop request", stoppedCount, count.get())
                assertEquals("Stopping input must preserve output audio mode", mode, manager.mode)
                assertEquals(output, manager.communicationDevice?.id)
            } finally { capture.close() }
        }
    }
    private fun findForegroundAllow(node: android.view.accessibility.AccessibilityNodeInfo?): android.view.accessibility.AccessibilityNodeInfo? {
        if (node == null) return null
        if (node.viewIdResourceName?.endsWith("permission_allow_foreground_only_button") == true ||
            node.viewIdResourceName?.endsWith("permission_allow_one_time_button") == true) return node
        for (index in 0 until node.childCount) findForegroundAllow(node.getChild(index))?.let { return it }
        return null
    }
}
