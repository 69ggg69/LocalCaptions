package org.localcaptions

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.*
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.core.view.WindowCompat
import org.localcaptions.core.ThemeMode
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import org.localcaptions.ui.CaptionsApp

class MainActivity : ComponentActivity() {
    private val model: CaptionsViewModel by viewModels()
    private var pendingMicrophone: (() -> Unit)? = null
    private val request = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        val pending = pendingMicrophone; pendingMicrophone = null
        if (granted) pending?.invoke() else model.error("Без разрешения на микрофон субтитры не смогут услышать речь. Разрешение запрашивается только для записи.")
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val state by model.state.collectAsStateWithLifecycle()
            val dark = when (state.preferences.theme) {
                ThemeMode.SYSTEM -> isSystemInDarkTheme()
                ThemeMode.DARK -> true
                ThemeMode.LIGHT -> false
            }
            SideEffect {
                WindowCompat.getInsetsController(window, window.decorView).apply {
                    isAppearanceLightStatusBars = !dark
                    isAppearanceLightNavigationBars = !dark
                }
            }
            DisposableEffect(state.listening, state.enrollment?.recording, state.preferences.keepScreenOn) {
                if ((state.listening || state.enrollment?.recording == true) && state.preferences.keepScreenOn)
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            }
            CaptionsApp(state, model.actions { action ->
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) action()
                else { pendingMicrophone = action; request.launch(Manifest.permission.RECORD_AUDIO) }
            })
        }
    }
    override fun onResume() { super.onResume(); model.onForeground() }
    override fun onStop() { super.onStop(); if (!isChangingConfigurations) model.onBackground() }
}
