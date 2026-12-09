package org.localcaptions.audio

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.*
import android.os.Handler
import android.os.Looper
import org.localcaptions.core.AudioChunk
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

data class AudioInput(val id: Int?, val name: String, val detail: String)

/** Single microphone owner. Never changes communication mode, SCO or output routing. */
class AudioCapture(private val context: Context) : Closeable {
    private val manager = context.getSystemService(AudioManager::class.java)
    private val handler = Handler(Looper.getMainLooper())
    private var recorder: AudioRecord? = null
    private var thread: Thread? = null
    private val running = AtomicBoolean(false)
    private var preferredId: Int? = null
    var onDevices: () -> Unit = {}
    var onRoute: (String) -> Unit = {}
    var onLevel: (Float) -> Unit = {}
    var onError: (String) -> Unit = {}
    var onInterrupted: (String) -> Unit = {}
    private val deviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) { onDevices() }
        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) {
            onDevices()
            synchronized(this@AudioCapture) {
                if (removedDevices.any { it.id == preferredId } && running.get()) {
                    val fallback = inputsRaw().firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }
                    if (fallback == null) {
                        onInterrupted("Выбранный микрофон отключён; встроенный вход недоступен. Выберите доступный микрофон.")
                    } else {
                        val accepted = runCatching { recorder?.setPreferredDevice(fallback) == true }.getOrDefault(false)
                        preferredId = fallback.id
                        onError(if (accepted) "Выбранный микрофон отключён. Запрошен микрофон телефона; проверьте фактический вход."
                            else "Выбранный микрофон отключён. Android не подтвердил резервный вход; проверьте фактический микрофон.")
                    }
                }
            }
        }
    }
    private val routeListener = AudioRouting.OnRoutingChangedListener { routing ->
        val actual = runCatching { routing.routedDevice }.getOrNull()
        val requested = preferredId
        onRoute(if (actual == null) "Фактический вход пока неизвестен" else {
            val name = label(actual)
            if (requested != null && requested != actual.id) "$name · система выбрала другой вход" else name
        })
    }
    private val recordingCallback = object : AudioManager.AudioRecordingCallback() {
        override fun onRecordingConfigChanged(configs: MutableList<AudioRecordingConfiguration>) {
            val r = recorder ?: return
            val config = configs.firstOrNull { it.clientAudioSessionId == r.audioSessionId }
            if (config?.isClientSilenced == true) onInterrupted("Микрофон приостановлен Android: звонок или другое приложение. После освобождения нажмите «Продолжить разговор».")
        }
    }
    init { manager.registerAudioDeviceCallback(deviceCallback, handler) }
    private fun inputsRaw() = manager.getDevices(AudioManager.GET_DEVICES_INPUTS).filter { it.isSource }
    fun inputs(): List<AudioInput> = listOf(AudioInput(null, "Автоматически (системный)", "Выбор Android")) +
        inputsRaw().map { AudioInput(it.id, label(it), "Доступный аудиовход · ${it.productName}") }.distinctBy { it.id }
    fun builtInId(): Int? = inputsRaw().firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }?.id
    @Synchronized fun selectInput(id: Int?) {
        val device = if (id == null) null else inputsRaw().firstOrNull { it.id == id }
        if (id != null && device == null) { onError("Этот аудиовход недоступен"); return }
        preferredId = id
        recorder?.let { if (!it.setPreferredDevice(device)) onError("Android не принял выбор микрофона. Проверьте фактический вход.") }
    }
    fun start(sessionId: String, requestedInput: Int?, onChunk: (AudioChunk) -> Unit) = startAt(sessionId, requestedInput, 0, onChunk)
    @Synchronized fun startAt(sessionId: String, requestedInput: Int?, startSample: Long, onChunk: (AudioChunk) -> Unit) {
        check(!running.get()) { "Микрофон уже занят" }
        check(context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) { "Разрешите доступ к микрофону" }
        preferredId = requestedInput
        // 16 kHz is accepted by CAM++/Nemotron; Sherpa resamples to T-one's 8 kHz.
        val sampleRate = 16000
        val minBytes = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        check(minBytes > 0) { "Устройство не поддерживает запись 16 кГц" }
        val r = AudioRecord.Builder().setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
            .setAudioFormat(AudioFormat.Builder().setSampleRate(sampleRate).setChannelMask(AudioFormat.CHANNEL_IN_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
            .setBufferSizeInBytes(maxOf(minBytes * 4, sampleRate * 2)).build()
        try {
            check(r.state == AudioRecord.STATE_INITIALIZED) { "Не удалось открыть микрофон" }
            val device = requestedInput?.let { id -> inputsRaw().firstOrNull { it.id == id } }
            if (requestedInput != null && device == null) error("Выбранный микрофон недоступен")
            if (!r.setPreferredDevice(device)) onError("Предпочтительный вход не принят Android")
            r.addOnRoutingChangedListener(routeListener, handler)
            r.registerAudioRecordingCallback(context.mainExecutor, recordingCallback)
            r.startRecording()
            check(r.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Микрофон занят другим приложением" }
            recorder = r
            running.set(true)
            val actual = r.routedDevice
            onRoute(if (actual == null) "Фактический вход определяется…" else if (requestedInput != null && actual.id != requestedInput)
                "${label(actual)} · система выбрала другой вход" else label(actual))
            thread = Thread({
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_AUDIO)
                val data = ShortArray(1600)
                var sample = startSample
                var previousLevelTime = 0L
                try {
                    while (running.get()) {
                        val count = r.read(data, 0, data.size, AudioRecord.READ_BLOCKING)
                        if (!running.get()) break
                        check(count > 0) { "Захват микрофона прерван ($count)" }
                        val pcm = FloatArray(count) { data[it] / 32768f }
                        val chunk = AudioChunk(sessionId, sample, sampleRate, pcm)
                        sample += count
                        onChunk(chunk) // MUST be non-blocking; caller uses bounded trySend.
                        val now = android.os.SystemClock.elapsedRealtime()
                        if (now - previousLevelTime >= 200) {
                            val rms = sqrt(pcm.sumOf { (it * it).toDouble() } / count).toFloat()
                            onLevel((rms * 8).coerceIn(0f, 1f))
                            previousLevelTime = now
                        }
                    }
                } catch (_: SecurityException) {
                    if (running.compareAndSet(true, false)) onInterrupted("Доступ к микрофону отозван. Разрешите запись и продолжите разговор.")
                } catch (_: Exception) {
                    if (running.compareAndSet(true, false)) onInterrupted("Запись прервана. Проверьте микрофон и продолжите разговор.")
                }
                finally { running.set(false) }
            }, "captions-audio").also { it.start() }
        } catch (e: Exception) { r.release(); throw e }
    }
    /** Stops recording immediately, without waiting for a model worker or joining the reader. */
    @Synchronized fun requestStop() {
        running.set(false)
        runCatching { recorder?.stop() }
    }
    @Synchronized fun stop() {
        running.set(false)
        val r = recorder
        runCatching { r?.stop() }
        thread?.join(1500)
        thread = null
        if (r != null) {
            runCatching { r.removeOnRoutingChangedListener(routeListener) }
            runCatching { r.unregisterAudioRecordingCallback(recordingCallback) }
            r.release()
        }
        recorder = null
        onLevel(0f)
    }
    override fun close() { stop(); manager.unregisterAudioDeviceCallback(deviceCallback) }
    private fun label(device: AudioDeviceInfo) = when (device.type) {
        AudioDeviceInfo.TYPE_BUILTIN_MIC -> "Микрофон телефона"
        AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_BLE_HEADSET -> "Bluetooth: ${device.productName}"
        AudioDeviceInfo.TYPE_USB_DEVICE, AudioDeviceInfo.TYPE_USB_HEADSET -> "USB: ${device.productName}"
        AudioDeviceInfo.TYPE_WIRED_HEADSET -> "Проводной микрофон: ${device.productName}"
        else -> device.productName.toString().ifBlank { "Аудиовход ${device.id}" }
    }
}
