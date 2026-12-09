package org.localcaptions.diagnostics;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.media.*;
import android.os.Bundle;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.nio.*;
import java.time.Instant;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONObject;

/** Explicit, bounded diagnostic recording. Separate from the normal no-audio-storage app. */
public final class RecorderActivity extends Activity {
    private final AtomicBoolean cancelled = new AtomicBoolean(false);
    private volatile AudioRecord recorder;
    private TextView status;
    private boolean started;
    private int durationSeconds;
    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        durationSeconds=Math.max(30,Math.min(300,getIntent().getIntExtra("seconds",75)));
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout layout = new LinearLayout(this); layout.setOrientation(LinearLayout.VERTICAL); layout.setPadding(32,64,32,32);
        status = new TextView(this); status.setTextSize(25); status.setText("Диагностическая запись сериала\n\n"+durationSeconds+" секунд со встроенного микрофона.\n\nЗапись сохраняется локально только для сравнения моделей по вашему запросу.");
        layout.addView(status, new LinearLayout.LayoutParams(-1,0,1));
        Button stop = new Button(this); stop.setText("Остановить запись"); stop.setOnClickListener(v -> requestStop()); layout.addView(stop);
        setContentView(layout);
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) begin();
        else requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},7);
    }
    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(code,permissions,results);
        if(code==7 && results.length>0 && results[0]==PackageManager.PERMISSION_GRANTED) begin();
        else status.setText("Разрешение на микрофон не предоставлено. Записи нет.");
    }
    private void begin() {
        if(started) return; started=true; cancelled.set(false);
        new Thread(() -> {
            AudioRecord r=null;
            try {
                final int rate=16000, maximum=durationSeconds*rate;
                AudioManager audio=getSystemService(AudioManager.class);
                AudioDeviceInfo builtin=null;
                for(AudioDeviceInfo d:audio.getDevices(AudioManager.GET_DEVICES_INPUTS)) if(d.isSource()&&d.getType()==AudioDeviceInfo.TYPE_BUILTIN_MIC) {builtin=d;break;}
                if(builtin==null) throw new IOException("Встроенный микрофон недоступен");
                r=new AudioRecord.Builder().setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                    .setAudioFormat(new AudioFormat.Builder().setSampleRate(rate).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_IN_MONO).build())
                    .setBufferSizeInBytes(Math.max(32000,AudioRecord.getMinBufferSize(rate,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT)*4)).build();
                if(r.getState()!=AudioRecord.STATE_INITIALIZED || !r.setPreferredDevice(builtin)) throw new IOException("Не удалось выбрать микрофон телефона");
                recorder=r;
                long startedAt=System.currentTimeMillis();
                r.startRecording();
                if(r.getRecordingState()!=AudioRecord.RECORDSTATE_RECORDING) throw new IOException("Запись не запустилась");
                AudioDeviceInfo routed=r.getRoutedDevice();
                if(routed!=null && routed.getType()!=AudioDeviceInfo.TYPE_BUILTIN_MIC) throw new IOException("Android выбрал другой вход");
                ByteArrayOutputStream pcm=new ByteArrayOutputStream(maximum*2);
                short[] block=new short[1600]; int frames=0,lastSecond=-1,clipped=0; double square=0;
                while(!cancelled.get() && frames<maximum) {
                    int count=r.read(block,0,Math.min(block.length,maximum-frames),AudioRecord.READ_BLOCKING);
                    if(count<=0) {if(cancelled.get()) break;throw new IOException("Микрофон прерван");}
                    for(int i=0;i<count;i++) {int s=block[i];pcm.write(s&255);pcm.write((s>>>8)&255);square+=(s/32768.0)*(s/32768.0);if(Math.abs(s)>=32760)clipped++;}
                    frames+=count;
                    int seconds=frames/rate;
                    if(seconds!=lastSecond) {lastSecond=seconds;final int done=seconds;runOnUiThread(() -> status.setText("Записывается настоящий микрофон телефона\n\n"+done+" / "+durationSeconds+" секунд\n\nЗвук сохраняется локально для проверки GigaAM и определения собеседников."));}
                }
                r.stop();
                long endedAt=System.currentTimeMillis();
                if(frames==0) throw new IOException("Пустая запись");
                File folder=new File(getNoBackupFilesDir(),"diagnostics");if(!folder.isDirectory()&&!folder.mkdirs())throw new IOException("Нет места для записи");
                byte[] bytes=pcm.toByteArray();
                try(FileOutputStream out=new FileOutputStream(new File(folder,"television-"+durationSeconds+"s.wav"))) {
                    ByteBuffer h=ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
                    h.put(new byte[]{'R','I','F','F'}).putInt(36+bytes.length).put(new byte[]{'W','A','V','E','f','m','t',' '}).putInt(16).putShort((short)1).putShort((short)1).putInt(rate).putInt(rate*2).putShort((short)2).putShort((short)16).put(new byte[]{'d','a','t','a'}).putInt(bytes.length);
                    out.write(h.array());out.write(bytes);
                }
                JSONObject report=new JSONObject();report.put("startedAt",startedAt);report.put("endedAt",endedAt);report.put("startedAtUtc",Instant.ofEpochMilli(startedAt).toString());report.put("sampleRate",rate);report.put("frames",frames);report.put("seconds",frames/(double)rate);report.put("source","VOICE_RECOGNITION");report.put("builtinRequested",true);report.put("builtinRouteConfirmed",routed!=null&&routed.getType()==AudioDeviceInfo.TYPE_BUILTIN_MIC);report.put("rms",Math.sqrt(square/frames));report.put("clippingFraction",clipped/(double)frames);report.put("completed",frames==maximum);
                try(FileOutputStream out=new FileOutputStream(new File(folder,"television-"+durationSeconds+"s.json"))) {out.write(report.toString(2).getBytes(java.nio.charset.StandardCharsets.UTF_8));}
                java.util.Arrays.fill(bytes,(byte)0); java.util.Arrays.fill(block,(short)0);
                final int captured=frames/rate; runOnUiThread(() -> status.setText("Запись готова: "+captured+" секунд.\n\nФайл локальный, резервное копирование отключено.\n\nТеперь сравним модели на одном и том же звуке."));
            } catch(Exception failure) {runOnUiThread(() -> status.setText("Запись не завершена: "+failure.getClass().getSimpleName()));}
            finally {recorder=null;if(r!=null){try{r.stop();}catch(Exception ignored){}r.release();}}
        },"consented-microphone-diagnostic").start();
    }
    private void requestStop(){cancelled.set(true);AudioRecord r=recorder;if(r!=null)try{r.stop();}catch(Exception ignored){}}
    @Override protected void onStop(){super.onStop();requestStop();}
}
