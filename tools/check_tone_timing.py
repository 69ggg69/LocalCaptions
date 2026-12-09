#!/usr/bin/env python3
"""Verify reconstructed Kotlin-JNI-omitted start_time against real native Sherpa results across endpoints."""
import json
from pathlib import Path
import wave
import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "app/src/main/assets/models/tone"
with wave.open(str(MODELS / "0.wav")) as wav:
    rate = wav.getframerate()
    pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32) / 32768
recognizer = sherpa_onnx.OnlineRecognizer.from_t_one_ctc(
    tokens=str(MODELS / "tokens.txt"), model=str(MODELS / "model.onnx"), sample_rate=8000,
    num_threads=2, enable_endpoint_detection=True, rule2_min_trailing_silence=.9)
stream = recognizer.create_stream()
stream.accept_waveform(8000, np.zeros(2400, dtype=np.float32))
decoded_frames = 0
segment_anchor_frames = 0
segments = []

def check():
    native = json.loads(recognizer.get_result_as_json_string(stream))
    reconstructed = segment_anchor_frames * .3
    assert abs(native["start_time"] - reconstructed) < .001, (native["start_time"], reconstructed)
    stamps = native["timestamps"]
    assert len(stamps) == len(native["tokens"])
    assert all(x <= y for x, y in zip(stamps, stamps[1:]))
    assert all(abs(t / .03 - round(t / .03)) < .001 for t in stamps)
    return {"anchorSeconds": native["start_time"], "tokenCount": len(stamps),
            "firstTokenSeconds": stamps[0] if stamps else None, "lastTokenSeconds": stamps[-1] if stamps else None}

for repeat in range(2):
    for start in range(0, len(pcm), rate // 10):
        stream.accept_waveform(rate, pcm[start:start+rate//10])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            decoded_frames += 1
        check()
        if recognizer.is_endpoint(stream):
            segments.append(check())
            recognizer.reset(stream)
            segment_anchor_frames = decoded_frames
stream.accept_waveform(8000, np.zeros(4800, dtype=np.float32))
stream.input_finished()
while recognizer.is_ready(stream):
    recognizer.decode_stream(stream)
    decoded_frames += 1
segments.append(check())
assert len(segments) >= 3
report = {"sherpa": sherpa_onnx.__version__, "decodeFrameSeconds": .3, "tokenGridSeconds": .03,
          "verifiedNativeStartTimeAcrossResets": True, "exactAcousticWordBoundaries": False, "segments": segments}
(ROOT / "docs/tone-timing-verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
