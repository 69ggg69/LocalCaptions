#!/usr/bin/env python3
"""CPU smoke for actual pinned weights. Install sherpa-onnx==2.0.3 numpy in a venv; no microphone or network used."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import wave
import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app/src/main/assets/models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    assert sherpa_onnx.__version__ == "2.0.3"
    catalog = json.loads((ASSETS / "catalog.json").read_text())
    for model in catalog["models"]:
        for artifact in model["artifacts"]:
            path = ASSETS / artifact["path"]
            assert path.stat().st_size == artifact["size"], path
            assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == artifact["sha256"], path
    with wave.open(str(ASSETS / "tone/0.wav"), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
        sample_rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    # Exercise the app's actual capture rate, including all context padding at the same input rate.
    if sample_rate != 16000:
        samples = np.interp(np.arange(round(len(samples) * 16000 / sample_rate)) * sample_rate / 16000,
                            np.arange(len(samples)), samples).astype(np.float32)
        sample_rate = 16000
    recognizer = sherpa_onnx.OnlineRecognizer.from_t_one_ctc(
        tokens=str(ASSETS / "tone/tokens.txt"), model=str(ASSETS / "tone/model.onnx"),
        num_threads=2, sample_rate=8000, enable_endpoint_detection=True,
    )
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, np.zeros(sample_rate * 3 // 10, dtype=np.float32))
    partials = []
    started = time.monotonic()
    for start in range(0, len(samples), sample_rate // 10):
        stream.accept_waveform(sample_rate, samples[start:start + sample_rate // 10])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        text = recognizer.get_result(stream)
        if text and (not partials or text != partials[-1]): partials.append(text)
    stream.accept_waveform(sample_rate, np.zeros(sample_rate * 6 // 10, dtype=np.float32))
    stream.input_finished()
    while recognizer.is_ready(stream): recognizer.decode_stream(stream)
    text = recognizer.get_result(stream)
    elapsed = time.monotonic() - started
    assert "бригада" in text and "жду" in text, text
    assert len(partials) >= 2, partials
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(ASSETS / "campplus.onnx"), num_threads=2, debug=False, provider="cpu")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    voice = extractor.create_stream()
    voice.accept_waveform(sample_rate=sample_rate, waveform=samples)
    voice.input_finished()
    assert extractor.is_ready(voice)
    embedding = np.array(extractor.compute(voice))
    assert embedding.size == extractor.dim and np.isfinite(embedding).all() and np.linalg.norm(embedding) > 0
    titan_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(ASSETS / "titanet_small.onnx"), num_threads=2, debug=False, provider="cpu")
    titan = sherpa_onnx.SpeakerEmbeddingExtractor(titan_cfg)
    titan_voice = titan.create_stream()
    titan_voice.accept_waveform(sample_rate=sample_rate, waveform=samples)
    titan_voice.input_finished()
    assert titan.is_ready(titan_voice)
    titan_embedding = np.array(titan.compute(titan_voice))
    assert titan_embedding.size == 192 and np.isfinite(titan_embedding).all() and np.linalg.norm(titan_embedding) > 0
    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.silero_vad.model = str(ASSETS / "silero/silero_vad.onnx")
    vad_config.sample_rate = 16000
    vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=10)
    upsampled = samples
    for start in range(0, len(upsampled) - 512, 512): vad.accept_waveform(upsampled[start:start+512])
    vad.flush()
    assert not vad.empty(), "VAD failed to detect reference speech"
    report = {"sherpa": sherpa_onnx.__version__, "reference_text": text, "partial_updates": len(partials),
              "asr_seconds": round(elapsed, 3), "audio_seconds": len(samples) / sample_rate, "input_sample_rate": sample_rate,
              "asr_rtf_desktop": round(elapsed / (len(samples) / sample_rate), 3),
              "embedding_dimension": int(embedding.size), "titanet_embedding_dimension": int(titan_embedding.size), "vad_detected_speech": True,
              "hashes_verified": True, "device": "Linux x86_64 CPU; not Android acceptance"}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json: args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__": main()
