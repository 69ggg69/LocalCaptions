#!/usr/bin/env python3
"""Export exact local GigaAM constants/token IDs; no downloaded code is executed.

Input is the pinned `mobile-subset` output of gigaam_spike.py. The big-endian
binary contract is versioned and consumed directly by Android GigaAmEngine.
"""
import argparse
import json
from pathlib import Path
import struct
import sentencepiece as spm
import torchaudio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    manifest = json.loads((directory / "rnnt_dynamic.streaming.json").read_text())
    assert manifest["future_context_ms"] == 160
    assert manifest["subsampling_factor"] == 4 and manifest["encoder_dim"] == 768
    assert len(manifest["frontend"]["states"]) == 4 and len(manifest["states"]) == 54
    for spec in manifest["frontend"]["states"] + manifest["states"]:
        assert spec["dtype"] == "float32", "This adapter requires FP32 state tensors"
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_mels=64, win_length=320, hop_length=160,
        n_fft=320, center=False, mel_scale="htk", norm=None, f_min=0, f_max=8000)
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(directory / "rnnt_dynamic_e2e_tokenizer.model"))
    assert len(tokenizer) == 1024
    contract = json.loads((directory / "mobile-tensor-contract.json").read_text())
    graphs = {graph["file"]: graph for graph in contract["graphs"]}
    target = directory / "gigaam-mobile.bin"
    with target.open("wb") as stream:
        def integer(value):
            stream.write(struct.pack(">i", value))

        def string(value):
            encoded = value.encode("utf-8")
            integer(len(encoded))
            stream.write(encoded)

        def floats(tensor):
            values = tensor.flatten().tolist()
            integer(len(values))
            stream.write(struct.pack(">" + str(len(values)) + "f", *values))

        def graph(name):
            spec = graphs[name]
            string(spec["file"])
            integer(len(spec["inputs"]))
            for node in spec["inputs"]:
                string(node["name"])

        integer(0x47494734)
        integer(1)
        floats(mel.spectrogram.window)
        floats(mel.mel_scale.fb)
        integer(len(tokenizer))
        for token_id in range(len(tokenizer)):
            string(tokenizer.id_to_piece(token_id))
            integer(1 if tokenizer.is_control(token_id) else
                    2 if tokenizer.is_unknown(token_id) else
                    3 if tokenizer.is_byte(token_id) else 0)
        for section in ("frontend", "step"):
            graph(manifest[section]["file"])
            states = manifest["frontend"]["states"] if section == "frontend" else manifest["states"]
            integer(len(states))
            for state in states:
                integer(len(state["shape"]))
                for dimension in state["shape"]:
                    integer(dimension)
        graph("rnnt_dynamic_e2e_decoder.onnx")
        graph("rnnt_dynamic_e2e_joint.onnx")
    print(f"Exported 1024 pieces, exact frontend constants and tensor contract: {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
