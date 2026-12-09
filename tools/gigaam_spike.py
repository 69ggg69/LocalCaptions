#!/usr/bin/env python3
"""Host-only real upstream GigaAM-v4 streaming ONNX export/inspection/benchmark. Never runs on Android."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/gigaam"
REVISION = "180301a192bb45bc2b2ca122e0d4aab24ffe7a96"
SOURCE_SHA = "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8"


def verify_source():
    source = UPSTREAM / "modeling_gigaam.py"
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != SOURCE_SHA or (UPSTREAM / "REVISION").read_text().strip() != REVISION:
        raise SystemExit("Reviewed upstream source changed: review and pin it before execution")
    tree = ast.parse(source.read_text())
    return {"revision": REVISION, "sourceSha256": actual,
            "classes": [node.name for node in tree.body if isinstance(node, ast.ClassDef)],
            "scope": "Host-only exporter; Android runs separately implemented local Java streaming adapter"}


def upstream_module():
    verify_source()
    name = "localcaptions_pinned_gigaam"
    spec = importlib.util.spec_from_file_location(name, UPSTREAM / "modeling_gigaam.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def inspect_export(directory):
    import onnx
    report = {"upstream": verify_source(), "graphs": [], "streamingManifests": {}}
    for path in sorted(directory.glob("*.onnx")):
        # Avoid materializing external weight blobs just to inspect shapes and caches.
        model = onnx.load(str(path), load_external_data=False)
        initializers = {item.name for item in model.graph.initializer}
        def describe(value):
            tensor = value.type.tensor_type
            return {"name": value.name, "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
                    "shape": [dim.dim_param if dim.dim_param else dim.dim_value for dim in tensor.shape.dim]}
        report["graphs"].append({"file": path.name, "size": path.stat().st_size,
                                 "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
                                 "inputs": [describe(v) for v in model.graph.input if v.name not in initializers],
                                 "outputs": [describe(v) for v in model.graph.output],
                                 "opsets": [{"domain": o.domain, "version": o.version} for o in model.opset_import]})
    for path in sorted(directory.glob("*.streaming.json")):
        report["streamingManifests"][path.name] = json.loads(path.read_text())
    if not report["graphs"]:
        raise SystemExit("No ONNX graphs found; export must complete before inspection")
    (directory / "mobile-tensor-contract.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"graphs": len(report["graphs"]), "contract": str(directory / "mobile-tensor-contract.json")}, indent=2))
    return report


def export(args):
    import torch
    from huggingface_hub import snapshot_download
    module = upstream_module()
    args.output.mkdir(parents=True, exist_ok=True)
    # Only immutable weights/config/tokenizers are downloaded; Python comes from the reviewed local snapshot.
    snapshot = snapshot_download("ai-sage/GigaAM-v4", revision=REVISION,
        allow_patterns=["config.json", "model.safetensors", "*_tokenizer.model", "vad.safetensors", "vad_config.json", "LICENSE"],
        local_files_only=args.offline)
    model = module.GigaAMModel.from_pretrained(snapshot, local_files_only=True, device="cpu").eval()
    started = time.monotonic()
    with torch.inference_mode():
        prefix = model.to_onnx(str(args.output), streaming=True, future_context_ms=args.context_ms)
    metadata = {"revision": REVISION, "sourceSha256": SOURCE_SHA, "prefix": prefix,
                "contextMs": args.context_ms, "seconds": time.monotonic() - started,
                "python": platform.python_version(), "torch": torch.__version__, "androidValidated": False,
                "inputArtifacts": {path.name: {"size": path.stat().st_size, "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}
                                   for path in Path(snapshot).iterdir() if path.is_file()}}
    (args.output / "export-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    inspect_export(args.output)
    print(json.dumps(metadata, indent=2))


def benchmark(args):
    import numpy as np
    import soundfile as sf
    import torch
    module = upstream_module()
    sessions, cfg = module.load_onnx(str(args.output), args.prefix,
        provider="CPUExecutionProvider", streaming=True, num_threads=args.threads)
    samples, rate = sf.read(str(args.wav), dtype="float32")
    if rate != 16000 or samples.ndim != 1:
        raise SystemExit("Supply mono16k WAV; resample with ffmpeg first")
    stream = module.OnnxGigaAMStreaming(cfg, sessions, future_context_ms=args.context_ms)
    times = []
    partials = 0
    combined = {}
    def collect(result):
        for head, value in result.items(): combined[head] = combined.get(head, "") + value.text
    # No transcript is logged or saved. User-provided recordings stay on this computer.
    for offset in range(0, len(samples), 1600):
        started = time.perf_counter()
        result = stream.transcribe_partial(torch.from_numpy(samples[offset:offset+1600]))
        times.append((time.perf_counter() - started) * 1000)
        collect(result)
        partials += int(any(bool(value.text) for value in result.values()))
    started = time.perf_counter()
    final = stream.flush()
    collect(final)
    times.append((time.perf_counter() - started) * 1000)
    report = {"revision": REVISION, "target": "desktopCPU", "androidValidated": False,
              "audioSeconds": len(samples) / rate, "partialUpdates": partials,
              "finalOutputHeads": len(final), "threads": args.threads,
              "rtf": sum(times) / 1000 / (len(samples) / rate),
              "packetMsMean": float(np.mean(times)), "packetMsP50": float(np.percentile(times, 50)),
              "packetMsP95": float(np.percentile(times, 95)), "packetMsMax": float(np.max(times))}
    report["expectedSubstringMatches"] = sum(
        any(expected.casefold() in text.casefold() for text in combined.values())
        for expected in args.expected_substring)
    if report["expectedSubstringMatches"] != len(args.expected_substring):
        raise SystemExit("Actual streaming output failed expected substring check (text not logged)")
    if args.compare_reference:
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download("ai-sage/GigaAM-v4", revision=REVISION, local_files_only=True)
        torch.set_num_threads(args.threads)
        reference = module.GigaAMModel.from_pretrained(snapshot, local_files_only=True, device="cpu").eval()
        reference_stream = reference.create_stream(future_context_ms=args.context_ms)
        expected = {}
        for offset in range(0, len(samples), 1600):
            value = reference_stream.transcribe_partial(torch.from_numpy(samples[offset:offset+1600]))
            for head, output in value.items(): expected[head] = expected.get(head, "") + output.text
        for head, output in reference_stream.flush().items(): expected[head] = expected.get(head, "") + output.text
        report["matchesPyTorchStreamingReference"] = expected == combined
        report["referenceHeadsCompared"] = len(expected)
        if expected != combined: raise SystemExit("ONNX stream differs from pinned PyTorch stream (text not logged)")
    print(json.dumps(report, indent=2))
    (args.report or args.output / "desktop-benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


def mobile_subset(args):
    manifests = list(args.source.glob("*.streaming.json"))
    if len(manifests) != 1: raise SystemExit("Exactly one pinned streaming manifest required")
    original = json.loads(manifests[0].read_text())
    mobile = dict(original)
    mobile.pop("whole", None)
    mobile.pop("advance", None)
    mobile.pop("packet_decode", None)
    prefix = original["model_name"]
    files = [args.source / original[key]["file"] for key in ("frontend", "step")]
    files += [args.source / f"{prefix}_{head}_{part}.onnx" for head in ("e2e", "raw") for part in ("decoder", "joint")]
    files += [args.source / f"{prefix}.yaml", *args.source.glob("*.model")]
    files += [args.source / name for name in ("mobile-tensor-contract.json", "export-provenance.json", "desktop-benchmark.json") if (args.source / name).is_file()]
    args.output.mkdir(parents=True, exist_ok=True)
    for path in files: shutil.copyfile(path, args.output / path.name)
    (args.output / manifests[0].name).write_text(json.dumps(mobile, indent=2) + "\n")
    (args.output / "upstream-manifest.original.json").write_text(json.dumps(original, indent=2) + "\n")
    kept = {path.name: {"size": path.stat().st_size, "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}
            for path in args.output.iterdir() if path.is_file() and path.name != "mobile-subset.json"}
    report = {"revision": REVISION, "sourceSha256": SOURCE_SHA, "androidValidated": False,
              "change": "Removed whole-file encoder/advance manifest entries; streaming frontend, recurrent encoder and both RNNT heads unchanged.",
              "files": kept}
    (args.output / "mobile-subset.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"files": len(kept), "bytes": sum(x["size"] for x in kept.values()), "output": str(args.output)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect-source")
    exp = commands.add_parser("export")
    exp.add_argument("--output", type=Path, required=True)
    exp.add_argument("--offline", action="store_true")
    exp.add_argument("--context-ms", type=int, choices=[160, 320, 640], default=160)
    ins = commands.add_parser("inspect")
    ins.add_argument("--output", type=Path, required=True)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--prefix", required=True, help="Exact prefix recorded by upstream exporter")
    bench.add_argument("--wav", type=Path, required=True)
    bench.add_argument("--context-ms", type=int, choices=[160, 320, 640], default=160)
    bench.add_argument("--threads", type=int, default=2)
    bench.add_argument("--report", type=Path)
    bench.add_argument("--expected-substring", action="append", default=[])
    bench.add_argument("--compare-reference", action="store_true")
    subset = commands.add_parser("mobile-subset")
    subset.add_argument("--source", type=Path, required=True)
    subset.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inspect-source": print(json.dumps(verify_source(), indent=2))
    elif args.command == "export": export(args)
    elif args.command == "inspect": inspect_export(args.output)
    elif args.command == "benchmark": benchmark(args)
    elif args.command == "mobile-subset": mobile_subset(args)


if __name__ == "__main__": main()
