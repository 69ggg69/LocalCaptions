#!/usr/bin/env python3
"""Verify or restore pinned public ML artifacts. Standard library only, no remote code execution."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app/src/main/assets/models"
RUNTIME = {
    "path": "third_party/sherpa/sherpa-onnx-static-link-onnxruntime-2.0.3.aar",
    "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-static-link-onnxruntime-2.0.3.aar",
    "size": 39999115,
    "sha256": "7744a3a8f08f017d59c2d8ed8d9b700345561f5abe9f4e06dc6eaef3a0b977b4",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def valid(path, artifact):
    return path.is_file() and path.stat().st_size == artifact["size"] and digest(path) == artifact["sha256"]


def fetch(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "LocalCaptions-model-provisioner/1.0"})
    with urllib.request.urlopen(request, timeout=120) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, 128 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing/corrupt public weights; default only verifies")
    args = parser.parse_args()
    catalog = json.loads((ASSETS / "catalog.json").read_text())
    artifacts = [(ROOT / RUNTIME["path"], RUNTIME)]
    artifacts += [(ASSETS / artifact["path"], artifact) for model in catalog["models"] for artifact in model["artifacts"]]
    failed = []
    with tempfile.TemporaryDirectory(prefix="localcaptions-models-") as temp_dir:
        cache = {}
        for path, artifact in artifacts:
            if valid(path, artifact):
                print(f"verified {path.relative_to(ROOT)}")
                continue
            if not args.download:
                failed.append(str(path.relative_to(ROOT)))
                continue
            if "localExport" in artifact:
                failed.append(str(path.relative_to(ROOT)) + ": reproduce pinned local export; see docs/models.md GigaAM")
                continue
            print(f"downloading {path.relative_to(ROOT)}", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".part")
            try:
                if "archiveMember" in artifact:
                    url = artifact["url"]
                    if url not in cache:
                        archive = Path(temp_dir) / f"archive-{len(cache)}.tar.bz2"
                        fetch(url, archive)
                        if digest(archive) != artifact["archiveSha256"]:
                            raise ValueError("Archive SHA-256 mismatch")
                        cache[url] = archive
                    # Read only one explicitly allowlisted regular file. Never extract paths or links.
                    with tarfile.open(cache[url], "r:bz2") as archive:
                        member = archive.getmember(artifact["archiveMember"])
                        if not member.isfile() or member.size != artifact["size"]:
                            raise ValueError("Unexpected archive member")
                        with archive.extractfile(member) as source, part.open("wb") as target:
                            shutil.copyfileobj(source, target, 128 * 1024)
                else:
                    fetch(artifact["url"], part)
                if not valid(part, artifact):
                    raise ValueError(f"SHA-256 or size mismatch for {path.name}")
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
    if failed:
        raise SystemExit("Missing/corrupt files; rerun with --download:\n" + "\n".join(failed))
    print("All pinned model and Sherpa runtime hashes verified.")


if __name__ == "__main__": main()
