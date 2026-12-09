#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${JAVA_HOME:-}" && -x /home/kate/.local/share/localcaptions-tools/jdk/bin/javac ]]; then
  export JAVA_HOME=/home/kate/.local/share/localcaptions-tools/jdk
fi
cd "$project_dir"
python3 tools/provision_models.py
./gradlew :core:test :app:testDebugUnitTest :app:lintDebug :app:assembleDebug :app:assembleDebugAndroidTest --max-workers=2 "$@"
