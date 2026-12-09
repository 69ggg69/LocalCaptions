#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${JAVA_HOME:-}" && -x /home/kate/.local/share/localcaptions-tools/jdk/bin/javac ]]; then
  export JAVA_HOME=/home/kate/.local/share/localcaptions-tools/jdk
fi
serial="${1:?Usage: scripts/device-tests.sh device-ip:port (or USB serial)}"
adb_cmd="${ANDROID_HOME:-/home/kate/Android/Sdk}/platform-tools/adb"
if [[ ! -x "$adb_cmd" ]]; then adb_cmd=adb; fi
cd "$project_dir"
./gradlew :app:assembleDebug :app:assembleDebugAndroidTest --max-workers=2
# Build finishes before either install, so APK bytes cannot change during streaming.
"$adb_cmd" -s "$serial" install -r app/build/outputs/apk/debug/app-debug.apk
"$adb_cmd" -s "$serial" install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
mkdir -p artifacts
# Manual instrumentation keeps the installed app and its consented profiles in place.
"$adb_cmd" -s "$serial" shell am instrument -w -r org.localcaptions.test/androidx.test.runner.AndroidJUnitRunner > artifacts/device-tests.txt
cat artifacts/device-tests.txt
python3 - <<'PY'
from pathlib import Path
text = Path('artifacts/device-tests.txt').read_text()
if 'FAILURES!!!' in text or 'Process crashed' in text or 'OK (' not in text:
    raise SystemExit('Device tests did not pass; see artifacts/device-tests.txt')
PY
