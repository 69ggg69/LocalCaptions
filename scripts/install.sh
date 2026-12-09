#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
adb_cmd="${ANDROID_HOME:-/home/kate/Android/Sdk}/platform-tools/adb"
if [[ ! -x "$adb_cmd" ]]; then adb_cmd=adb; fi
serial="${1:?Usage: scripts/install.sh device-ip:port (or USB serial)}"
"$adb_cmd" -s "$serial" install -r "$project_dir/app/build/outputs/apk/debug/app-debug.apk"
"$adb_cmd" -s "$serial" shell am start -n org.localcaptions/.MainActivity
