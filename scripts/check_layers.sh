#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if rg -n '#include[[:space:]]*[<"]Vcb/' "$root/Hadron" "$root/CalibrationTree"; then
  echo "Hadron and CalibrationTree must not include Vcb" >&2
  exit 1
fi
if rg -n '#include[[:space:]]*[<"](Hadron|CalibrationTree)/' "$root/Vcb"; then
  echo "Vcb must not include Hadron or CalibrationTree" >&2
  exit 1
fi
if rg -n 'YeonjoonVcb|Vcb_SL|OtJsonLut' "$root/Hadron/CMakeLists.txt" "$root/Hadron/include" "$root/Hadron/src"; then
  echo "Hadron must link directly to AnalyzerFramework" >&2
  exit 1
fi
