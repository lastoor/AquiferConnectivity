#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
lake build
lake env lean AuditAll.lean
if [[ ${1:-} == --anchors ]]; then
  lake env lean Audit.lean
fi
