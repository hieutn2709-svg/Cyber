#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python verify_gate.py --phase G3
if [[ "${ALLOW_G3:-NO}" != "YES" ]]; then
  echo 'ALLOW_G3=YES required' >&2
  exit 2
fi
python train_e0.py --matrix
