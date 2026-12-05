#!/usr/bin/env sh
# Run the Python -> JavaScript parity test end to end.
# Needs: python3 with numpy, Pillow and the tkinter module; Node 20.19+.
set -e
cd "$(dirname "$0")/../.."
python3 tests/parity/export_python.py
node tests/parity/check_parity.mjs
