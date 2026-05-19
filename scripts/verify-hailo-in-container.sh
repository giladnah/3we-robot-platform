#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Smoke-test the Hailo install + device passthrough inside a running
# threewe sim container.
#
# Usage:
#   scripts/verify-hailo-in-container.sh                # uses threewe-sim
#   scripts/verify-hailo-in-container.sh threewe-jupyter
#
# Checks (in order):
#   1. Container is running
#   2. /dev/hailo0 OR /dev/h1x-0 is visible inside the container
#   3. hailortcli is on PATH and can talk to the device
#   4. The HailoRT Python bindings import cleanly (hailort or hailo_platform)
#   5. threewe.ai.hailo._ensure_hailo_available() returns a module
set -euo pipefail

CONTAINER="${1:-threewe-sim}"

red()   { printf '\033[31m%s\033[0m\n' "$*"; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
blue()  { printf '\033[34m%s\033[0m\n' "$*"; }

step() { blue "==> $*"; }
ok()   { green "    ok: $*"; }
fail() { red   "    FAIL: $*"; exit 1; }

step "Container '$CONTAINER' is running"
if ! docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -q true; then
    fail "container $CONTAINER is not running; start it first with docker compose"
fi
ok "running"

step "/dev/hailo0 or /dev/h1x-0 visible inside the container"
DEVS="$(docker exec "$CONTAINER" ls -1 /dev/hailo0 /dev/h1x-0 2>/dev/null || true)"
if [[ -z "$DEVS" ]]; then
    fail "no /dev/hailo0 or /dev/h1x-0 inside the container; check device passthrough and host driver"
fi
ok "found: $(echo "$DEVS" | tr '\n' ' ')"

step "hailortcli fw-control identify"
if ! docker exec "$CONTAINER" sh -c 'command -v hailortcli >/dev/null'; then
    fail "hailortcli not on PATH; the HailoRT .deb did not install correctly"
fi
docker exec "$CONTAINER" hailortcli fw-control identify || \
    fail "hailortcli could not talk to the device"
ok "device responsive"

step "HailoRT Python bindings import"
docker exec "$CONTAINER" python3 - <<'PY' || fail "Python bindings missing"
# Importable module is `hailo_platform` in both HailoRT 4.x and 5.x —
# only the pip distribution name changed (hailo_platform → hailort).
try:
    import hailo_platform as m
except ImportError:
    import hailort as m            # defensive — future-proof
print("imported", m.__name__, "version", getattr(m, "__version__", "?"))
PY
ok "python bindings importable"

step "threewe.ai.hailo._ensure_hailo_available()"
docker exec "$CONTAINER" python3 -c '
from threewe.ai.hailo import _ensure_hailo_available
m = _ensure_hailo_available()
print("threewe sees:", m.__name__)
' || fail "SDK helper failed; check sdk/threewe/src/threewe/ai/hailo.py"
ok "SDK wired up"

green "All Hailo smoke checks passed in $CONTAINER."
