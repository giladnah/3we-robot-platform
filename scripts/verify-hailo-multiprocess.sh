#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Smoke-test that multiple processes can hold a VDevice on the same
# Hailo NPU concurrently from inside a running container.
#
# On Hailo-10H this should "just work" — the kernel driver + libhailort
# arbitrate access natively; no hailort_service daemon is needed.
# On Hailo-8 / Hailo-8L / Hailo-15 the daemon must be running and
# clients must pass multi_process_service=True + a shared group_id.
#
# Usage:
#   scripts/verify-hailo-multiprocess.sh                # uses threewe-sim
#   scripts/verify-hailo-multiprocess.sh threewe-jupyter
set -euo pipefail

CONTAINER="${1:-threewe-sim}"

if ! docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -q true; then
    echo "container $CONTAINER is not running; start it first with docker compose" >&2
    exit 1
fi

# Stage the test script into the container, then run it.
SCRIPT="$(mktemp)"
trap 'rm -f "$SCRIPT"' EXIT
cat > "$SCRIPT" <<'PY'
"""Spawn 2 worker processes; each opens its own VDevice on the local NPU.
On H10 both should succeed concurrently with no service daemon."""
import multiprocessing as mp
import os
import sys
import time
import traceback


def worker(idx, q):
    try:
        import hailo_platform as hp
        with hp.VDevice() as vd:
            try:
                devs = vd.get_physical_devices()
                ids = [getattr(d, "device_id", str(d)) for d in devs]
            except Exception:
                ids = ["(could not list physical devices)"]
        q.put((idx, os.getpid(), "ok", ids))
    except Exception as e:
        q.put((idx, os.getpid(), "FAIL", f"{type(e).__name__}: {e}"))
        traceback.print_exc(file=sys.stderr)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    q = mp.Queue()
    procs = [mp.Process(target=worker, args=(i, q)) for i in range(2)]
    t0 = time.time()
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    dt = time.time() - t0

    results = []
    while not q.empty():
        results.append(q.get())

    print(f"--- {len(results)} workers finished in {dt:.2f}s ---", flush=True)
    for idx, pid, status, info in sorted(results):
        print(f"  worker[{idx}] pid={pid} {status}: {info}", flush=True)
    ok = sum(1 for _, _, s, _ in results if s == "ok")
    print(f"--- result: {ok}/2 workers opened VDevice concurrently ---", flush=True)
    sys.exit(0 if ok == 2 else 1)
PY

docker cp "$SCRIPT" "$CONTAINER:/tmp/mp_test.py" >/dev/null
docker exec "$CONTAINER" python3 /tmp/mp_test.py
