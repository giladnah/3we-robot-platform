#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install HailoRT user-space runtime + Python bindings inside a container image.
#
# The PCIe driver .deb shipped alongside is intentionally NOT installed — that
# kernel module lives on the host. We only need the user-space library so
# /dev/hailo0 (H8 / H8L) or /dev/h1x-0 (H10 / H15) passed through from the
# host can be used.
#
# Usage:
#   install-hailort.sh -d H10 -v 5.3.0 -a x86_64
#   install-hailort.sh -d H8  -v 4.23.0 -a arm64
#
# Required tools in the image: curl jq python3-pip apt
#
# Currently validated:  H10 + x86_64 + 5.3.0  (Ubuntu 24.04 / Python 3.12)
# Wired but unvalidated: H8 + x86_64, H10 + arm64, H8 + arm64
set -euo pipefail

DEVICE="H10"
VERSION="5.3.0"
ARCH=""    # auto-detected if empty

usage() {
    cat <<EOF
Install HailoRT inside a container image.

  -d <device>   H8 | H10           (default: H10)
  -v <version>  e.g. 5.3.0, 4.23.0 (default: 5.3.0)
  -a <arch>     x86_64 | arm64     (default: autodetect from uname -m)
  -h            this help
EOF
}

while getopts ":d:v:a:h" opt; do
    case "$opt" in
        d) DEVICE="$OPTARG" ;;
        v) VERSION="$OPTARG" ;;
        a) ARCH="$OPTARG" ;;
        h) usage; exit 0 ;;
        \?) echo "unknown option: -$OPTARG" >&2; usage; exit 2 ;;
        :)  echo "option -$OPTARG requires an argument" >&2; exit 2 ;;
    esac
done

# Auto-detect arch when not supplied. Map uname output to Hailo's naming.
if [[ -z "$ARCH" ]]; then
    case "$(uname -m)" in
        x86_64|amd64)         ARCH="x86_64" ;;
        aarch64|arm64)        ARCH="arm64"  ;;
        *) echo "unsupported uname -m: $(uname -m)" >&2; exit 2 ;;
    esac
fi

# Hailo uses x86_64/arm64 for downloader -a, but the .deb filenames use the
# Debian arch suffix (amd64 / arm64). Wheel filenames use linux_<uname-m>.
case "$ARCH" in
    x86_64) DEB_ARCH="amd64"   ; WHEEL_PLAT="linux_x86_64"  ;;
    arm64)  DEB_ARCH="arm64"   ; WHEEL_PLAT="linux_aarch64" ;;
    *) echo "unsupported -a $ARCH (expected x86_64|arm64)" >&2; exit 2 ;;
esac

case "$DEVICE" in
    H8|H10) : ;;
    *) echo "unsupported -d $DEVICE (expected H8|H10)" >&2; exit 2 ;;
esac

echo "==> Hailo install: device=$DEVICE version=$VERSION arch=$ARCH (deb=$DEB_ARCH wheel=$WHEEL_PLAT)"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# 1. Pull the artifacts downloader and run it. The downloader fetches ALL
#    files in the manifest (driver .debs, all cpXY wheels, etc.) and exits
#    non-zero if ANY one fails its checksum — even files we don't use.
#    We only care about two: hailort_${VERSION}_${DEB_ARCH}.deb and the wheel
#    matching the container Python. So run the downloader, don't propagate
#    its exit code, and re-check existence of just our two files afterwards.
curl -sSL https://dev-public.hailo.ai/scripts/common/artifacts_downloader.sh \
    -o "$WORK/dl.sh"
chmod +x "$WORK/dl.sh"
set +e
"$WORK/dl.sh" -d "$DEVICE" -p hailort -v "$VERSION" -a "$ARCH" -o "$WORK/pkg"
DL_RC=$?
set -e
if (( DL_RC != 0 )); then
    echo "==> downloader reported failures (rc=$DL_RC) — checking whether the artifacts we need still landed:"
    ls -la "$WORK/pkg" 2>&1 || true
fi

# 2. Install the user-space .deb. The PCIe / USB driver .debs in the same
#    bundle are intentionally skipped — those are host-side kernel modules,
#    and any failures downloading them must not block this install.
DEB="$WORK/pkg/hailort_${VERSION}_${DEB_ARCH}.deb"
[[ -f "$DEB" ]] || {
    echo "expected user-space .deb not found: $DEB" >&2
    echo "(downloader rc=$DL_RC — bundle was incomplete or upstream checksum was bad)" >&2
    exit 1
}
apt-get update
apt-get install -y --no-install-recommends "$DEB"
rm -rf /var/lib/apt/lists/*

# 3. Install the Python wheel matching the system Python version. Glob across
#    cp310/cp311/cp312/cp313 — pip will pick the one whose ABI matches.
#    (On ros:jazzy / Ubuntu 24.04 this is cp312.)
PY_TAG="cp$(python3 -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
WHEEL="$WORK/pkg/hailort-${VERSION}-${PY_TAG}-${PY_TAG}-${WHEEL_PLAT}.whl"
if [[ ! -f "$WHEEL" ]]; then
    echo "no wheel for Python ${PY_TAG} in bundle — available:" >&2
    ls "$WORK/pkg" | grep '\.whl$' >&2 || true
    exit 1
fi
python3 -m pip install --break-system-packages "$WHEEL"

# 4. Smoke check: the CLI tool ships in the .deb, the Python module ships
#    in the wheel. The wheel's pip distribution name is `hailort` but the
#    importable module it places in site-packages is `hailo_platform`
#    (same name in HailoRT 4.x and 5.x — only the wheel name changed).
#    Skip the device probe — that needs the host driver, which isn't
#    loaded at image-build time.
command -v hailortcli >/dev/null || { echo "hailortcli missing after install" >&2; exit 1; }
python3 -c "import hailo_platform; print('hailo_platform module ok, version:', getattr(hailo_platform, '__version__', '?'))"

echo "==> Hailo install complete."
