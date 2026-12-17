#!/usr/bin/env bash
# Build the Orbbec shim that `noeira/vision/orbbec/` binds to.
#
#   pixi run build-orbbec           # build if stale
#   pixi run build-orbbec --force   # rebuild unconditionally
#
# The SDK is NOT in the pixi environment: it is Orbbec's own package (OrbbecSDK v2, the `.deb` from its
# release page installs it under /usr/local and /opt/OrbbecSDK_v*).  Set ORBBEC_SDK_DIR to a folder holding
# `include/libobsensor/ObSensor.h` and `lib/libOrbbecSDK.*` to use another copy.
#
# The artifact is not tracked.  `orbbec_shim_available()` tells a caller whether it was built.
set -euo pipefail

ROOT="${PIXI_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SRC="$ROOT/noeira/vision/orbbec/orbbec_shim.cpp"
OUTDIR="$ROOT/noeira/vision/orbbec"

case "$(uname -s)" in
Darwin) LIB="$OUTDIR/libmojo_orbbec.dylib" ;;
Linux)  LIB="$OUTDIR/libmojo_orbbec.so" ;;
*) echo "build_orbbec.sh: unsupported OS $(uname -s)" >&2; exit 1 ;;
esac

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

if [ "$FORCE" -eq 0 ] && [ -f "$LIB" ] && [ "$SRC" -ot "$LIB" ]; then
    echo "orbbec shim up to date: $LIB"
    exit 0
fi

SDK=""
for d in "${ORBBEC_SDK_DIR:-}" /usr/local /opt/OrbbecSDK_v*; do
    [ -n "$d" ] || continue
    if [ -f "$d/include/libobsensor/ObSensor.h" ] && ls "$d"/lib/libOrbbecSDK.* >/dev/null 2>&1; then
        SDK="$d"
        break
    fi
done
if [ -z "$SDK" ]; then
    echo "build_orbbec.sh: no Orbbec SDK found (looked in \$ORBBEC_SDK_DIR, /usr/local, /opt/OrbbecSDK_v*)." >&2
    echo "  Install OrbbecSDK v2 from Orbbec's release page, or set ORBBEC_SDK_DIR." >&2
    exit 1
fi

# The system compiler, not the environment's: the SDK is a system library built against the system's
# libstdc++, and the shim uses nothing else.
CXX="${ORBBEC_CXX:-/usr/bin/c++}"
[ -x "$CXX" ] || CXX="c++"
echo "building orbbec shim from $SRC"
echo "  against $SDK with $CXX"

# Source before -l: Linux `--as-needed` drops a library named before its first reference.
NO_UNDEF=""
[ "$(uname -s)" = Linux ] && NO_UNDEF="-Wl,--no-undefined"
"$CXX" -O2 -std=c++17 -fPIC -shared -Wall -Wextra \
    -I "$SDK/include" \
    -o "$LIB" "$SRC" \
    -L "$SDK/lib" -lOrbbecSDK -lpthread \
    -Wl,-rpath,"$SDK/lib" $NO_UNDEF

echo "  $LIB"
