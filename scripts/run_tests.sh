#!/usr/bin/env bash
# run_tests.sh — minimal mojo test runner (manifest or discovery).
#
# Usage (always through pixi so `mojo` is on PATH):
#   pixi run        test-smoke          # curated fast CPU gates (CI tier)
#   pixi run        test-cpu            # discover all non-GPU tests (hours)
#   pixi run -e apple  test-gpu         # discover *_gpu.mojo tests
#   pixi run -e nvidia test-gpu
#
# Direct:
#   bash scripts/run_tests.sh tests/manifests/smoke.txt
#   bash scripts/run_tests.sh --compile-only tests/manifests/examples-compile.txt
#   bash scripts/run_tests.sh --discover tests --cpu-only
#   bash scripts/run_tests.sh --discover tests --gpu-only
#
# Each entry is one `mojo run -I . <file> [args...]` (compile + run), or with
# `--compile-only` one `mojo build -I . <file>` (compile probe — for
# examples that would train for hours if executed). Lines starting with `#`
# and blank lines in a manifest are skipped.
#
# A MANIFEST ENTRY MAY START WITH BUILD DEFINES: `-D NAME[=VALUE] ... <file>
# [args...]`. Such an entry is built with `mojo build -I . -D ... <file>` and
# the binary is run with the arguments (a define given to `mojo run` can
# reuse a cached build made without it). One binary per (defines, file): the
# entries that share them share the build, so a gate run on several cases
# (`<file> n=20`, `<file> n=24`) compiles once.
#
# ⚠ A MANIFEST ENTRY MAY CARRY ARGUMENTS after the file, and some entries
# NEED them: a viewer's headless path is `<viewer>.mojo --check`, and
# without the flag it opens an SDL3 window and blocks — which in CI is a
# hang, not a failure. Only the first token is checked for existence. Output of failing tests is
# echoed (last 40 lines); a summary table always prints. Exit code is the
# number of failures (0 = green).

set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE="manifest"
COMPILE_ONLY=0
if [[ "${1:-}" == "--compile-only" ]]; then
    COMPILE_ONLY=1
    shift
fi
TARGET="${1:-tests/manifests/smoke.txt}"
FILTER="all"

if [[ "${1:-}" == "--discover" ]]; then
    MODE="discover"
    TARGET="${2:-tests}"
    FILTER="${3:-all}"
fi

declare -a FILES=()
if [[ "$MODE" == "manifest" ]]; then
    if [[ ! -f "$TARGET" ]]; then
        echo "manifest not found: $TARGET" >&2
        exit 2
    fi
    while IFS= read -r line; do
        line="${line%%#*}"
        line="$(echo "$line" | xargs)"  # trim
        [[ -z "$line" ]] && continue
        FILES+=("$line")   # may be "<file> <args...>"; split at use
    done < "$TARGET"
else
    while IFS= read -r f; do
        case "$FILTER" in
            # GPU tests end in `_gpu.mojo`, `_gpu_vs_cpu.mojo` or `_gpu_parity.mojo`
            # (AUD-50: the first pattern alone matched 1 of 20 parity files and
            # `--cpu-only` then ran the other 19 on CPU hosts).
            --gpu-only) [[ "$f" == *_gpu.mojo || "$f" == *_gpu_vs_cpu.mojo || "$f" == *_gpu_parity.mojo ]] || continue ;;
            --cpu-only) [[ "$f" == *_gpu.mojo || "$f" == *_gpu_vs_cpu.mojo || "$f" == *_gpu_parity.mojo ]] && continue ;;
        esac
        FILES+=("$f")
    done < <(find "$TARGET" -name "test_*.mojo" | sort)
fi

TOTAL=${#FILES[@]}
if [[ "$TOTAL" -eq 0 ]]; then
    echo "no tests selected" >&2
    exit 2
fi

LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/noeira-tests.XXXXXX")"
echo "running $TOTAL test file(s)  (logs: $LOG_DIR)"
echo "----------------------------------------------------------------------"

# build_and_run <bin> <src> <ndefs> <defs...> [args...]: build <bin> unless an
# earlier entry did, then run it. A failed build leaves no binary, so every
# entry that shares it fails on its own build.
build_and_run() {
    local bin="$1" src="$2" nd="$3"
    shift 3
    local d=("${@:1:$nd}")
    shift "$nd"
    if [[ ! -x "$bin" ]]; then
        mojo build -I . "${d[@]}" "$src" -o "$bin" || { rm -f "$bin"; return 1; }
    fi
    "$bin" "$@"
}

PASS=0
FAIL=0
declare -a FAILED=()
SUITE_T0=$SECONDS

for f in "${FILES[@]}"; do
    # ⚠ SPLIT ON WHITESPACE: an entry may be "<file> --check". `read -r -a`
    # is the split, and `entry[0]` is the only part that names a file.
    read -r -a entry <<< "$f"
    defs=()
    while [[ "${entry[0]:-}" == "-D" && "${#entry[@]}" -ge 3 ]]; do
        defs+=("-D" "${entry[1]}")
        entry=("${entry[@]:2}")
    done
    src="${entry[0]}"
    args=("${entry[@]:1}")
    if [[ ! -f "$src" ]]; then
        printf "MISSING  %-60s\n" "$src"
        FAIL=$((FAIL + 1))
        FAILED+=("$src (file not found)")
        continue
    fi
    log="$LOG_DIR/$(echo "$f" | tr '/ ' '__').log"
    t0=$SECONDS
    if [[ "$COMPILE_ONLY" == 1 ]]; then
        cmd=(mojo build -I . ${defs[@]+"${defs[@]}"} "$src" -o "$LOG_DIR/probe.bin")
    elif [[ "${#defs[@]}" -gt 0 ]]; then
        # built once per (defines, file), then run with this entry's arguments
        bin="$LOG_DIR/$(echo "${defs[*]} $src" | tr '/ =' '___').bin"
        cmd=(build_and_run "$bin" "$src" "${#defs[@]}" "${defs[@]}" ${args[@]+"${args[@]}"})
    else
        # ⚠ `${a[@]+"${a[@]}"}` AND NOT `"${a[@]}"`. Under `set -u`, macOS's
        # bash 3.2 calls an EMPTY array an unbound variable, so every
        # argument-less entry — which is all but one — would die here.
        cmd=(mojo run -I . "$src" ${args[@]+"${args[@]}"})
    fi
    if "${cmd[@]}" >"$log" 2>&1; then
        printf "PASS  %4ss  %s\n" "$((SECONDS - t0))" "$f"
        PASS=$((PASS + 1))
    else
        printf "FAIL  %4ss  %s\n" "$((SECONDS - t0))" "$f"
        FAIL=$((FAIL + 1))
        FAILED+=("$f")
        echo "──── last 40 lines of $f ────"
        tail -40 "$log"
        echo "─────────────────────────────"
    fi
done

echo "----------------------------------------------------------------------"
echo "total: $TOTAL  pass: $PASS  fail: $FAIL  elapsed: $((SECONDS - SUITE_T0))s"
if [[ "$FAIL" -gt 0 ]]; then
    echo "failed:"
    for f in "${FAILED[@]}"; do
        echo "  - $f"
    done
fi
exit "$FAIL"
