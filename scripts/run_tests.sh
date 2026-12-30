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
# After those, in any order:
#   --shard I/N      run only every N-th file, starting at the I-th (1-based).
#                    The N shards together run each file exactly once, and
#                    neighbours, which tend to cost the same, are spread out.
#   --timeout SECS   stop a test after SECS and report it as TIME (needs GNU
#                    `timeout`; not applied to entries with build defines).
#   --results FILE   also write one line per test to FILE as it ends: status,
#                    seconds, entry, first error. Tab-separated, so a run that
#                    is cut short still leaves what it did.
#                    `scripts/merge_test_results.sh` reads them.
#   --list           print the selected entries, one per line, and run nothing.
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
# number of failures (0 = green), capped at 100: an exit code is taken modulo
# 256, so 256 failures would read as green.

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
    shift $(( $# < 3 ? $# : 3 ))
else
    shift $(( $# < 1 ? $# : 1 ))
fi

SHARD=1
SHARDS=1
TIMEOUT=0
RESULTS=""
LIST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --list)
            LIST=1
            shift
            continue
            ;;
        --shard)
            if [[ ! "${2:-}" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] \
                || (( BASH_REMATCH[1] > BASH_REMATCH[2] )); then
                echo "--shard wants I/N with 1 <= I <= N, got '${2:-}'" >&2
                exit 2
            fi
            SHARD="${BASH_REMATCH[1]}"
            SHARDS="${BASH_REMATCH[2]}"
            ;;
        --timeout)
            if [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
                echo "--timeout wants a number of seconds, got '${2:-}'" >&2
                exit 2
            fi
            if ! command -v timeout >/dev/null; then
                echo "--timeout needs GNU timeout on PATH" >&2
                exit 2
            fi
            TIMEOUT="$2"
            ;;
        --results)
            if [[ -z "${2:-}" ]]; then
                echo "--results wants a file" >&2
                exit 2
            fi
            RESULTS="$2"
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift 2
done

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

if [[ "$SHARDS" -gt 1 ]]; then
    declare -a PICKED=()
    for ((i = SHARD - 1; i < ${#FILES[@]}; i += SHARDS)); do
        PICKED+=("${FILES[$i]}")
    done
    FILES=(${PICKED[@]+"${PICKED[@]}"})
    [[ "$LIST" == 1 ]] || echo "shard $SHARD of $SHARDS"
fi

TOTAL=${#FILES[@]}
if [[ "$TOTAL" -eq 0 ]]; then
    echo "no tests selected" >&2
    exit 2
fi

if [[ "$LIST" == 1 ]]; then
    printf '%s\n' "${FILES[@]}"
    exit 0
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

# first_error <log>: the line that says why a test failed. A compile error, else
# the message under TestSuite's first `FAIL [ ... ]`, else the uncaught error
# (whose text may start on the line after the banner).
first_error() {
    awk '
        !c && /: error: / && !/^mojo: error: execution exited/ {
            c = $0; sub(/^.*: error: /, "", c)
        }
        after_fail && !t { t = $0 }
        { after_fail = /^ *FAIL \[/ }
        after_unhandled && !u { u = $0 }
        { after_unhandled = 0 }
        /Unhandled exception caught during execution:/ && !u {
            u = $0; sub(/^.*during execution: */, "", u)
            if (u == "") after_unhandled = 1
        }
        NF { last = $0 }
        END {
            m = c ? c : t ? t : u ? u : last
            gsub(/[\t\r]/, " ", m); sub(/^ +/, "", m)
            print substr(m, 1, 200)
        }' "$1"
}

# record <status> <seconds> <entry> <reason>
record() {
    [[ -n "$RESULTS" ]] || return 0
    printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$RESULTS"
}

if [[ -n "$RESULTS" ]]; then
    : > "$RESULTS" || exit 2
fi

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
        record FAIL 0 "$f" "file not found"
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
    if [[ "$TIMEOUT" -gt 0 && "${cmd[0]}" == mojo ]]; then
        cmd=(timeout -k 30 "$TIMEOUT" "${cmd[@]}")
    fi
    "${cmd[@]}" >"$log" 2>&1
    rc=$?
    if [[ "$rc" -eq 0 ]]; then
        printf "PASS  %4ss  %s\n" "$((SECONDS - t0))" "$f"
        PASS=$((PASS + 1))
        record PASS "$((SECONDS - t0))" "$f" ""
    else
        # `timeout` exits 124, or 137 when the test had to be killed
        if [[ "$TIMEOUT" -gt 0 && ( "$rc" -eq 124 || "$rc" -eq 137 ) \
            && $((SECONDS - t0)) -ge "$TIMEOUT" ]]; then
            status=TIME
            reason="stopped after ${TIMEOUT}s"
        else
            status=FAIL
            reason="$(first_error "$log")"
        fi
        printf "%s  %4ss  %s\n" "$status" "$((SECONDS - t0))" "$f"
        record "$status" "$((SECONDS - t0))" "$f" "$reason"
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
exit "$((FAIL > 100 ? 100 : FAIL))"
