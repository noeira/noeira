#!/usr/bin/env bash
# merge_test_results.sh — one Markdown report from the `--results` files of
# scripts/run_tests.sh.
#
#   bash scripts/merge_test_results.sh <expected-files> <results.tsv>...
#
# <expected-files> is how many tests the shards were meant to run together. A
# shard that was cut short, or that left no file at all, shows up as the
# difference: a sweep that did not finish must not look like one that did.
# Exits 1 when results are missing, 0 otherwise (failures do not change it).
set -euo pipefail

EXPECTED="$1"
shift

sort -t "$(printf '\t')" -k3,3 "$@" | awk -F '\t' -v expected="$EXPECTED" '
    function cell(s) { gsub(/\|/, "\\|", s); gsub(/`/, "\047", s); return s }
    {
        n++; secs += $2; count[$1]++
        split($3, p, "/")
        dir = (p[3] == "") ? p[1] : p[1] "/" p[2]
        if (!(dir in total)) order[++dirs] = dir
        total[dir]++; time[dir] += $2
        if ($1 != "PASS") {
            red[dir]++
            rows[++r] = "| " $1 " | " $2 " | `" cell($3) "` | " \
                ($4 == "" ? "" : "`" cell($4) "`") " |"
        }
    }
    END {
        missing = expected - n
        printf "## Full CPU sweep\n\n"
        printf "%d of %d files ran: %d passed, %d failed, %d stopped by the time limit. %.1f h of runner time.\n\n", \
            n, expected, count["PASS"], count["FAIL"], count["TIME"], secs / 3600
        if (missing != 0)
            printf "**Incomplete: %d file(s) have no result.** A shard was cut short or did not start.\n\n", missing
        print "| Directory | Files | Not passing | Minutes |\n|---|---|---|---|"
        for (i = 1; i <= dirs; i++) {
            d = order[i]
            printf "| `%s` | %d | %d | %.0f |\n", d, total[d], red[d], time[d] / 60
        }
        if (r) {
            print "\n### Not passing\n\n| Status | Seconds | File | First error |\n|---|---|---|---|"
            for (i = 1; i <= r; i++) print rows[i]
        }
        exit (missing != 0)
    }'
