#!/usr/bin/env bash
# check_compile.sh
#
# Compile all merged .c files under an experiment directory, report
# pass/fail rates per strategy, and write a categorized error log.
# Also writes compile_errors.json alongside OUT_FILE for use by compare.py.
#
# Usage:
#   bash scripts/check_compile.sh [EXPERIMENT_DIR] [OPT_LEVEL] [OUT_FILE]
#
# Defaults:
#   EXPERIMENT_DIR = data/downstream/juliet-test-suite-c/bin_subset_ceiling_O0_stripped_experiments
#   OPT_LEVEL      = O0
#   OUT_FILE        = /tmp/compile_check_O0.log
#
# Examples:
#   bash scripts/check_compile.sh
#   bash scripts/check_compile.sh data/downstream/juliet-test-suite-c/bin_subset_ceiling_O0_stripped_experiments O0
#   bash scripts/check_compile.sh data/downstream/juliet-test-suite-c/bin_subset_ceiling_O2_O2_stripped_experiments O2

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXPERIMENT_DIR="${1:-data/downstream/juliet-test-suite-c/bin_subset_ceiling_O0_stripped_experiments}"
OPT="${2:-O0}"
OUT_FILE="${3:-/tmp/compile_check_${OPT}.log}"
JSON_FILE="${OUT_FILE%.log}.json"

# Make path absolute if relative
if [[ "$EXPERIMENT_DIR" != /* ]]; then
    EXPERIMENT_DIR="$REPO_ROOT/$EXPERIMENT_DIR"
fi

TMP_ERRORS="$(mktemp)"
TMP_FAILS="$(mktemp)"
TMP_JSON_DATA="$(mktemp)"
trap 'rm -f "$TMP_ERRORS" "$TMP_FAILS" "$TMP_JSON_DATA"' EXIT

echo "Experiment : $EXPERIMENT_DIR"
echo "Opt level  : $OPT"
echo "Log file   : $OUT_FILE"
echo "JSON file  : $JSON_FILE"
echo ""

categorize_error() {
    local first="$1"
    local cat
    if   echo "$first" | grep -q "conflicting types"; then
        local func; func=$(echo "$first" | grep -oP "for '\K[^']+" 2>/dev/null || echo "?")
        cat="CONFLICT:$func"
    elif echo "$first" | grep -q "unknown type name"; then
        local typ; typ=$(echo "$first" | grep -oP "name '\K[^']+" 2>/dev/null || echo "?")
        cat="UNKNOWN_TYPE:$typ"
    elif echo "$first" | grep -q "invalid use of undefined type"; then
        local typ; typ=$(echo "$first" | grep -oP "type '\K[^']+" 2>/dev/null || echo "?")
        cat="UNDEF_STRUCT:$typ"
    elif echo "$first" | grep -q "storage size.*isn't known"; then
        local var; var=$(echo "$first" | grep -oP "of '\K[^']+" 2>/dev/null || echo "?")
        cat="STORAGE_SIZE:$var"
    elif echo "$first" | grep -q "too few arguments\|too many arguments"; then
        local func; func=$(echo "$first" | grep -oP "function '\K[^']+" 2>/dev/null || echo "?")
        cat="WRONG_ARGS:$func"
    elif echo "$first" | grep -q "request for member"; then
        cat="BAD_MEMBER"
    elif echo "$first" | grep -q "redefinition"; then
        local sym; sym=$(echo "$first" | grep -oP "of '\K[^']+" 2>/dev/null || echo "?")
        cat="REDEFINE:$sym"
    elif echo "$first" | grep -q "cast specifies"; then
        cat="BAD_CAST"
    elif echo "$first" | grep -q "undeclared"; then
        local sym; sym=$(echo "$first" | grep -oP "'\K[^']+" 2>/dev/null | head -1 || echo "?")
        cat="UNDECLARED:$sym"
    elif echo "$first" | grep -q "incomplete type"; then
        local typ; typ=$(echo "$first" | grep -oP "type '\K[^']+" 2>/dev/null || echo "?")
        cat="INCOMPLETE:$typ"
    elif echo "$first" | grep -q "expected"; then
        cat="SYNTAX_ERROR"
    else
        cat="OTHER:$(echo "$first" | cut -c1-70)"
    fi
    echo "$cat"
}

run_strategy() {
    local strategy="$1"
    local src_dir="$2"
    local s_pass=0 s_fail=0

    # Per-strategy error temp file
    local errs; errs="$(mktemp)"

    while IFS= read -r -d '' f; do
        local out
        out=$(gcc -fsyntax-only -w "$f" 2>&1) && {
            s_pass=$((s_pass + 1))
        } || {
            s_fail=$((s_fail + 1))
            local first
            first=$(echo "$out" | grep " error:" | head -1 | sed 's/.*error: //')
            local cat
            cat=$(categorize_error "$first")
            echo "$cat" >> "$errs"
            # Also log per-file detail to global fail log
            printf "FAIL\t%s\t%s/%s\n\t%s\n" \
                "$strategy" \
                "$(basename "$(dirname "$f")")" \
                "$(basename "$f")" \
                "$(echo "$first" | cut -c1-120)" >> "$TMP_FAILS"
        }
    done < <(find "$src_dir" -name "*.c" -print0 | sort -z)

    local s_total=$((s_pass + s_fail))
    local pct=0
    [ "$s_total" -gt 0 ] && pct=$(( s_pass * 100 / s_total ))

    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "  $strategy  |  PASS: $s_pass / $s_total  ($pct%)"
    echo ""
    echo "  Error breakdown (top 30):"
    sort "$errs" | uniq -c | sort -rn | head -30 | \
        awk '{printf "    %4d  %s\n", $1, $2}'
    echo "────────────────────────────────────────────────────────────"

    # Accumulate grand totals via temp file
    echo "$s_pass $s_total" >> "$TMP_ERRORS"

    # Write per-strategy error summary for JSON generation
    # Format: strategy|pass|total|cat1:count1,cat2:count2,...
    local errs_csv; errs_csv=$(sort "$errs" | uniq -c | sort -rn | awk '{printf "%s:%d,", $2, $1}' | sed 's/,$//')
    echo "${strategy}|${s_pass}|${s_total}|${errs_csv}" >> "$TMP_JSON_DATA"

    rm -f "$errs"
}

{
    echo "=========================================================="
    echo "  Compile check: $(basename "$EXPERIMENT_DIR")"
    echo "  Opt level: $OPT  |  $(date)"
    echo "=========================================================="

    found_any=0
    for strategy_dir in "$EXPERIMENT_DIR"/neural_*/; do
        [ -d "$strategy_dir" ] || continue
        strategy=$(basename "$strategy_dir")
        src_dir="$strategy_dir/$OPT/src"
        if [ ! -d "$src_dir" ]; then
            echo ""
            echo "  [SKIP] $strategy — src dir not found: $src_dir"
            continue
        fi
        found_any=1
        run_strategy "$strategy" "$src_dir"
    done

    if [ "$found_any" -eq 0 ]; then
        echo "  No neural_* strategy dirs found under $EXPERIMENT_DIR"
    fi

    # Grand total
    grand_pass=0; grand_total=0
    if [ -s "$TMP_ERRORS" ]; then
        while read -r p t; do
            grand_pass=$((grand_pass + p))
            grand_total=$((grand_total + t))
        done < "$TMP_ERRORS"
    fi

    grand_pct=0
    [ "$grand_total" -gt 0 ] && grand_pct=$(( grand_pass * 100 / grand_total ))

    echo ""
    echo "=========================================================="
    echo "  GRAND TOTAL  |  PASS: $grand_pass / $grand_total  ($grand_pct%)"
    echo "=========================================================="

    echo ""
    echo "──────────────── Per-file failure log ────────────────────"
    cat "$TMP_FAILS"

} 2>&1 | tee "$OUT_FILE"

# ── Write compile_errors.json ──────────────────────────────────────────────
python3 - "$TMP_JSON_DATA" "$JSON_FILE" "$OPT" <<'PYEOF'
import sys, json, re

data_file, json_file, opt = sys.argv[1], sys.argv[2], sys.argv[3]

strategies = {}
with open(data_file) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split('|')
        if len(parts) < 4:
            continue
        strat, pass_n, total_n, errs_csv = parts[0], int(parts[1]), int(parts[2]), parts[3]
        errors = {}
        for item in errs_csv.split(','):
            item = item.strip()
            if not item:
                continue
            # format is  category:count  but category may contain colons itself (e.g. CONFLICT:mbtowc)
            # last token is the count
            m = re.match(r'^(.*):(\d+)$', item)
            if m:
                errors[m.group(1)] = int(m.group(2))
        fail_n = total_n - pass_n
        # Aggregate conflict vs non-conflict failures
        conflict_n   = sum(v for k, v in errors.items() if k.startswith('CONFLICT:'))
        unknown_type = sum(v for k, v in errors.items() if k.startswith('UNKNOWN_TYPE:'))
        undef_struct = sum(v for k, v in errors.items() if k.startswith('UNDEF_STRUCT:'))
        other_n      = fail_n - conflict_n - unknown_type - undef_struct
        strategies[strat] = {
            'pass': pass_n,
            'total': total_n,
            'fail': fail_n,
            'compile_rate': round(pass_n / total_n, 4) if total_n > 0 else 0.0,
            'conflict_failures': conflict_n,
            'unknown_type_failures': unknown_type,
            'undef_struct_failures': undef_struct,
            'other_failures': other_n,
            'conflict_pct_of_failures': round(conflict_n / fail_n, 4) if fail_n > 0 else 0.0,
            'errors': errors,
        }

out = {'opt': opt, 'strategies': strategies}
with open(json_file, 'w') as f:
    json.dump(out, f, indent=2)
print(f'JSON written to: {json_file}')
PYEOF

echo ""
echo "Full log written to: $OUT_FILE"
echo "JSON summary written to: $JSON_FILE"
