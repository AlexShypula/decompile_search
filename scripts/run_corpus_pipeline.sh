#!/usr/bin/env bash
# Parallel driver: 4 workers x 2 GPUs each,
# 24 binaries total.
# Re-generate with: python scripts/generate_corpus_configs.py ...
#
# Usage:
#   bash scripts/run_corpus_pipeline.sh             # run all stages in parallel
#   bash scripts/run_corpus_pipeline.sh rerank      # single stage on all, parallel

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${1:-}"

echo "=== Launching 4 parallel workers (2 GPUs each) ==="
echo "Stage: ${STAGE:-all}"
echo ""

echo "Starting worker 0 (GPUs 0,1)..."
bash "$SCRIPT_DIR/run_corpus_pipeline_worker0.sh" ${STAGE:-} > "$SCRIPT_DIR/../logs/corpus_worker0.log" 2>&1 &
PID0=$!
echo "  PID=$PID0"

echo "Starting worker 1 (GPUs 2,3)..."
bash "$SCRIPT_DIR/run_corpus_pipeline_worker1.sh" ${STAGE:-} > "$SCRIPT_DIR/../logs/corpus_worker1.log" 2>&1 &
PID1=$!
echo "  PID=$PID1"

echo "Starting worker 2 (GPUs 4,5)..."
bash "$SCRIPT_DIR/run_corpus_pipeline_worker2.sh" ${STAGE:-} > "$SCRIPT_DIR/../logs/corpus_worker2.log" 2>&1 &
PID2=$!
echo "  PID=$PID2"

echo "Starting worker 3 (GPUs 6,7)..."
bash "$SCRIPT_DIR/run_corpus_pipeline_worker3.sh" ${STAGE:-} > "$SCRIPT_DIR/../logs/corpus_worker3.log" 2>&1 &
PID3=$!
echo "  PID=$PID3"

echo ""
echo "Waiting for 4 workers to finish..."
FAIL=0
wait $PID0 || { echo "Worker 0 FAILED (exit $?)"; FAIL=1; }
wait $PID1 || { echo "Worker 1 FAILED (exit $?)"; FAIL=1; }
wait $PID2 || { echo "Worker 2 FAILED (exit $?)"; FAIL=1; }
wait $PID3 || { echo "Worker 3 FAILED (exit $?)"; FAIL=1; }

if [[ $FAIL -eq 0 ]]; then
    echo "=== All workers completed successfully ==="
else
    echo "=== Some workers FAILED — check logs under logs/corpus_worker*.log ==="
    exit 1
fi
