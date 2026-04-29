#!/bin/bash

# DRY RUN - Bidirectional sync script for test_experiments data
# Syncs all 3 servers, using vivace as the canonical source
#
# This shows what WOULD be transferred without actually doing it.
#
# What gets transferred:
# ----------------------
# PHASE 1 (Pull to vivace):
#   presto  -> vivace: Files that exist on presto but NOT on vivace
#   allegro -> vivace: Files that exist on allegro but NOT on vivace
#   (vivace files are NEVER overwritten)
#
# PHASE 2 (Push from vivace):
#   vivace -> presto:  Files on vivace that are newer OR don't exist on presto
#   vivace -> allegro: Files on vivace that are newer OR don't exist on allegro
#
# End result: All 3 servers have identical data, vivace wins conflicts

set -e

USER="shypula"
# BASE_DIR="decompile_search_workspace/exebench_mining/test_experiments"
BASE_DIR="decompile_search_workspace/exebench_mining/post_rebuttal_experiments"
SSH_KEY="/workspaces/decompile_search/ssh_key"
# SSH_CMD="ssh -i ${SSH_KEY}"
SSH_CMD="ssh"  # Using password auth since key has libcrypto error

# Paths - vivace is local, others are remote
VIVACE_PATH="/data0/${USER}/${BASE_DIR}/"
PRESTO_PATH="/data0/${USER}/${BASE_DIR}/"
ALLEGRO_PATH="/data4/${USER}/${BASE_DIR}/"

# Temp files for conflict detection
VIVACE_FILES=$(mktemp)
PRESTO_FILES=$(mktemp)
ALLEGRO_FILES=$(mktemp)
trap "rm -f $VIVACE_FILES $PRESTO_FILES $ALLEGRO_FILES" EXIT

# Options with -n for dry run
PULL_OPTS="-avzhn --progress --ignore-existing"
# PUSH_OPTS="-avzhn --progress --update"
PUSH_OPTS="-avzhn --progress"

echo "============================================"
echo "DRY RUN - Full bidirectional sync"
echo "(vivace as primary)"
echo "============================================"
echo ""
echo "NOTE: This is a dry run. No files will be transferred."
echo ""

# --- CONFLICT DETECTION ---
echo "=== Detecting potential conflicts ==="
echo ""
echo "Listing files on each server..."

# Get file lists (relative paths, files only)
if [ -d "$VIVACE_PATH" ]; then
    find "$VIVACE_PATH" -type f -printf '%P\n' 2>/dev/null | sort > "$VIVACE_FILES"
    echo "  vivace: $(wc -l < "$VIVACE_FILES") files"
else
    echo "  vivace: directory does not exist yet"
    touch "$VIVACE_FILES"
fi

${SSH_CMD} ${USER}@presto.seas.upenn.edu "find ${PRESTO_PATH} -type f -printf '%P\n' 2>/dev/null" | sort > "$PRESTO_FILES"
echo "  presto: $(wc -l < "$PRESTO_FILES") files"

${SSH_CMD} ${USER}@allegro.seas.upenn.edu "find ${ALLEGRO_PATH} -type f -printf '%P\n' 2>/dev/null" | sort > "$ALLEGRO_FILES"
echo "  allegro: $(wc -l < "$ALLEGRO_FILES") files"

echo ""
echo "--- Files on BOTH vivace and presto (vivace version will be kept): ---"
comm -12 "$VIVACE_FILES" "$PRESTO_FILES" | head -20
VIVACE_PRESTO_CONFLICTS=$(comm -12 "$VIVACE_FILES" "$PRESTO_FILES" | wc -l)
if [ "$VIVACE_PRESTO_CONFLICTS" -gt 20 ]; then
    echo "  ... and $((VIVACE_PRESTO_CONFLICTS - 20)) more"
fi
echo "  Total: $VIVACE_PRESTO_CONFLICTS files"

echo ""
echo "--- Files on BOTH vivace and allegro (vivace version will be kept): ---"
comm -12 "$VIVACE_FILES" "$ALLEGRO_FILES" | head -20
VIVACE_ALLEGRO_CONFLICTS=$(comm -12 "$VIVACE_FILES" "$ALLEGRO_FILES" | wc -l)
if [ "$VIVACE_ALLEGRO_CONFLICTS" -gt 20 ]; then
    echo "  ... and $((VIVACE_ALLEGRO_CONFLICTS - 20)) more"
fi
echo "  Total: $VIVACE_ALLEGRO_CONFLICTS files"

echo ""
echo "--- Files on BOTH presto and allegro but NOT vivace (presto version will be used): ---"
comm -12 "$PRESTO_FILES" "$ALLEGRO_FILES" | comm -23 - "$VIVACE_FILES" | head -20
PRESTO_ALLEGRO_ONLY=$(comm -12 "$PRESTO_FILES" "$ALLEGRO_FILES" | comm -23 - "$VIVACE_FILES" | wc -l)
if [ "$PRESTO_ALLEGRO_ONLY" -gt 20 ]; then
    echo "  ... and $((PRESTO_ALLEGRO_ONLY - 20)) more"
fi
echo "  Total: $PRESTO_ALLEGRO_ONLY files"

echo ""
echo "--- Files ONLY on vivace: ---"
comm -23 "$VIVACE_FILES" <(cat "$PRESTO_FILES" "$ALLEGRO_FILES" | sort -u) | wc -l
echo ""
echo "--- Files ONLY on presto: ---"
comm -23 "$PRESTO_FILES" <(cat "$VIVACE_FILES" "$ALLEGRO_FILES" | sort -u) | wc -l
echo ""
echo "--- Files ONLY on allegro: ---"
comm -23 "$ALLEGRO_FILES" <(cat "$VIVACE_FILES" "$PRESTO_FILES" | sort -u) | wc -l

echo ""
echo "============================================"
echo ""

# --- PULL PHASE ---
echo "=== PHASE 1: Pull to vivace ==="

echo ""
echo "[1/4] Pulling from presto -> vivace..."
echo "      Remote: ${USER}@presto:${PRESTO_PATH}"
echo "      Local:  ${VIVACE_PATH}"
echo ""

rsync ${PULL_OPTS} -e "${SSH_CMD}" \
    ${USER}@presto.seas.upenn.edu:${PRESTO_PATH} \
    ${VIVACE_PATH}

echo ""
echo "[2/4] Pulling from allegro -> vivace..."
echo "      Remote: ${USER}@allegro:${ALLEGRO_PATH}"
echo "      Local:  ${VIVACE_PATH}"
echo ""

rsync ${PULL_OPTS} -e "${SSH_CMD}" \
    ${USER}@allegro.seas.upenn.edu:${ALLEGRO_PATH} \
    ${VIVACE_PATH}

# --- PUSH PHASE ---
echo ""
echo "=== PHASE 2: Push from vivace ==="

echo ""
echo "[3/4] Pushing vivace -> presto..."
echo "      Local:  ${VIVACE_PATH}"
echo "      Remote: ${USER}@presto:${PRESTO_PATH}"
echo ""

rsync ${PUSH_OPTS} -e "${SSH_CMD}" \
    ${VIVACE_PATH} \
    ${USER}@presto.seas.upenn.edu:${PRESTO_PATH}

echo ""
echo "[4/4] Pushing vivace -> allegro..."
echo "      Local:  ${VIVACE_PATH}"
echo "      Remote: ${USER}@allegro:${ALLEGRO_PATH}"
echo ""

rsync ${PUSH_OPTS} -e "${SSH_CMD}" \
    ${VIVACE_PATH} \
    ${USER}@allegro.seas.upenn.edu:${ALLEGRO_PATH}

echo ""
echo "============================================"
echo "DRY RUN complete!"
echo "Run sync_experiments_bidirectional.sh to actually transfer."
echo "============================================"