#!/usr/bin/env bash
# Full Taobao_Action preprocessing with the guide's arguments. Usage: run_preprocess.sh REPO_ROOT OUT_ROOT
set -euo pipefail
REPO="$1"; OUT="$2"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/preprocess.log"
date -Is > "$OUT/logs/preprocess.start"
set +e
timeout 8h "$REPO/.venv/bin/python" -I "$REPO/research/data/Taobao/preprocess_Taobao_seq_action.py" \
  --data_dir "$REPO/data/Taobao/Taobao" \
  --output_dir "$OUT/preprocessed/Taobao_Action" \
  --min_user_interactions 10 --min_feat_count 2 \
  --train_ratio 0.8 --valid_ratio 0.1 --test_ratio 0.1 \
  --n_user_parts 32 --train_blocks 32 --valid_blocks 8 --test_blocks 8 \
  --behavior_label_window_seconds 86400 > "$LOG" 2>&1
rc=$?
set -e
echo "exit=$rc end=$(date -Is)" >> "$LOG"
exit $rc
