#!/usr/bin/env bash
# One serial DAGTrue run following brief.md.
# Usage: run_one.sh REPO_ROOT DATA_ROOT CFG OUT SEED GPU TIMEOUT
#   DATA_ROOT: parent dir containing Taobao_Action (independent writable copy)
#   CFG, OUT : fresh absolute paths (CFG must not exist)
set -euo pipefail
REPO="$1"; DATA_ROOT="$2"; CFG="$3"; OUT="$4"; SEED="$5"; GPU="$6"; LIMIT="$7"
PY="$REPO/.venv/bin/python"
mkdir -p "$OUT"
cd "$REPO"
"$PY" -I research/prepare_native_config.py --dataset taobao \
  --data-root "$DATA_ROOT" --output "$CFG" --model-root "$OUT"
# Keep the selected checkpoint for delivery/SHA-256 (historical entry deletes it
# after Test by default). Only artifact retention changes; model/training unchanged.
"$PY" -I - "$CFG" <<'EOF'
import json, sys, yaml
from pathlib import Path
cfg = Path(sys.argv[1])
m = yaml.safe_load((cfg / "model_config.yaml").read_text())
m["Base"]["keep_checkpoint"] = True
(cfg / "model_config.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
p = json.loads((cfg / "provenance.json").read_text())
p["changes"].append("Base.keep_checkpoint=true (retain selected checkpoint after Test; T003 delivery)")
(cfg / "provenance.json").write_text(json.dumps(p, indent=2))
EOF
{
  echo "start=$(date -Is)"; echo "seed=$SEED gpu=$GPU limit=$LIMIT"
  echo "cmd=CUDA_VISIBLE_DEVICES=$GPU python research/run_expid.py --config $CFG --expid DAGTrue_S${SEED} --gpu 0"
} > "$OUT/run_meta.txt"
set +e
CUDA_VISIBLE_DEVICES="$GPU" timeout "$LIMIT" "$PY" research/run_expid.py \
  --config "$CFG" --expid "DAGTrue_S${SEED}" --gpu 0 > "$OUT/stdout.log" 2>&1
rc=$?
set -e
echo "exit=$rc end=$(date -Is)" >> "$OUT/run_meta.txt"
exit $rc
