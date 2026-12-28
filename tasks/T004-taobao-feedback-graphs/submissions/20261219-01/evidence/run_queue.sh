#!/usr/bin/env bash
# T004 run queue. Usage: run_queue.sh JOBFILE MAXPAR LIMIT_SECONDS
# JOBFILE lines: NAME STRUCT SEED BLOCKS_LIMIT
set -u; declare -A PIDGPU=() USED=()
REPO="${T004_REPO:?set T004_REPO to the repository root}"
PY="$REPO/.venv/bin/python"; S="$REPO/runs_local/T004/scripts"
SRC="$REPO/runs_local/T004/preprocessed_causal/Taobao_Action"
HIST="$REPO/configs/research/config_rankmixer_structure_ablation_dag"
JOBS="$1"; MAXPAR="$2"; LIMIT="$3"
RUNS="$REPO/runs_local/T004/runs"; REMOTE="$REPO/remote_results/T004/runs"
mkdir -p "$RUNS" "$REMOTE"

pick_gpu() {
  # GPU with most free memory not already used by this queue
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | while IFS=, read -r i f; do
    i=${i// /}; if [ -z "${USED[$i]:-}" ] && [ "${f// /}" -gt 30000 ]; then echo "$i"; break; fi; done
}
run_one() {
  local name=$1 struct=$2 seed=$3 lim=$4 gpu=$5 R="$RUNS/$1"
  mkdir -p "$R/out"
  {
    echo "start=$(date -u +%FT%T+00:00)"; echo "struct=$struct seed=$seed blocks_limit=$lim gpu=$gpu limit=${LIMIT}s"
  } > "$R/out/run_meta.txt"
  "$PY" -I "$S/prep_run_data.py" "$SRC" "$R/data/Taobao_Action" "$lim" &&
  expid=$("$PY" -I "$S/build_run_config.py" "$REPO" "$HIST/model_config.yaml" "$HIST/dataset_config.yaml" "$struct" "$seed" "$R/data" "$R/out" "$R/config") || { echo "exit=prep_failed" >> "$R/out/run_meta.txt"; return; }
  echo "cmd=CUDA_VISIBLE_DEVICES=$gpu python research/run_expid.py --config $R/config --expid $expid --gpu 0" >> "$R/out/run_meta.txt"
  ( cd "$REPO" && CUDA_VISIBLE_DEVICES=$gpu timeout "$LIMIT" "$PY" research/run_expid.py --config "$R/config" --expid "$expid" --gpu 0 > "$R/out/stdout.log" 2>&1 )
  local rc=$?
  echo "exit=$rc end=$(date -u +%FT%T+00:00)" >> "$R/out/run_meta.txt"
  # archive (exclude hard-linked parquet; keep metadata written by the runner)
  mkdir -p "$REMOTE/$name"
  cp -r "$R/config" "$R/out" "$REMOTE/$name/" 2>/dev/null
  mkdir -p "$REMOTE/$name/data_meta"; cp "$R/data/Taobao_Action/"*.json "$REMOTE/$name/data_meta/" 2>/dev/null
  echo "$name rc=$rc" >> "$RUNS/queue_done.txt"
}

while read -r name struct seed lim; do
  [ -z "${name:-}" ] && continue
  if grep -q "^$name rc=0$" "$RUNS/queue_done.txt" 2>/dev/null; then continue; fi
  if [ -e "$RUNS/$name" ]; then mv "$RUNS/$name" "$RUNS/${name}.failed_$(date +%s)"; fi
  while :; do
    for p in ${PIDGPU[@]+"${!PIDGPU[@]}"}; do if ! kill -0 "$p" 2>/dev/null; then unset "USED[${PIDGPU[$p]}]"; unset "PIDGPU[$p]"; fi; done
    if [ "${#PIDGPU[@]}" -lt "$MAXPAR" ]; then g=$(pick_gpu); [ -n "$g" ] && break; fi
    sleep 20
  done
  USED[$g]=1; run_one "$name" "$struct" "$seed" "$lim" "$g" & PIDGPU[$!]=$g
  echo "$(date -u +%T) launched $name on gpu $g" >> "$RUNS/queue.log"
  sleep 60   # stagger startup (feature metadata init)
done < "$JOBS"
wait
echo "$(date -u +%T) queue finished" >> "$RUNS/queue.log"
