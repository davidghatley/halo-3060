#!/usr/bin/env bash
# One measured run: takes the shared GPU lock (gpu_run), samples nvidia-smi every 500 ms for the whole
# run, and launches `halo launch sft <config> <overrides>` inside the halo:blackwell-1.3.0rc2 rootfs.
# usage: run_case.sh <name> <config path relative to the repo, or /proj/configs/...> [--key=value ...]
# Output: logs/<name>/{console.log,smi.csv,smi_apps.csv,cmd.txt,exit_code}
set -uo pipefail
INNER=0; [[ ${1:-} == --inner ]] && { INNER=1; shift; }
NAME=$1; CONFIG=$2; shift 2
PROJ=${PROJ:-$HOME/Projects/halo-3060}
OUT=$PROJ/logs/$NAME; mkdir -p "$OUT"
CKPT=/mnt/scratch/halo-3060/checkpoints/$NAME
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export GPU_RUN_MEM=${GPU_RUN_MEM:-32G}
CMD=(halo launch sft "$CONFIG" --report_to=none --output_dir="$CKPT" "$@")
if [[ ${INNER} == 0 ]]; then
  printf '%q ' "${CMD[@]}" > "$OUT/cmd.txt"; echo >> "$OUT/cmd.txt"
  echo "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF GPU_RUN_MEM=$GPU_RUN_MEM" >> "$OUT/cmd.txt"
fi

inner() {
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.sm \
             --format=csv,nounits -lms 500 > "$OUT/smi.csv" 2>/dev/null &
  s1=$!
  ( while :; do nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory --format=csv,noheader,nounits; sleep 1; done ) \
      > "$OUT/smi_apps.csv" 2>/dev/null &
  s2=$!
  date -Is > "$OUT/start"
  "$PROJ/scripts/run_in_rootfs.sh" "${CMD[@]}" > "$OUT/console.log" 2>&1
  rc=$?
  date -Is > "$OUT/end"
  kill $s1 $s2 2>/dev/null; wait $s1 $s2 2>/dev/null
  echo $rc > "$OUT/exit_code"
  return $rc
}
if (( INNER )); then inner; exit $?; fi
# --need: wait until ~10.5 GB of the 12 GB card is usable (an idle ComfyUI cache counts as usable).
exec ~/anime-pipeline/tools/gpu_run --need 10500 "$0" --inner "$NAME" "$CONFIG" "$@"
