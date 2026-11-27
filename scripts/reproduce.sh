#!/usr/bin/env bash
# Reproduce the RTX 3060 12 GB measurements. Each case takes the shared GPU lock on its own, so other
# jobs on this machine can run between cases. Setup (once):
#   python3 -I scripts/fetch_rootfs.py blackwell-1.3.0rc2 /mnt/work/halo-3060/rootfs /mnt/work/halo-3060/fetch-state
#   git clone https://github.com/whitecircle/halo /mnt/scratch/halo-3060/src && git -C ... checkout v1.3.0rc2
#   HF_HOME=/mnt/scratch/halo-3060/hf uv run --no-project --with huggingface_hub python scripts/download_hf.py
# On a normal Docker host, the equivalent of each case is
#   docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v $PWD:/workspace -w /workspace \
#     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2 \
#     halo launch sft <config> --report_to=none <overrides>
# usage: reproduce.sh [case ...]   (default: all cases, in order)
set -uo pipefail
cd "${PROJ:-$(dirname "$0")/..}"
Q=examples/sft/qwen3/qwen3-4b-ultrachat-qlora.yaml
L=examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
COMMON=(--eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_mfu_diagnostics=true)

case_args() {
  case $1 in
    qlora-shipped)   echo "$Q --max_steps=20" ;;
    qlora-ga1-300)   echo "$Q --gradient_accumulation_steps=1 --max_steps=300" ;;
    qlora-sdpa-ga1)  echo "$Q --gradient_accumulation_steps=1 --max_steps=60 --attn_implementation=sdpa" ;;
    lora-shipped)    echo "$L --max_steps=2" ;;
    lora-bs1)        echo "$L --per_device_train_batch_size=1 --per_device_eval_batch_size=1 --gradient_accumulation_steps=16 --max_steps=3" ;;
    # same data slice and step count as issue #238 (--dataset_ratio=0.02, 6 steps), for a loss comparison
    qlora-238match)  echo "$Q --dataset_ratio=0.02 --max_steps=6" ;;
    lora-12gb-238match) echo "/proj/configs/qwen3-4b-ultrachat-lora-12gb.yaml --dataset_ratio=0.02 --max_steps=6" ;;
    lora-12gb)       echo "/proj/configs/qwen3-4b-ultrachat-lora-12gb.yaml --max_steps=20" ;;
    qlora-flce-238match) echo "/proj/configs/qwen3-4b-ultrachat-qlora-flce.yaml --dataset_ratio=0.02 --max_steps=6" ;;
    *) echo "unknown case $1" >&2; return 1 ;;
  esac
}
CASES=("$@"); (( ${#CASES[@]} )) || CASES=(qlora-shipped lora-shipped lora-bs1 qlora-ga1-300)
for c in "${CASES[@]}"; do
  read -r -a a <<<"$(case_args "$c")" || exit 1
  echo "=== $c: ${a[*]} ${COMMON[*]}"
  scripts/run_case.sh "$c" "${a[@]}" "${COMMON[@]}"
  echo "=== $c exit $?"
  python3 -I scripts/analyze.py "logs/$c" > /dev/null || true
done
