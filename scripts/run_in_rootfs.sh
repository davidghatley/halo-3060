#!/usr/bin/env bash
# Run a command inside the extracted halo:blackwell-1.3.0rc2 rootfs with bubblewrap, standing in for
#   docker run --gpus all --ipc=host --shm-size=... -v <repo>:/workspace -w /workspace halo:blackwell <cmd>
# (Docker's data-root is on a full root disk here and moving it needs sudo; see RESULTS.md.)
#
# What it reproduces from `docker run --gpus all` + the NVIDIA CDI spec on this host:
#   - the image's ENV, WORKDIR /workspace and ENTRYPOINT /opt/nvidia/nvidia_entrypoint.sh
#   - /dev/nvidia{0,ctl,-uvm,-uvm-tools,-modeset} device nodes
#   - the host driver's compute/utility libraries and nvidia-smi, mounted under /usr/local/nvidia
#     (already on the image's LD_LIBRARY_PATH and PATH)
#   - host IPC namespace (bwrap does not unshare IPC), a tmpfs /dev/shm, user mapped to uid 0
# usage: run_in_rootfs.sh <command...>     env: ROOTFS, REPO, DATA (all have defaults)
set -euo pipefail
ROOTFS=${ROOTFS:-/mnt/work/halo-3060/rootfs}
REPO=${REPO:-/mnt/scratch/halo-3060/src}
DATA=${DATA:-/mnt/scratch/halo-3060}
PROJ=${PROJ:-$HOME/Projects/halo-3060}
CFG=${IMAGE_CONFIG:-$PROJ/env/image_config.json}

args=(--bind "$ROOTFS" / --proc /proc --dev /dev --tmpfs /dev/shm --ro-bind /sys /sys
      --unshare-user --uid 0 --gid 0 --unshare-pid --unshare-uts --hostname halo --die-with-parent
      --ro-bind /etc/resolv.conf /etc/resolv.conf
      --bind "$REPO" /workspace --bind "$DATA" "$DATA" --bind "$PROJ" /proj)
for d in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
  args+=(--dev-bind "$d" "$d")
done
# Driver libraries the CDI spec mounts for the compute + utility capabilities (NVIDIA_DRIVER_CAPABILITIES).
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
L=/usr/local/nvidia/lib64
for lib in libcuda libcudadebugger libnvidia-ml libnvidia-ptxjitcompiler libnvidia-nvvm libnvidia-gpucomp \
           libnvidia-allocator libnvidia-cfg libnvidia-tileiras libnvidia-pkcs11 libnvidia-pkcs11-openssl3 \
           libnvidia-opticalflow libnvcuvid libnvidia-encode; do
  f=/usr/lib/$lib.so.$DRV
  [[ -e $f ]] && args+=(--ro-bind "$f" "$L/$lib.so.$DRV")
done
[[ -e /usr/lib/libnvidia-nvvm70.so.4 ]] && args+=(--ro-bind /usr/lib/libnvidia-nvvm70.so.4 "$L/libnvidia-nvvm70.so.4")
for b in nvidia-smi nvidia-debugdump; do args+=(--ro-bind /usr/bin/$b /usr/local/nvidia/bin/$b); done

# soname links, as the CDI create-symlinks hook makes (created once inside the rootfs dir)
mkdir -p "$ROOTFS$L" "$ROOTFS/usr/local/nvidia/bin"
for s in libcuda.so.1:libcuda.so.$DRV libcuda.so:libcuda.so.1 libnvidia-ml.so.1:libnvidia-ml.so.$DRV \
         libnvidia-ml.so:libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1:libnvidia-ptxjitcompiler.so.$DRV \
         libnvidia-nvvm.so.4:libnvidia-nvvm.so.$DRV libcudadebugger.so.1:libcudadebugger.so.$DRV \
         libnvidia-gpucomp.so:libnvidia-gpucomp.so.$DRV libnvidia-tileiras.so:libnvidia-tileiras.so.$DRV \
         libnvidia-allocator.so.1:libnvidia-allocator.so.$DRV libnvidia-cfg.so.1:libnvidia-cfg.so.$DRV \
         libnvcuvid.so.1:libnvcuvid.so.$DRV libnvidia-encode.so.1:libnvidia-encode.so.$DRV; do
  ln -sfn "${s#*:}" "$ROOTFS$L/${s%%:*}"
done

# image ENV, then run-specific additions (HF caches on the data drive, like the docs' docker run)
mapfile -t envs < <(python3 -I -c 'import json,sys; [print(e) for e in json.load(open(sys.argv[1]))["config"]["Env"]]' "$CFG")
args+=(--clearenv --setenv HOME /root --setenv USER root --setenv TERM "${TERM:-xterm}")
for e in "${envs[@]}"; do args+=(--setenv "${e%%=*}" "${e#*=}"); done
args+=(--setenv HF_HOME "$DATA/hf" --setenv HF_DATASETS_CACHE "$DATA/hf/datasets"
       --setenv TMPDIR "$DATA/tmp" --setenv HALO_DATA_ROOT "$DATA"
       --setenv NVIDIA_DRIVER_VERSION "$DRV")
for v in PYTORCH_CUDA_ALLOC_CONF WANDB_MODE HF_HUB_OFFLINE HF_DATASETS_OFFLINE CUDA_VISIBLE_DEVICES; do
  [[ -n ${!v:-} ]] && args+=(--setenv "$v" "${!v}")
done
mkdir -p "$DATA/hf" "$DATA/tmp"
exec bwrap "${args[@]}" --chdir /workspace /opt/nvidia/nvidia_entrypoint.sh "$@"
