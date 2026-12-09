#!/bin/sh
# V-17h: launch one block as a transient user unit on card 0, from a copy of the driver that nobody edits.
#   sh launch.sh BLOCK LIMIT_SECONDS [ACCUM] [CKPT] [STEPS] [TARGET] [CONFIGS]     (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2; A=${3:-1}; C=${4:-0}; S=${5:-816}; T=${6:-0}; G=${7:-c1,c2,c4,c8,n8,n16}
mkdir -p "$H/results/logs" "$H/results/q9"
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w1-v17h-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=V17H_HOME="$H" \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --setenv=V17_ACCUM="$A" --setenv=V17_CKPT="$C" --setenv=V17_STEPS="$S" --setenv=V17_TARGET="$T" --setenv=V17_CONFIGS="$G" --setenv=V17_NOPAD="${V17_NOPAD:-0}" --setenv=V17_BS="${V17_BS:-64,32,48,16}" --setenv=V17_WORLDS="${V17_WORLDS:-4}" \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
