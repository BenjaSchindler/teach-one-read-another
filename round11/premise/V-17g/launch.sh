#!/bin/sh
# V-17g (V-17f's file; the unit's name): launch one block of one model as a transient user unit on card 1, from a copy of the driver that nobody edits.
#   sh launch.sh MODEL BLOCK LIMIT_SECONDS [ACCUM] [STEPS] [TARGET]      (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
M=$1; B=$2; L=$3; A=${4:-1}; S=${5:-816}; T=${6:-0}
mkdir -p "$H/results/logs"
test ! -e "$H/results/logs/$M-$B.exit"
cp "$H/drive.sh" "$H/results/logs/$M-$B.sh"
systemd-run --user --unit="w4-v17g-$M-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=V17F_HOME="$H" \
  --setenv=V17_MODEL="$M" --setenv=V17_ACCUM="$A" --setenv=V17_STEPS="$S" --setenv=V17_TARGET="$T" \
  /bin/bash -c "sh results/logs/$M-$B.sh $B > results/logs/$M-$B.log 2>&1; echo \$? > results/logs/$M-$B.exit"
date +%H:%M:%S
