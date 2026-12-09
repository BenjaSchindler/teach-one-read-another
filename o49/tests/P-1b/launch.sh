#!/bin/sh
# P-1b (P-1's file; the unit's name): launch one block as a transient user unit on card 1, from a copy of the driver that nobody edits.
#   sh launch.sh MODEL BLOCK LIMIT_SECONDS ACCUM CKPT STEPS TARGET [FITS]      (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
M=$1; B=$2; L=$3; A=$4; C=$5; S=$6; T=$7; F=${8:-}
test -n "$T"
mkdir -p "$H/results/logs"
AV=$(free -g | awk '/^Mem:/{print $7}')      # coordinator, 8 Dec 17:15: no launch with under 16 GB of host memory available (oomd killed a unit while it loaded)
test "$AV" -ge 16 || { echo "only $AV GB of host memory available: not launched"; exit 6; }
test ! -e "$H/results/logs/$M-$B.exit"
cp "$H/drive.sh" "$H/results/logs/$M-$B.sh"
systemd-run --user --unit="w4-p1b-$M-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=V17F_HOME="$H" \
  --setenv=V17_MODEL="$M" --setenv=V17_ACCUM="$A" --setenv=V17_CKPT="$C" --setenv=V17_STEPS="$S" --setenv=V17_TARGET="$T" --setenv=V17_FITS="$F" \
  /bin/bash -c "sh results/logs/$M-$B.sh $B > results/logs/$M-$B.log 2>&1; echo \$? > results/logs/$M-$B.exit"
date +%H:%M:%S
