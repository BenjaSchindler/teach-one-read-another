#!/bin/sh
# P-5c (P-5b's launcher): launch one block as a transient user unit on one card, from a copy of the driver that nobody edits.
#   sh launch.sh BLOCK LIMIT_SECONDS CARD [WORLD] [STEPS]      (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2; C=$3; W=${4:-9}; S=${5:-816}
mkdir -p "$H/results/logs"
N="$B-w$W"                                 # P-5c (P-5b's launcher): the files and the unit carry the world, one set per cell
test ! -e "$H/results/logs/$N.exit"
cp "$H/drive.sh" "$H/results/logs/$N.sh"
systemd-run --user --unit="w3-p5c-$N" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES="$C" --setenv=P5_HOME="$H" \
  --setenv=P5_WORLD="$W" --setenv=P5_STEPS="$S" \
  /bin/bash -c "sh results/logs/$N.sh $B > results/logs/$N.log 2>&1; echo \$? > results/logs/$N.exit"
date +%H:%M:%S
