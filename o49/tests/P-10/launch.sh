#!/bin/sh
# P-10: launch one block as a transient user unit on one card, from a copy of the driver that nobody edits.
#   sh launch.sh BLOCK LIMIT_SECONDS CARD [SFITS]        (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2; C=$3; SF=${4:-S_0,S_1}
mkdir -p "$H/results/logs"
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w2-p10-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES="$C" --setenv=P10_HOME="$H" --setenv=P10_SFITS="$SF" \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
