#!/bin/sh
# V-24c: launch one card block as a transient user unit on card 0, from a copy of the driver that nobody edits.
#   sh launch.sh BLOCK LIMIT_SECONDS      (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2
test -n "$L"
mkdir -p "$H/results/logs"
AV=$(free -g | awk '/^Mem:/{print $7}')
test "$AV" -ge 16 || { echo "only $AV GB of host memory available: not launched"; exit 6; }
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w1-v24c-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=V24C_HOME="$H" \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
