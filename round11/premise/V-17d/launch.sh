#!/bin/sh
# V-17d: launch one block as a transient user unit on card 1, from a copy of the driver that nobody edits.
#   sh launch.sh BLOCK LIMIT_SECONDS      (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w4-v17d-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=V17D_HOME="$H" \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
