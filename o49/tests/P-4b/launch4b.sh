#!/bin/sh
# P-4b: launch one card block as a transient user unit on card 1, from a copy of the driver.   sh launch4b.sh BLOCK LIMIT_SECONDS
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2
test -n "$L"
mkdir -p "$H/results/logs"
AV=$(free -g | awk '/^Mem:/{print $7}')      # coordinator, 8 Dec 17:15: no launch with under 16 GB of host memory available (oomd killed a unit while it loaded)
test "$AV" -ge 16 || { echo "only $AV GB of host memory available: not launched"; exit 6; }
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive4b.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w4-p4b-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=V17F_HOME="$H" \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
