#!/bin/sh
# V-23: launch one card block as a transient user unit on card 1, from a copy of the driver.   sh launch23.sh BLOCK LIMIT_SECONDS
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2
test -n "$L"
mkdir -p "$H/results/logs"
AV=$(free -g | awk '/^Mem:/{print $7}')      # coordinator, 8 Dec 17:15: no launch with under 16 GB of host memory available (oomd killed a unit while it loaded)
test "$AV" -ge 16 || { echo "only $AV GB of host memory available: not launched"; exit 6; }
DF=$(df --output=avail -BG "$H" | tail -n 1 | tr -dc 0-9)      # coordinator, 8 Dec 17:46: 10 GB of disk free before a fit
test "$DF" -ge 10 || { echo "only $DF GB of disk free: not launched"; exit 7; }
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive23.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w4-v23-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=V17F_HOME="$H" \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
