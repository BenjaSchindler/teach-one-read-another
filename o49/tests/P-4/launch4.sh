#!/bin/sh
# P-4: launch one block as a transient user unit on card 1, from a copy of the driver.   sh launch4.sh BLOCK LIMIT_SECONDS ACCUM [FITS] [PARTS]
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2; A=$3; F=${4:-}; P=${5:-2,4}
N=$(echo "$B" | tr ':' '-')
test -n "$A"
mkdir -p "$H/results/logs"
AV=$(free -g | awk '/^Mem:/{print $7}')      # coordinator, 8 Dec 17:15: no launch with under 16 GB of host memory available (oomd killed a unit while it loaded)
test "$AV" -ge 16 || { echo "only $AV GB of host memory available: not launched"; exit 6; }
test ! -e "$H/results/logs/$N.exit"
cp "$H/drive4.sh" "$H/results/logs/$N.sh"
systemd-run --user --unit="w4-p4-$N" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=V17F_HOME="$H" \
  --setenv=V17_ACCUM="$A" --setenv=V17_FITS="$F" --setenv=V17_PARTS="$P" \
  /bin/bash -c "sh results/logs/$N.sh $B > results/logs/$N.log 2>&1; echo \$? > results/logs/$N.exit"
date +%H:%M:%S
