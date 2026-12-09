#!/bin/sh
# P-11: launch one block as a transient user unit on one card, from a copy of the driver that nobody edits.
#   sh launch.sh BLOCK LIMIT_SECONDS CARD [FITS] [REFIT]        (after the claim line, the re-read and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
B=$1; L=$2; C=$3; F=${4:-Va_0,Va_1,Vb_0,Vb_1,Rb_0,bare}; R=${5:-}
mkdir -p "$H/results/logs"
test ! -e "$H/results/logs/$B.exit"
cp "$H/drive.sh" "$H/results/logs/$B.sh"
systemd-run --user --unit="w2-p11-$B" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES="$C" --setenv=P11_HOME="$H" --setenv=P11_FITS="$F" --setenv="P11_REFIT=$R" \
  /bin/bash -c "sh results/logs/$B.sh $B > results/logs/$B.log 2>&1; echo \$? > results/logs/$B.exit"
date +%H:%M:%S
