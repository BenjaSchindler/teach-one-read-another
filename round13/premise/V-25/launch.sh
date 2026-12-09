#!/bin/sh
# V-25: launch one stage as a transient user unit on one card.   sh launch.sh NAME LIMIT_SECONDS CARD "python args"
#   (after the claim line, the re-read of the card file and the card reading)
set -e
H=$(cd "$(dirname "$0")" && pwd)
N=$1; L=$2; C=$3; A=$4
mkdir -p "$H/results/logs"
test ! -e "$H/results/logs/$N.exit"
systemd-run --user --unit="w3-v25-$N" --collect -p RuntimeMaxSec="$L" --working-directory="$H" --setenv=CUDA_VISIBLE_DEVICES="$C" \
  --setenv=V17_MODEL=q4 --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 --setenv=TOKENIZERS_PARALLELISM=false \
  /bin/bash -c "python $A > results/logs/$N.log 2>&1; echo \$? > results/logs/$N.exit"
date +%H:%M:%S
