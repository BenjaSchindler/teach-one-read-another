#!/bin/sh
# V-24c, CPU code test on the CPU test runs of V-24 (`c`) and V-24b (`b`): random four-layer models (widths: 2B 64,
# 4B 96, Olmo 80, granite 96, gemma 64), worlds 96 and 97. Nothing of it is a result. Everything goes to
# results/tiny_<RUN>_* (nothing is deleted).     sh tiny.sh RUN [BLOCK ...]
set -e -o pipefail
cd "$(dirname "$0")"
test -n "$1"
export V17_TINY=$1 CUDA_VISIBLE_DEVICES= V24C_WORLDS=96,97
shift
BLOCKS=${*:-sets send o7 maps_o7 o7V o7T four maps3 ceil r3 maps_r3 r3V r3T g2 maps_g2 g2V g2T end}
for B in $BLOCKS; do sh drive.sh $B; done
echo "tiny $V17_TINY exit 0"
