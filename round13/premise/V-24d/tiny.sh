#!/bin/sh
# V-24d, CPU code test on the CPU test runs of V-24 (`c`), V-24b (`b`) and V-24c (`c`): random four-layer models, worlds
# 96 and 97. Nothing of it is a result. Everything goes to results/tiny_<RUN>_* (nothing is deleted).   sh tiny.sh RUN [BLOCK ...]
set -e -o pipefail
cd "$(dirname "$0")"
test -n "$1"
export V17_TINY=$1 CUDA_VISIBLE_DEVICES= V24D_WORLDS=96,97
shift
BLOCKS=${*:-code p1q2 p1q4 p1r3 rot p2q4 p2r3 end}
for B in $BLOCKS; do sh drive.sh $B; done
echo "tiny $V17_TINY exit 0"
