#!/bin/sh
# V-21: one block per call, each process after the other on one card.   sh drive.sh BLOCK
#   smoke   before the freeze, nothing scored: the implementation checks on the real model, then every arm on the
#           dev items (known facts whose subject has 8 or 9 tokens; never in group W)
#   main    the readings: W (with its selection), FV, FJ, C
#   W | FV | FJ | C   one group alone
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 V17_MODEL=q4
PY=python
cd "${V21_HOME:-$(dirname "$0")}"
B=$1
echo "block $B ($(date +%H:%M:%S))"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  smoke) run check21.py; run run21.py --group dev ;;
  main)  for g in W FV FJ C; do run run21.py --group $g; done ;;
  W|FV|FJ|C) run run21.py --group "$B" ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0 ($(date +%H:%M:%S))"
