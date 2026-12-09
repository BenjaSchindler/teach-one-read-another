#!/bin/bash
# V-17c, the three verdict-token fits of world 3 (plan, section 2): V with two fit seeds and R with one, each in its
# own process with its own log and exit file, snapshots along the way; the chain stops at the first fit that fails.
#   fits.sh <tag> <world>        (the scored run: fits.sh "" 3)
TAG=$1; W=$2
PY=python
cd "$(dirname "$0")" || exit 9
mkdir -p results/logs
for spec in "V 0" "V 1" "R 0"; do
  set -- $spec
  n=${TAG}fit_${1}_w${W}_${2}
  $PY fitc.py --arm $1 --seed $2 --world $W --tag "$TAG" > results/logs/$n.log 2> results/logs/$n.err
  rc=$?
  echo $rc > results/logs/$n.exit
  if [ $rc -ne 0 ]; then echo "$n failed with $rc"; exit $rc; fi
  echo "$n exit 0"
done
echo "world $W fits exit 0"
