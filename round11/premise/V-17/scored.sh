#!/bin/bash
# V-17, the scored fits (plan, section 16): two fit seeds of arms V, R and T, every fit in its own process with its
# own log and exit file; the chain stops at the first fit that fails. No reading is chained to the fits.
#   scored.sh <tag> <world> <steps> <check every>        (the scored run: scored.sh "" 0 816 272)
TAG=$1; W=$2; K=$3; E=$4
PY=python
cd "$(dirname "$0")" || exit 9
for s in 0 1; do
  for arm in V R T; do
    n=${TAG}fit_${arm}_${s}
    $PY fit.py --arm $arm --seed $s --world $W --steps $K --every $E --tag "$TAG" > results/logs/$n.log 2> results/logs/$n.err
    rc=$?
    echo $rc > results/logs/$n.exit
    if [ $rc -ne 0 ]; then echo "$n failed with $rc"; exit $rc; fi
    echo "$n exit 0"
  done
done
echo "fits exit 0"
