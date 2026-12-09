#!/bin/bash
# V-17b, the five fits of one world (plan, section 5): V and R with two fit seeds, one T with its snapshot; every fit
# in its own process with its own log and exit file; the chain stops at the first fit that fails. No reading is chained.
#   world.sh <tag> <world> <steps> <snap>        (the scored runs: world.sh "" 1 816 204 ; world.sh "" 2 816 204)
TAG=$1; W=$2; K=$3; SNAP=$4
PY=python
cd "$(dirname "$0")" || exit 9
mkdir -p results/logs
for spec in "V 0" "R 0" "V 1" "R 1" "T 0"; do
  set -- $spec
  n=${TAG}fit_${1}_w${W}_${2}
  if [ "$1" = "T" ]; then extra="--snap $SNAP"; else extra=""; fi
  $PY fitb.py --arm $1 --seed $2 --world $W --steps $K $extra --tag "$TAG" > results/logs/$n.log 2> results/logs/$n.err
  rc=$?
  echo $rc > results/logs/$n.exit
  if [ $rc -ne 0 ]; then echo "$n failed with $rc"; exit $rc; fi
  echo "$n exit 0"
done
echo "world $W fits exit 0"
