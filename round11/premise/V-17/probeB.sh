#!/bin/bash
# V-17 dev world 99 (not scored), 64 people, no rider, batches of 32 grouped by fact:
# C  a control of the pipeline: the verdict depends on the value alone (can the fit learn any rule beyond the prior?)
# B1 the verdict arm at five times the rate
# B4 the verdict arm at five times the rate with the gradients of six batches summed per step (192 statements an update)
PY=python
cd "$(dirname "$0")"
L=results/logs
W="--seed 0 --world 99 --people 64 --rider 0 --bs 32 --grouped 1 --stop 0.95"
$PY fit.py --arm C $W --lr 2e-4 --steps 96 --every 24 --tag pC_ > $L/pC_fit.log 2> $L/pC_fit.err; echo "C $?" >> $L/probeB.status
$PY fit.py --arm V $W --lr 1e-3 --steps 1200 --every 72 --maxsecs 150 --tag pB1_ > $L/pB1_fit.log 2> $L/pB1_fit.err; echo "B1 $?" >> $L/probeB.status
$PY fit.py --arm V $W --lr 1e-3 --accum 6 --steps 400 --every 12 --maxsecs 170 --tag pB4_ > $L/pB4_fit.log 2> $L/pB4_fit.err; echo "B4 $?" >> $L/probeB.status
