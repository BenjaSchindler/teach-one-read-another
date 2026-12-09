#!/bin/bash
# V-17 dev-world smoke (world 99, not scored): the full-size V fit with its checks (the rule for the number of
# steps), short fits of the other arms (code and timing), then the readings.
PY=python
cd "$(dirname "$0")"
L=results/logs
$PY fit.py --arm V --seed 0 --world 99 --steps 2940 --every 210 --maxsecs 420 --tag dev_ > $L/dev_fit_V.log 2> $L/dev_fit_V.err; echo "V $?" >> $L/dev.status
$PY fit.py --arm G --seed 0 --world 99 --steps 120 --tag dev_ > $L/dev_fit_G.log 2> $L/dev_fit_G.err; echo "G $?" >> $L/dev.status
$PY fit.py --arm T --seed 0 --world 99 --steps 120 --tag dev_ > $L/dev_fit_T.log 2> $L/dev_fit_T.err; echo "T $?" >> $L/dev.status
$PY fit.py --arm R --seed 0 --world 99 --steps 120 --tag dev_ > $L/dev_fit_R.log 2> $L/dev_fit_R.err; echo "R $?" >> $L/dev.status
$PY read.py --world 99 --fits V_0,R_0,T_0,bare --tag dev_ > $L/dev_read.log 2> $L/dev_read.err; echo "read $?" >> $L/dev.status
