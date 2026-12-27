#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
( for S in S1 S2 S3 S4 S5; do python3 scripts/41_sensitivity.py $S > validation/sens_$S.log 2>&1; done; echo D > validation/sens_A.done ) &
( while [ ! -f validation/run_pooled.done ]; do sleep 10; done; python3 scripts/40_validation_run.py final > validation/run_final.log 2>&1; for S in S6 S7 S8 S9; do python3 scripts/41_sensitivity.py $S > validation/sens_$S.log 2>&1; done; echo D > validation/sens_B.done ) &
