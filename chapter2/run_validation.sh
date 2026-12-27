#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
( python3 scripts/40_validation_run.py asset SPX > validation/run_SPX.log 2>&1; python3 scripts/40_validation_run.py asset BRENT > validation/run_BRENT.log 2>&1; echo DONE_A > validation/run_A.done ) &
( python3 scripts/40_validation_run.py asset BTC > validation/run_BTC.log 2>&1; python3 scripts/40_validation_run.py pooled > validation/run_pooled.log 2>&1; echo DONE_B > validation/run_B.done ) &
