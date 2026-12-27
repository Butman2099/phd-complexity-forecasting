#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
( for A in SPX BTC BRENT; do python3 scripts/50_reaction.py asset $A; done; python3 scripts/50_reaction.py final; echo D > validation/reaction_A.done ) > validation/reaction_log.txt 2>&1 &
( python3 scripts/50_reaction.py pooled; echo D > validation/reaction_B.done ) > validation/reaction_pooled_log.txt 2>&1 &
