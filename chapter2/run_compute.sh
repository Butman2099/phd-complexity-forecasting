#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
nohup python3 scripts/32_compute.py 0 2 > indicators/compute_w0.out 2>&1 &
nohup python3 scripts/32_compute.py 1 2 > indicators/compute_w1.out 2>&1 &
