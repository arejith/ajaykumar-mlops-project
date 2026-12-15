#!/usr/bin/env bash
# Read reproducibility configuration 
export PYTHONHASHSEED="$(python -c 'from src.core.config import RANDOM_STATE; print(RANDOM_STATE)')"

THREAD_COUNT="$(python -c 'from src.core.config import N_JOBS; print(N_JOBS)')"

export OMP_NUM_THREADS="$THREAD_COUNT"
export MKL_NUM_THREADS="$THREAD_COUNT"
export OPENBLAS_NUM_THREADS="$THREAD_COUNT"
export NUMEXPR_NUM_THREADS="$THREAD_COUNT"
export BLIS_NUM_THREADS="$THREAD_COUNT"

echo "Reproducibility environment initialized"
echo "PYTHONHASHSEED=$PYTHONHASHSEED"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "MKL_NUM_THREADS=$MKL_NUM_THREADS"
echo "OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS"
echo "NUMEXPR_NUM_THREADS=$NUMEXPR_NUM_THREADS"
echo "BLIS_NUM_THREADS=$BLIS_NUM_THREADS"