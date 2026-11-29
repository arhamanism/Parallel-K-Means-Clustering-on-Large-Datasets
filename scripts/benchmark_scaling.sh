#!/usr/bin/env bash
# scripts/benchmark_scaling.sh
set -e
D=64; K=10; ITER=100; TOL=0.0001; SEED=42
RUNS=3
mkdir -p results

for N in 100000 250000 500000 1000000 2000000; do
  ARGS="$N $D $K $ITER $TOL $SEED"
  echo "N = $N"
  for i in $(seq 1 $RUNS); do
    ./build/kmeans $ARGS > results/scale_N${N}_seq_run$i.txt
    OMP_NUM_THREADS=4 ./build/kmeans_openmp $ARGS > results/scale_N${N}_omp4_run$i.txt
    mpirun -np 4 ./build/kmeans_mpi $ARGS > results/scale_N${N}_mpi4_run$i.txt
    OMP_NUM_THREADS=4 mpirun -np 1 --bind-to none -x OMP_NUM_THREADS \
      ./build/kmeans_hybrid $ARGS > results/scale_N${N}_hyb1x4_run$i.txt
  done
done

echo "Done. Outputs are in results/"