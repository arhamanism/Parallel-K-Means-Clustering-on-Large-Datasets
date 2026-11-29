#!/usr/bin/env bash
# scripts/demo.sh - live demo on a small dataset (about 30-40 seconds total)
ARGS="100000 32 5 100 0.0001 42"
KEEP="Iterations|Inertia|execution time"

echo "=== 1. Sequential ==="
./build/kmeans $ARGS | grep -E "$KEEP"

echo
echo "=== 2. OpenMP (1, 2, 4 threads) ==="
for T in 1 2 4; do
  echo "--- $T thread(s) ---"
  OMP_NUM_THREADS=$T ./build/kmeans_openmp $ARGS | grep -E "$KEEP"
done

echo
echo "=== 3. MPI (1, 2, 4 processes) ==="
for P in 1 2 4; do
  echo "--- $P process(es) ---"
  mpirun -np $P ./build/kmeans_mpi $ARGS | grep -E "$KEEP|Communication"
done

echo
echo "=== 4. Hybrid (processes x threads) ==="
for cfg in 1:4 2:2 4:1; do
  P=${cfg%%:*}; T=${cfg##*:}
  echo "--- $P process(es) x $T thread(s) ---"
  OMP_NUM_THREADS=$T mpirun -np $P --bind-to none -x OMP_NUM_THREADS \
    ./build/kmeans_hybrid $ARGS | grep -E "$KEEP|Communication"
done

echo
echo "=== 5. Uneven partition: 100003 points on 4 processes ==="
./build/kmeans 100003 32 5 100 0.0001 42 | grep -E "Iterations|Inertia"
mpirun -np 4 ./build/kmeans_mpi 100003 32 5 100 0.0001 42 | grep -E "Iterations|Inertia"