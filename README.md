# Parallel K-Means Clustering on Large Datasets

A hybrid **MPI + OpenMP** implementation of K-Means clustering in C++17, built for the Parallel and Distributed Computing (PDC) course. Data points are distributed across MPI processes, and OpenMP threads parallelize the distance computations inside each process.

Four versions are provided so they can be compared directly:

| Version | Executable | Parallelism |
|---|---|---|
| Sequential | `kmeans` | none (baseline) |
| OpenMP | `kmeans_openmp` | shared-memory threads |
| MPI | `kmeans_mpi` | distributed-memory processes |
| Hybrid | `kmeans_hybrid` | MPI processes, each running OpenMP threads |

All four use the same dataset generator, the same initial centroids and the same algorithm parameters, and produce the same results (same iteration count, cluster sizes and centroids, and the same inertia to at least 12 significant digits).

**Team:** [Member 1 name, roll number], [Member 2 name, roll number]
**Course:** Parallel and Distributed Computing | **Instructor:** [Name]

---

## Algorithm

Lloyd's K-Means with these choices, identical in every version:

- Data stored as `double` in one contiguous vector (point `i`, feature `j` is `data[i * D + j]`)
- Initialization: the point indices are shuffled with a seeded `std::mt19937`; the first K points become the starting centroids
- Squared Euclidean distance
- An empty cluster keeps its previous centroid
- Stop when the total squared centroid movement is at most `tolerance^2`, or after `MAX_ITERATIONS`
- Quality metric: inertia (WCSS), the sum of squared distances from each point to its assigned centroid
- Dataset: synthetic Gaussian clusters around random centers, generated from a fixed seed

## Hybrid design (seven steps)

1. **Partition:** the root process distributes the points with `MPI_Scatterv` (supports uneven chunk sizes)
2. **Initialize:** the root picks the initial centroids and sends them with `MPI_Bcast`
3. **Assign:** each process assigns its local points to the nearest centroid; OpenMP threads split this loop
4. **Accumulate:** each thread keeps private per-cluster sums and counts (no locks, no races); the thread results are then combined per process
5. **Reduce:** `MPI_Allreduce` combines the per-process sums and counts, so every process gets identical totals
6. **Update and converge:** every process updates the centroids and evaluates the convergence test itself; all processes reach the same decision without extra communication
7. **Output:** final assignments are collected with `MPI_Gatherv` and the inertia with `MPI_Allreduce`

The per-thread count arrays are padded to 64-byte blocks to avoid false sharing.

## Project structure

```
Parallel-KMeans/
|-- include/
|   |-- dataset.h
|   |-- kmeans.h
|   |-- kmeans_mpi.h
|   |-- kmeans_hybrid.h
|-- src/
|   |-- main.cpp              (entry point for sequential and OpenMP)
|   |-- kmeans.cpp            (sequential)
|   |-- kmeans_openmp.cpp     (OpenMP)
|   |-- main_mpi.cpp          (entry point for MPI)
|   |-- kmeans_mpi.cpp        (MPI)
|   |-- main_hybrid.cpp       (entry point for hybrid)
|   |-- kmeans_hybrid.cpp     (hybrid MPI + OpenMP)
|   |-- dataset.cpp           (synthetic data generator)
|-- scripts/
|   |-- demo.sh               (short demo of all versions)
|   |-- benchmark_openmp.sh
|   |-- benchmark_mpi.sh
|   |-- benchmark_hybrid.sh
|   |-- benchmark_scaling.sh  (dataset-size study)
|   |-- analyze_results.py    (medians, speedup, efficiency)
|   |-- make_charts.py        (charts)
|-- results/                  (benchmark outputs and figures/)
|-- CMakeLists.txt
|-- README.md
```

## Requirements

Developed on Windows with WSL2 (Ubuntu). Any Linux with these packages works:

```bash
sudo apt update
sudo apt install build-essential cmake openmpi-bin libopenmpi-dev python3 python3-matplotlib
```

- GCC/G++ with C++17 and OpenMP support
- CMake 3.16 or newer
- OpenMPI
- Python 3 with matplotlib (only for the analysis and chart scripts)

## Build

```bash
cmake -S . -B build
cmake --build build -j4
```

This produces `build/kmeans`, `build/kmeans_openmp`, `build/kmeans_mpi` and `build/kmeans_hybrid`. All targets are compiled with the same flags (`-Wall -Wextra -O2`) so timings are comparable.

## Usage

Every program takes the same six arguments:

```
N D K MAX_ITERATIONS TOLERANCE SEED
```

| Argument | Meaning |
|---|---|
| `N` | number of data points |
| `D` | number of dimensions |
| `K` | number of clusters |
| `MAX_ITERATIONS` | iteration limit |
| `TOLERANCE` | convergence tolerance on centroid movement |
| `SEED` | random seed (dataset generation uses `SEED`, centroid initialization uses `SEED + 1` in every version) |

### Sequential

```bash
./build/kmeans 100000 32 5 100 0.0001 42
```

### OpenMP

Set the thread count with `OMP_NUM_THREADS`:

```bash
OMP_NUM_THREADS=4 ./build/kmeans_openmp 100000 32 5 100 0.0001 42
```

### MPI

Set the process count with `-np`:

```bash
mpirun -np 4 ./build/kmeans_mpi 100000 32 5 100 0.0001 42
```

If `mpirun` complains about slots, add `--oversubscribe`.

### Hybrid MPI + OpenMP

`P` processes with `T` threads each:

```bash
OMP_NUM_THREADS=2 mpirun -np 2 --bind-to none -x OMP_NUM_THREADS \
    ./build/kmeans_hybrid 100000 32 5 100 0.0001 42
```

`--bind-to none` stops OpenMPI from pinning all threads of a process onto one core, which would remove the speedup. `-x OMP_NUM_THREADS` passes the thread count to every process.

### Output

Each run prints the problem settings, the iteration count, the inertia (WCSS), the dataset generation time, the clustering time, the cluster sizes and the final centroids. The MPI and hybrid versions also print two communication timings: the one-off cost (scatter, broadcast, gather) and the total time in the per-iteration `Allreduce` calls. Only the clustering is timed; dataset generation is reported separately.

The expected result for the 100,000-point example above is an inertia of `13520594.1103` with 100 iterations in every version.

## Quick demo

```bash
chmod +x scripts/demo.sh
./scripts/demo.sh
```

Runs all four versions on a 100,000-point dataset (about 40 seconds) and prints iterations, inertia and timings, so you can check that every version gives the same result.

## Benchmarks and analysis

Each benchmark script writes its outputs into `results/` (five runs per configuration unless noted):

```bash
chmod +x scripts/*.sh
./scripts/benchmark_openmp.sh     # sequential, OpenMP with 1, 2, 4 (and 6) threads
./scripts/benchmark_mpi.sh        # MPI with 1, 2, 4 processes
./scripts/benchmark_hybrid.sh     # hybrid 1x4, 2x2, 4x1 (processes x threads)
./scripts/benchmark_scaling.sh    # dataset-size study, 100k to 2M points, 3 runs
```

The main benchmark uses N = 500,000, D = 64, K = 10, 100 iterations, tolerance 0.0001 and seed 42. The scripts print nothing until they finish, and the full set takes well over an hour. Close other heavy applications while they run, because background load distorts timings.

Then compute the medians, speedup and efficiency, and draw the charts:

```bash
python3 scripts/analyze_results.py    # prints the table, writes results/summary.csv
python3 scripts/make_charts.py        # writes PNG charts to results/figures/
```

Speedup is `T_sequential / T_parallel` and efficiency is `speedup / workers x 100`.

Charts produced in `results/figures/`: `time_vs_workers.png`, `speedup.png`, `efficiency.png`, `time_4_workers.png`, `scaling_time.png`, `scaling_speedup.png`.

## Results summary

Hardware: Intel Core i5-8265U laptop (4 cores, 8 logical threads, 15 W), WSL2. N = 500,000, D = 64, K = 10, median of 5 runs:

| Version | Workers | Median time (s) | Speedup | Efficiency |
|---|---|---|---|---|
| Sequential | 1 | 28.81 | 1.00 | 100% |
| OpenMP | 4 threads | 14.00 | 2.06 | 51% |
| MPI | 4 processes | 12.73 | 2.26 | 57% |
| Hybrid 4x1 | 4 | 12.57 | 2.29 | 57% |
| Hybrid 2x2 | 4 | 11.90 | 2.42 | 60% |
| Hybrid 1x4 | 4 | 11.69 | 2.47 | 62% |

Main findings:

- The hybrid version with one process and four threads is the fastest, at 2.47x.
- Running four independent sequential programs at once made each one take about 51 s instead of 28.8 s, so this laptop sustains only about 2.2x aggregate throughput under full load. The MPI and hybrid versions are at that hardware limit.
- Communication was under 5% of the run time in the 500,000-point benchmark.
- The 2,000,000-point run converged after 3 iterations in every version. With so few iterations, scattering a 1 GB dataset dominates, and OpenMP (which shares one copy of the data) was faster than MPI and hybrid.

## Limitations

- All experiments ran on one 4-core laptop with a power-limited processor, so results do not directly predict cluster performance.
- The data is synthetic (Gaussian clusters), not real embeddings or sensor data.
- The dataset is generated on rank 0 and then scattered; a real deployment would let each process read its own part of the data.
- Most runs used all 100 iterations without reaching the tolerance (random initialization placed two centroids in one natural cluster), so convergence behavior was not studied.
- Runs with 2,000,000 points need more than 3 GB of free memory; on a small WSL2 virtual machine they can become unstable.
- MPI counts are `int`, so `N x D` must stay below about 2.1 billion.