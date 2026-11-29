#!/usr/bin/env python3
# scripts/make_charts.py
import csv, glob, os, re, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)

# ---------- Load summary.csv (written by analyze_results.py) ----------
rows = list(csv.DictReader(open("results/summary.csv")))
for r in rows:
    r["units"] = int(r["units"])
    for key in ("min", "median", "max", "speedup", "efficiency"):
        r[key] = float(r[key])

def series(name):
    sel = sorted((r for r in rows if r["implementation"] == name),
                 key=lambda r: r["units"])
    return [r["units"] for r in sel], sel

hybrids = [r for r in rows if r["implementation"].startswith("Hybrid")]
all_units = sorted({r["units"] for r in rows})
seq_time = [r for r in rows if r["implementation"] == "Sequential"][0]["median"]

# ---------- Speedup and efficiency charts ----------
def scaling_chart(metric, ylabel, title, fname, ideal):
    plt.figure(figsize=(7, 5))
    for name, marker in (("OpenMP", "o"), ("MPI", "s")):
        xs, sel = series(name)
        if xs:
            plt.plot(xs, [r[metric] for r in sel], marker=marker, label=name)
    for i, r in enumerate(hybrids):
        plt.scatter(r["units"], r[metric], marker="^", color="green",
                    label="Hybrid (P x T)" if i == 0 else None)
        plt.annotate(r["implementation"].replace("Hybrid ", ""),
                     (r["units"], r[metric]),
                     textcoords="offset points", xytext=(6, -4), fontsize=8)
    plt.plot(all_units, [ideal(u) for u in all_units], "k--", label="Ideal")
    plt.xlabel("Workers (threads or processes)")
    plt.ylabel(ylabel)
    plt.xticks(all_units)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/figures/{fname}", dpi=200)
    plt.close()

scaling_chart("speedup", "Speedup vs sequential",
              "Speedup (N=500000, D=64, K=10)", "speedup.png", lambda u: u)
scaling_chart("efficiency", "Parallel efficiency (%)",
              "Parallel efficiency (N=500000, D=64, K=10)", "efficiency.png",
              lambda u: 100)

# ---------- Execution time vs number of workers ----------
plt.figure(figsize=(7, 5))
for name, marker in (("OpenMP", "o"), ("MPI", "s")):
    xs, sel = series(name)
    if xs:
        plt.plot(xs, [r["median"] for r in sel], marker=marker, label=name)
for i, r in enumerate(hybrids):
    plt.scatter(r["units"], r["median"], marker="^", color="green",
                label="Hybrid (P x T)" if i == 0 else None)
    plt.annotate(r["implementation"].replace("Hybrid ", ""),
                 (r["units"], r["median"]),
                 textcoords="offset points", xytext=(6, -4), fontsize=8)
plt.axhline(seq_time, color="gray", linestyle=":", label="Sequential")
plt.xlabel("Workers (threads or processes)")
plt.ylabel("Median execution time (s)")
plt.xticks(all_units)
plt.title("Execution time vs workers (N=500000, D=64, K=10)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/figures/time_vs_workers.png", dpi=200)
plt.close()

# ---------- Bar chart: median time with 4 workers ----------
bars = [("Sequential", seq_time)]
for r in rows:
    if r["units"] == 4:
        bars.append((r["implementation"], r["median"]))
plt.figure(figsize=(8, 5))
plt.bar([b[0] for b in bars], [b[1] for b in bars], color="steelblue")
for i, b in enumerate(bars):
    plt.text(i, b[1] + 0.3, f"{b[1]:.1f}", ha="center", fontsize=8)
plt.ylabel("Median execution time (s)")
plt.title("Execution time with 4 workers")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("results/figures/time_4_workers.png", dpi=200)
plt.close()

# ---------- Dataset-size scaling ----------
TIME_RE = re.compile(r"K-Means execution time:\s*([\d.]+)")
FILE_RE = re.compile(r"scale_N(\d+)_(\w+?)_run\d+\.txt")
times = {}
for path in glob.glob("results/scale_N*_run*.txt"):
    m = FILE_RE.match(os.path.basename(path))
    t = TIME_RE.search(open(path).read())
    if m and t:
        times.setdefault((m.group(2), int(m.group(1))), []).append(float(t.group(1)))

labels = {"seq": "Sequential", "omp4": "OpenMP (4 threads)",
          "mpi4": "MPI (4 processes)", "hyb1x4": "Hybrid (1 x 4)"}
sizes = sorted({n for (_, n) in times})
if sizes:
    med = {k: statistics.median(v) for k, v in times.items()}

    plt.figure(figsize=(7, 5))
    for key, label in labels.items():
        ns = [n for n in sizes if (key, n) in med]
        plt.plot(ns, [med[(key, n)] for n in ns], marker="o", label=label)
    plt.xlabel("Number of points (N)")
    plt.ylabel("Median execution time (s)")
    plt.title("Execution time vs dataset size (D=64, K=10)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/figures/scaling_time.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    for key, label in labels.items():
        if key == "seq":
            continue
        ns = [n for n in sizes if (key, n) in med and ("seq", n) in med]
        plt.plot(ns, [med[("seq", n)] / med[(key, n)] for n in ns],
                 marker="o", label=label)
    plt.xlabel("Number of points (N)")
    plt.ylabel("Speedup vs sequential")
    plt.title("Speedup vs dataset size (4 workers)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/figures/scaling_speedup.png", dpi=200)
    plt.close()

    print(f"{'N':>9}" + "".join(f"{labels[k]:>22}" for k in labels))
    for n in sizes:
        print(f"{n:>9}" + "".join(
            f"{med.get((k, n), float('nan')):>22.2f}" for k in labels))
    print("\n(medians in seconds)")
else:
    print("No scaling results found yet (results/scale_N*_run*.txt); "
          "skipping dataset-size charts.")

print("Charts saved in results/figures/")