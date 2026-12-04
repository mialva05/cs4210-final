#@@ fig.load
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")                          # draw to files, no window
import matplotlib.pyplot as plt

OUT = "out/"
warm = json.load(open(OUT + "warm.json"))
cold = json.load(open(OUT + "cold.json"))

#@@ fig.warm
# ---- Figure 2: warm test results (mean +/- std over 5 seeds) ----
names = ["Popularity", "Item-kNN", "MF-BPR", "Hybrid (ID+genre)",
         "Final (ID+genre+text)"]
mean, std = [], []
for n in names:
    if "runs" in warm[n]:
        mean.append(warm[n]["test_NDCG"]["mean"])
        std.append(warm[n]["test_NDCG"]["std"])
    else:                                       # deterministic baselines: no spread
        mean.append(warm[n]["test"]["NDCG"]); std.append(0)
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.bar(range(len(names)), mean, yerr=std, capsize=3, color="#4c78a8")
ax.set_xticks(range(len(names))); ax.set_xticklabels(
    [n.replace(" (", "\n(") for n in names], fontsize=7)
ax.set_ylabel("Test NDCG@10")
ax.set_title("Warm test (5 seeds, mean +/- std)", fontsize=9)
plt.tight_layout(); plt.savefig(OUT + "fig_warm.png", dpi=200); plt.close()

#@@ fig.cold
# ---- Figure 3: cold-movie results ----
cn = [k for k in cold if isinstance(cold[k], dict) and "HR" in cold[k]]
hr = [cold[k]["HR"]["mean"] for k in cn]; sd = [cold[k]["HR"]["std"] for k in cn]
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.bar(range(len(cn)), hr, yerr=sd, capsize=3, color="#f58518")
ax.set_xticks(range(len(cn))); ax.set_xticklabels(
    [c.replace(", ", "\n") for c in cn], fontsize=7)
ax.set_ylabel("Cold-movie HR@10")
ax.set_title("Movies never seen in training", fontsize=9)
plt.tight_layout(); plt.savefig(OUT + "fig_cold.png", dpi=200); plt.close()

#@@ fig.table
# ---- Results table for the report (markdown) ----
lines = ["| Model | Test HR@10 | Test NDCG@10 | Coverage | Avg. popularity |",
         "|---|---|---|---|---|"]
for n in names:
    w = warm[n]
    if "runs" in w:
        hr, nd = w["test_HR"], w["test_NDCG"]
        lines.append(f"| {n} | {hr['mean']:.3f} +/- {hr['std']:.3f} | "
                     f"{nd['mean']:.3f} +/- {nd['std']:.3f} | "
                     f"{w['coverage']['mean']:.2f} | {w['avg_pop']['mean']:.0f} |")
    else:
        lines.append(f"| {n} | {w['test']['HR']:.3f} | {w['test']['NDCG']:.3f} | "
                     f"{w['div']['coverage']:.2f} | {w['div']['avg_pop']:.0f} |")
open(OUT + "results_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
