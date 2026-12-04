#@@ exp.header
import json, sys, time
import numpy as np, torch
from common import *

TEXT = EMB
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]

#@@ exp.tune
def run_tune():
    """Grid-search the final model on VALIDATION NDCG@10 (one seed)."""
    d = load_data(text_path=TEXT)
    results = []
    for dim in (64, 128):
        for n_neg in (1, 4):
            for id_drop in (0.0, 0.3):
                t0 = time.time()
                model, log, best_ep = train_model(
                    d, use_genre=True, use_text=True, dim=dim, n_neg=n_neg,
                    id_drop=id_drop, seed=0, epochs=60, patience=10)
                val = max(x["val_ndcg"] for x in log)
                results.append(dict(dim=dim, n_neg=n_neg, id_drop=id_drop,
                                    val_ndcg=val, best_epoch=best_ep,
                                    seconds=time.time() - t0))
                print(results[-1], flush=True)
    best = max(results, key=lambda x: x["val_ndcg"])
    json.dump(dict(grid=results, best=best), open(OUT + "tune.json", "w"), indent=1)
    print("BEST", best)

#@@ exp.warm
def mean_std(vals):
    return dict(mean=float(np.mean(vals)), std=float(np.std(vals)))

def run_warm():
    """Standard (warm) test: 4 baselines/models x 5 seeds, plus diversity."""
    best = json.load(open(OUT + "tune.json"))["best"]
    dim, n_neg, id_drop = best["dim"], best["n_neg"], best["id_drop"]
    d = load_data(text_path=TEXT)
    res = {"config": best}
    for name, sc in [("Popularity", popularity_scores(d)), ("Item-kNN", knn_scores(d))]:
        res[name] = dict(test=evaluate(d, sc, "test"), div=diversity(d, sc))
        print(name, res[name], flush=True)
    models = {                                   # name: (genre, text, id_drop)
        "MF-BPR": (False, False, 0.0),
        "Hybrid (ID+genre)": (True, False, 0.0),
        "Final (ID+genre+text)": (True, True, id_drop),
    }
    for name, (ug, ut, idd) in models.items():
        runs = []
        for seed in SEEDS:
            model, log, best_ep = train_model(d, ug, ut, dim=dim, n_neg=n_neg,
                                              id_drop=idd, seed=seed)
            with torch.no_grad():
                sc = model.all_scores()
            runs.append(dict(seed=seed, best_epoch=best_ep,
                             val=evaluate(d, sc, "val"), test=evaluate(d, sc, "test"),
                             div=diversity(d, sc)))
            print(name, seed, runs[-1]["test"], flush=True)
        res[name] = dict(runs=runs,
            test_HR=mean_std([x["test"]["HR"] for x in runs]),
            test_NDCG=mean_std([x["test"]["NDCG"] for x in runs]),
            coverage=mean_std([x["div"]["coverage"] for x in runs]),
            avg_pop=mean_std([x["div"]["avg_pop"] for x in runs]))
    json.dump(res, open(OUT + "warm.json", "w"), indent=1)

#@@ exp.cold
def cold_eval(model, d, cold_idx, pairs_u, pairs_pos, seen):
    """Rank each held-out (user, cold movie) pair among ALL cold movies."""
    with torch.no_grad():
        sc = model.U.weight @ model.cold_item_vectors(cold_idx).T      # (nU, nCold)
    return _rank_pairs(sc, pairs_u, pairs_pos, seen)

def _rank_pairs(sc, pairs_u, pairs_pos, seen):
    ranks = []
    for b in range(0, len(pairs_u), 20000):                           # chunks
        u, j = pairs_u[b:b + 20000], pairs_pos[b:b + 20000]
        s = sc[u].clone()
        mask = seen[u].clone()
        mask[torch.arange(len(u)), j] = False       # keep the target itself
        s[mask] = -1e9                              # hide the user's other cold movies
        tgt = s[torch.arange(len(u)), j]
        gt = (s > tgt[:, None]).sum(1)
        eq = (s == tgt[:, None]).sum(1) - 1
        ranks.append(gt + eq)
    return summarize(torch.cat(ranks))

def run_cold():
    """Cold-movie test: hide 10% of movies from training completely."""
    best = json.load(open(OUT + "tune.json"))["best"]
    dim, n_neg = best["dim"], best["n_neg"]
    d0 = load_data(text_path=TEXT)
    full_pop = np.bincount(d0.r.i.values, minlength=d0.nI)
    eligible = np.where(full_pop >= 20)[0]               # enough ratings to evaluate
    rng = np.random.RandomState(123)
    cold = np.sort(rng.choice(eligible, size=int(0.1 * d0.nI), replace=False))
    cold_idx = torch.tensor(cold).long()
    d = load_data(cold_items=cold, text_path=TEXT)       # training data without them
    pos_of = {int(c): k for k, c in enumerate(cold)}
    rows = d.r[d.r.i.isin(cold)]                         # every rating of a cold movie
    pairs_u = torch.tensor(rows.u.values).long()
    pairs_pos = torch.tensor([pos_of[int(i)] for i in rows.i.values]).long()
    seen = torch.zeros(d.nU, len(cold), dtype=torch.bool)
    seen[pairs_u, pairs_pos] = True
    print(f"{len(cold)} cold movies, {len(rows)} test pairs, "
          f"random HR@10 ~ {K/len(cold):.3f}", flush=True)
    res = {"n_cold": len(cold), "n_pairs": len(rows), "config": best}
    gen = lambda s: torch.Generator().manual_seed(s)
    rand = [_rank_pairs(torch.rand(d.nU, len(cold), generator=gen(s)),
                        pairs_u, pairs_pos, seen) for s in range(3)]
    res["Random"] = dict(HR=mean_std([x["HR"] for x in rand]),
                         NDCG=mean_std([x["NDCG"] for x in rand]))
    configs = {                                         # name: (genre, text, id_drop)
        "Genre only, no ID dropout": (True, False, 0.0),
        "Genre only, ID dropout 0.3": (True, False, 0.3),
        "Genre+text, no ID dropout": (True, True, 0.0),
        "Genre+text, ID dropout 0.3": (True, True, 0.3),
    }
    for name, (ug, ut, idd) in configs.items():
        out = []
        for seed in (0, 1, 2):
            model, log, best_ep = train_model(d, ug, ut, dim=dim, n_neg=n_neg,
                                              id_drop=idd, seed=seed, exclude=cold_idx)
            out.append(cold_eval(model, d, cold_idx, pairs_u, pairs_pos, seen))
            print(name, seed, out[-1], flush=True)
        res[name] = dict(HR=mean_std([x["HR"] for x in out]),
                         NDCG=mean_std([x["NDCG"] for x in out]))
    json.dump(res, open(OUT + "cold.json", "w"), indent=1)

#@@ exp.main
if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("tune", "all"): run_tune()
    if stage in ("warm", "all"): run_warm()
    if stage in ("cold", "all"): run_cold()
