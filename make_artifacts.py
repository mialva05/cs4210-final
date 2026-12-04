#@@ art.header
import json, sys
import numpy as np, pandas as pd, torch
from common import *

TEXT = EMB
ART = "artifacts/"
os.makedirs(ART, exist_ok=True)

#@@ art.foldin
def fold_in(item_emb, liked, steps=200, lr=0.05, wd=1e-3, n_neg=8, seed=0):
    """Make a user vector for someone new from a few liked movies.
    Start at the average of the liked movies, then nudge it with the same
    BPR idea used in training (liked movies should beat random movies)."""
    g = torch.Generator().manual_seed(seed)
    liked = torch.as_tensor(liked).long()
    pos_vec = item_emb[liked]                                   # (L, dim)
    u = pos_vec.mean(0).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(steps):
        neg = torch.randint(0, item_emb.shape[0], (len(liked) * n_neg,), generator=g)
        pos_s = pos_vec @ u                                      # (L,)
        neg_s = (item_emb[neg] @ u).view(len(liked), n_neg)      # (L, n_neg)
        loss = -F.logsigmoid(pos_s[:, None] - neg_s).mean() + wd * u.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return u.detach()

#@@ art.check
def check_foldin(d, item_emb, S, n_users=1000, n_seed=5):
    """Demo quality check: give each test user only n_seed liked movies."""
    rng = np.random.RandomState(0)
    hist = d.train[d.train.r >= 4].groupby("u").i.apply(list)    # 4-5 star movies
    users = [u for u in hist.index if len(hist[u]) >= n_seed]
    users = rng.choice(users, size=min(n_users, len(users)), replace=False)
    target = d.test.set_index("u").i
    pop = torch.tensor(d.item_pop)
    ranks = {"Popularity": [], "Item-kNN (5 seeds)": [],
             "Mean of vectors (demo)": [], "Fold-in (adjusted)": []}
    for u in users:
        seeds = hist[u][-n_seed:]                                # most recent liked
        seen = torch.tensor(np.where(d.Rtr_t[u].numpy() > 0)[0]).long()
        vecs = {
            "Popularity": pop.clone(),
            "Item-kNN (5 seeds)": S[seeds].sum(0),
            "Mean of vectors (demo)": item_emb @ item_emb[seeds].mean(0),
            "Fold-in (adjusted)": item_emb @ fold_in(item_emb, seeds),
        }
        for k, s in vecs.items():
            s = s.clone(); s[seen] = -1e9                        # hide train history
            t = int(target[u])
            ranks[k].append(int((s > s[t]).sum() + (s == s[t]).sum() - 1))
    return {k: summarize(torch.tensor(v)) for k, v in ranks.items()}

#@@ art.main
if __name__ == "__main__":
    best = json.load(open(OUT + "tune.json"))["best"]
    d = load_data(text_path=TEXT)
    model, log, best_ep = train_model(
        d, True, True, dim=best["dim"], n_neg=best["n_neg"],
        id_drop=best["id_drop"], seed=0)
    with torch.no_grad():
        item_emb = model.item()                      # (nI, dim) final vectors
    S = knn_similarity(d)
    res = check_foldin(d, item_emb, S)
    for k, v in res.items():
        print(f"{k:22s} HR@10 {v['HR']:.3f}  NDCG@10 {v['NDCG']:.3f}  (n={v['n']})")
    json.dump(res, open(OUT + "foldin_check.json", "w"), indent=1)

    items = d.m[["i", "movieId", "title", "genres"]].copy()
    items["pop"] = d.item_pop
    items.to_csv(ART + "items.csv", index=False)
    np.save(ART + "item_emb.npy", item_emb.numpy().astype(np.float32))
    np.save(ART + "knn_sim.npy", S.numpy().astype(np.float16))    # half size on disk
    print("saved artifacts:", sorted(os.listdir(ART)))
