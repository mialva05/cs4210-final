#@@ common.setup
import json, os, re, time
from types import SimpleNamespace as NS
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(2)           # CPU threads; raise if you have more cores
QUICK = os.environ.get("QUICK") == "1"     # QUICK=1 means a tiny practice run
D = "ml-1m/"                       # folder with the MovieLens files
OUT = "out_quick/" if QUICK else "out/"   # where results are saved
EMB = "out/text_emb.npy"           # the movie text vectors (made in Part 4)
K = 10                             # we judge each model by its top-10 list
os.makedirs(OUT, exist_ok=True)

#@@ common.data
def load_data(cold_items=None, text_path=None):
    """Load MovieLens-1M, re-index, split by time, build matrices."""
    r = pd.read_csv(D + "ratings.dat", sep="::", engine="python",
                    names=["u", "i", "r", "t"])
    m = pd.read_csv(D + "movies.dat", sep="::", engine="python",
                    names=["i", "title", "genres"], encoding="latin-1")
    r["u"] = r.u.astype("category").cat.codes.astype("int64")
    imap = {x: k for k, x in enumerate(sorted(r.i.unique()))}
    r["i"] = r.i.map(imap)
    m = m[m.i.isin(imap)].copy()
    m["movieId"] = m.i                                # original MovieLens id
    m["i"] = m.i.map(imap)
    m = m.sort_values("i").reset_index(drop=True)
    nU, nI = r.u.nunique(), len(imap)

    genres = sorted({g for s in m.genres for g in s.split("|")})
    G = np.zeros((nI, len(genres)), dtype=np.float32)
    for i, s in zip(m.i, m.genres):
        for g in s.split("|"):
            G[i, genres.index(g)] = 1

    # temporal leave-one-out split: newest = test, 2nd newest = val, rest = train
    r = r.sort_values(["u", "t"]).reset_index(drop=True)
    r["rk"] = r.groupby("u").cumcount(ascending=False)
    test, val, train = r[r.rk == 0], r[r.rk == 1], r[r.rk >= 2]
    if cold_items is not None:                        # cold protocol: hide these movies
        train = train[~train.i.isin(cold_items)]

    Rtr = np.zeros((nU, nI), dtype=np.float32)
    Rtr[train.u.values, train.i.values] = 1
    T = None
    if text_path is not None and os.path.exists(text_path):
        T = torch.tensor(np.load(text_path).astype(np.float32))   # (nI, 384)
        assert T.shape[0] == nI, "text embeddings must have one row per movie"
    return NS(r=r, m=m, nU=nU, nI=nI, genres=genres, G=torch.tensor(G), T=T,
              train=train, val=val, test=test, Rtr_t=torch.tensor(Rtr),
              item_pop=Rtr.sum(0))

#@@ common.eval
def ranks_of_targets(s, u, t):
    """Rank (0 = best) of each target item; ties count AGAINST the model."""
    tgt = s[u, t]
    gt = (s[u] > tgt[:, None]).sum(1)
    eq = (s[u] == tgt[:, None]).sum(1) - 1            # others with the same score
    return gt + eq

def summarize(rank):
    hit = (rank < K).float()
    ndcg = hit / torch.log2(rank.float() + 2)
    return dict(HR=hit.mean().item(), NDCG=ndcg.mean().item(), n=len(rank))

def evaluate(d, scores, split, rows=None, exclude=None):
    """Full-ranking HR@10 / NDCG@10 on 'val' or 'test'."""
    s = scores.clone()
    s[d.Rtr_t.bool()] = -1e9                          # never recommend train items
    if split == "test":                               # also hide the validation item
        vu = torch.tensor(d.val.u.values).long()
        vi = torch.tensor(d.val.i.values).long()
        s[vu, vi] = -1e9
    if exclude is not None:                           # e.g. cold items during training
        s[:, exclude] = -1e9
    df = d.val if split == "val" else d.test
    if rows is not None:
        df = df[rows(df)]
    u = torch.tensor(df.u.values).long()
    t = torch.tensor(df.i.values).long()
    return summarize(ranks_of_targets(s, u, t))

def top_lists(d, scores, split="test"):
    """Top-10 movie indices for every user (for coverage / popularity stats)."""
    s = scores.clone()
    s[d.Rtr_t.bool()] = -1e9
    if split == "test":
        vu = torch.tensor(d.val.u.values).long()
        vi = torch.tensor(d.val.i.values).long()
        s[vu, vi] = -1e9
    return s.topk(K, dim=1).indices

def diversity(d, scores):
    top = top_lists(d, scores)
    pop = torch.tensor(d.item_pop)
    return dict(coverage=len(top.unique()) / d.nI,   # share of movies ever recommended
                avg_pop=pop[top].mean().item())      # mean popularity of the picks

#@@ common.baselines
def popularity_scores(d):
    return torch.tensor(d.item_pop)[None].repeat(d.nU, 1)

def knn_similarity(d):
    R = d.Rtr_t
    norms = R.norm(dim=0).clamp(min=1)
    S = (R.T @ R) / (norms[:, None] * norms[None, :])   # cosine similarity
    S.fill_diagonal_(0)
    return S

def knn_scores(d):
    return d.Rtr_t @ knn_similarity(d)

#@@ common.model
class TwoTower(nn.Module):
    """user vector . movie vector; movie vector = ID + genre + text parts."""
    def __init__(s, d, use_genre=False, use_text=False, dim=64, id_drop=0.0):
        super().__init__()
        s.d, s.use_genre, s.use_text, s.id_drop = d, use_genre, use_text, id_drop
        s.U = nn.Embedding(d.nU, dim)
        s.I = nn.Embedding(d.nI, dim)
        nn.init.normal_(s.U.weight, std=.05)
        nn.init.normal_(s.I.weight, std=.05)
        if use_genre:
            s.g = nn.Linear(len(d.genres), dim, bias=False)
        if use_text:
            s.t = nn.Linear(d.T.shape[1], dim, bias=False)

    def content(s, idx=None):                      # genre + text part only
        out = 0
        if s.use_genre:
            out = out + s.g(s.d.G if idx is None else s.d.G[idx])
        if s.use_text:
            out = out + s.t(s.d.T if idx is None else s.d.T[idx])
        return out

    def item(s, idx=None, train=False):
        e = s.I.weight if idx is None else s.I(idx)
        if train and s.id_drop > 0:                # ID dropout: hide the ID vector
            e = e * (torch.rand(e.shape[0], 1) > s.id_drop).float()
        return e + s.content(idx)

    def forward(s, u, i, train=False):
        return (s.U(u) * s.item(i, train)).sum(-1)

    def all_scores(s):
        return s.U.weight @ s.item().T

    def cold_item_vectors(s, idx):                 # unseen movies: no ID vector
        return s.content(idx)

#@@ common.train
def train_model(d, use_genre=False, use_text=False, dim=64, lr=2e-3, wd=1e-6,
                bs=8192, n_neg=1, id_drop=0.0, seed=0, epochs=80, patience=15,
                exclude=None, name="", verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    if QUICK:                                      # practice run: 3 epochs only
        epochs = min(epochs, 3)
    model = TwoTower(d, use_genre, use_text, dim, id_drop)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tu = torch.tensor(d.train.u.values).long()
    ti = torch.tensor(d.train.i.values).long()
    rows = None
    if exclude is not None:                        # validate on warm targets only
        ex = set(exclude.tolist()); rows = lambda df: ~df.i.isin(ex)
    pool = None                                    # negatives: only non-excluded movies
    if exclude is not None:
        keep = torch.ones(d.nI, dtype=torch.bool); keep[exclude] = False
        pool = torch.where(keep)[0]
    best, best_state, best_ep, log = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tu)); tot = 0
        for b in range(0, len(tu), bs):
            idx = perm[b:b + bs]
            u, p = tu[idx], ti[idx]
            n = torch.randint(0, d.nI, (len(idx) * n_neg,))
            if pool is not None:
                n = pool[torch.randint(0, len(pool), (len(idx) * n_neg,))]
            pos = model(u, p, train=True)                           # (B,)
            nv = model.item(n, train=True).view(len(idx), n_neg, -1)
            neg = (model.U(u)[:, None, :] * nv).sum(-1)             # (B, n_neg)
            loss = -F.logsigmoid(pos[:, None] - neg).mean() + wd * (
                model.U(u).pow(2).sum() + model.I(p).pow(2).sum()) / len(idx)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            v = evaluate(d, model.all_scores(), "val", rows=rows, exclude=exclude)
        log.append(dict(epoch=ep + 1, loss=tot / len(tu),
                        val_ndcg=v["NDCG"], val_hr=v["HR"]))
        if verbose:
            print(f"{name} ep{ep+1:02d} loss {tot/len(tu):.4f} "
                  f"valHR {v['HR']:.4f} valNDCG {v['NDCG']:.4f}", flush=True)
        if v["NDCG"] > best:
            best, best_ep = v["NDCG"], ep + 1
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        elif ep + 1 - best_ep >= patience:         # early stopping
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, log, best_ep
