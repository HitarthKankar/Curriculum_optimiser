"""Raw-data-only optimiser: nothing is hidden in training. Each batch is split by setting (examples
where the easy signal holds vs the naturally occurring hard cases), the training loss is
sum_k q_k * mean loss of setting k, and q is what the methods differ in:

    plain        q = each setting's share of the data (ordinary training)
    fixed_<q>    hard cases get a fixed total weight q
    gdro         q follows the training losses (Group DRO, Sagawa et al. 2020)
    val_worst    after each epoch, q moves towards the setting with the worse validation loss
    val_align    after each epoch, q moves towards the setting whose training gradient best lines up
                 with the gradient of the validation loss averaged over all settings
    hide_*       references that DO hide the easy signal (what the raw-data methods have to match)

Every method keeps the epoch with the best validation score averaged over settings and is scored on
a separate test split.

    python reweigh.py cmnist|movielens [--seeds 5] [--gpu 3]
"""
import argparse, json, os, re
import numpy as np
import torch
import torch.nn as nn
from quick_check import HERE, ML_DIR, MNIST_DIR, Rater, mlp, read_idx

FIXED = (0.5, 0.8, 0.95)


def flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])


def run_method(task, method, seed, epochs, batch, lr, wd, device):
    """task: make_model(), loss(model, idx, hide) -> per-example loss, train (idx), group (0/1 per
    train example, 1 = hard case), val / test ({setting: idx}), score(model, idx) (higher = better)."""
    torch.manual_seed(seed)
    model = task["make_model"]().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    gen = torch.Generator(device=device).manual_seed(seed)
    train, group = task["train"], task["group"]
    share = torch.stack([(group == k).float().mean() for k in (0, 1)])
    hide = task["hide"].get(method, 0.0)
    q = share.clone()
    if method.startswith("fixed_"):
        q = torch.tensor([1 - float(method[6:]), float(method[6:])], device=device)
    hard_idx, easy_idx = train[group == 1], train[group == 0]
    best, curve = None, []
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(train), generator=gen, device=device).split(batch):
            losses, g = task["loss"](model, train[i], hide), group[i]
            means = [losses[g == k].mean() if (g == k).any() else losses.sum() * 0 for k in (0, 1)]
            if method == "gdro":
                q = q * torch.exp(0.01 * torch.stack(means).detach()); q = q / q.sum()
            loss = q[0] * means[0] + q[1] * means[1]
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        if method == "val_worst":
            with torch.no_grad():
                v = torch.stack([task["loss"](model, idx[:8192], 0.0).mean() for idx in task["val"].values()])
            q = q * torch.exp(2.0 * (v - v.mean())); q = q / q.sum()
        if method == "val_align":
            pick = lambda idx: idx[torch.randperm(len(idx), generator=gen, device=device)[:4096]]
            g_val = flat_grad(sum(task["loss"](model, pick(idx), 0.0).mean() for idx in task["val"].values()), params)
            cos = torch.stack([torch.nn.functional.cosine_similarity(
                flat_grad(task["loss"](model, pick(idx), 0.0).mean(), params), g_val, dim=0)
                for idx in (easy_idx, hard_idx)])
            q = q * torch.exp(2.0 * (cos - cos.mean())); q = q / q.sum()
        with torch.no_grad():
            val = {s: task["score"](model, idx) for s, idx in task["val"].items()}
            test = {s: task["score"](model, idx) for s, idx in task["test"].items()}
        curve.append({"q_hard": q[1].item(), "val": val, "test": test})
        if best is None or np.mean(list(val.values())) > np.mean(list(curve[best]["val"].values())):
            best = epoch
    return {"best_epoch": best, **curve[best]["test"], "q_hard_final": curve[-1]["q_hard"],
            "q_hard_curve": [c["q_hard"] for c in curve], "last_epoch": curve[-1]["test"]}


def cmnist_task(seed, device, wrong):
    """IRM's Colored MNIST (see quick_check.run_cmnist). Validation and test have colour wrong for half
    the images, so both settings are measured equally. Hard case = colour disagrees with the label."""
    X = torch.tensor(read_idx(f"{MNIST_DIR}/train-images-idx3-ubyte")[:, ::2, ::2] / 255.0, dtype=torch.float32)
    D = torch.tensor(read_idx(f"{MNIST_DIR}/train-labels-idx1-ubyte").astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    tr, va, te = perm[:40000], perm[40000:50000], perm[50000:]
    y = ((D >= 5).float() + (torch.rand(len(X), generator=g) < 0.25).float()) % 2
    p_wrong = torch.full((len(X),), 0.5); p_wrong[tr] = wrong
    dis = torch.rand(len(X), generator=g) < p_wrong
    colour = ((y + dis.float()) % 2).long()
    col = torch.zeros(len(X), 2, 14, 14)
    col[torch.arange(len(X)), colour] = X
    col, grey, y, dis = col.flatten(1).to(device), (torch.stack([X, X], 1) / 2).flatten(1).to(device), y.to(device), dis.to(device)
    tr, va, te = tr.to(device), va.to(device), te.to(device)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def loss(model, idx, hide):
        x = col[idx]
        if hide:  # reference only: colour removed for a fraction `hide` of the examples
            x = torch.where(torch.rand(len(idx), 1, device=device) < hide, grey[idx], x)
        return bce(model(x).squeeze(1), y[idx])

    def score(model, idx):
        x = grey[idx] if getattr(model, "grey_eval", False) else col[idx]
        return ((model(x).squeeze(1) > 0).float() == y[idx]).float().mean().item()

    def make(grey_eval=False):
        m = mlp(392); m.grey_eval = grey_eval
        return m

    split = lambda idx: {"easy_signal_right": idx[~dis[idx]], "easy_signal_wrong": idx[dis[idx]]}
    return {"make_model": make, "loss": loss, "score": score, "train": tr, "group": dis[tr].long(),
            "val": split(va), "test": split(te), "hide": {"hide_half": 0.5}}


def movielens_task(seed, device):
    """Ratings of known movies vs movies held out entirely (new). Training movies with < 20 ratings
    share the zero ID vector that new movies get: these are the naturally occurring hard cases."""
    r = np.array([list(map(int, l.split("::")[:3])) for l in open(f"{ML_DIR}/ratings.dat", encoding="latin-1")])
    n_users, n_items = r[:, 0].max() + 1, r[:, 1].max() + 1
    genres = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
              "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
    content = np.zeros((n_items, 19), dtype=np.float32)
    for l in open(f"{ML_DIR}/movies.dat", encoding="latin-1"):
        mid, title, gs = l.strip().split("::")
        for gname in gs.split("|"):
            content[int(mid), genres.index(gname)] = 1.0
        content[int(mid), 18] = (int(re.search(r"\((\d{4})\)", title).group(1)) - 1980) / 20.0
    gender, age, job = (np.zeros(n_users, dtype=np.int64) for _ in range(3))
    ages = {1: 0, 18: 1, 25: 2, 35: 3, 45: 4, 50: 5, 56: 6}
    for l in open(f"{ML_DIR}/users.dat", encoding="latin-1"):
        uid, gnd, a, occ, _ = l.strip().split("::")
        gender[int(uid)], age[int(uid)], job[int(uid)] = gnd == "M", ages[int(a)], int(occ)
    feats = {k: torch.tensor(v, device=device) for k, v in
             {"gender": gender, "age": age, "job": job, "content": content}.items()}
    rng = np.random.default_rng(seed)
    movies = rng.permutation(np.unique(r[:, 1]))
    n_new = len(movies) // 10
    new_val, new_test = np.zeros(n_items, bool), np.zeros(n_items, bool)
    new_val[movies[:n_new]], new_test[movies[n_new:2 * n_new]] = True, True
    is_new = (new_val | new_test)[r[:, 1]]
    known = rng.permutation(np.where(~is_new)[0])
    n_hold = len(known) // 10
    va_known, te_known, tr = known[:n_hold], known[n_hold:2 * n_hold], known[2 * n_hold:]
    rare = np.bincount(r[tr, 1], minlength=n_items) < 20
    ids = torch.tensor(np.where(new_val | new_test | rare, 0, np.arange(n_items) + 1), device=device)
    U, M, Y = (torch.tensor(r[:, k], device=device) for k in range(3))
    Y = Y.float()
    t = lambda a: torch.tensor(a, device=device)

    def loss(model, idx, hide):
        return (model(U[idx], ids[M[idx]], feats, M[idx], hide) - Y[idx]) ** 2

    def score(model, idx):
        return -torch.cat([loss(model, i, 0.0) for i in idx.split(65536)]).mean().sqrt().item()

    return {"make_model": lambda: Rater(n_users, n_items, True), "loss": loss, "score": score, "train": t(tr),
            "group": t(rare[r[tr, 1]]).long(),
            "val": {"known_movies": t(va_known), "new_movies": t(np.where(new_val[r[:, 1]])[0])},
            "test": {"known_movies": t(te_known), "new_movies": t(np.where(new_test[r[:, 1]])[0])},
            "hide": {"hide_0.2": 0.2}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["cmnist", "movielens"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    device = f"cuda:{args.gpu}" if args.gpu is not None else "cpu"
    methods = ["plain"] + [f"fixed_{q}" for q in FIXED] + ["gdro", "val_worst", "val_align"]
    if args.dataset == "cmnist":
        variants = {f"wrong={w}": (lambda s, w=w: cmnist_task(s, device, w)) for w in (0.05, 0.15, 0.25)}
        hp = dict(epochs=15, batch=256, lr=1e-3, wd=1e-4)
    else:
        variants = {"movielens": lambda s: movielens_task(s, device)}
        hp = dict(epochs=12, batch=2048, lr=1e-3, wd=1e-6)
    out = {}
    path = os.path.join(HERE, "results", f"reweigh_{args.dataset}.json")
    for name, build in variants.items():
        for seed in range(args.seeds):
            task = build(seed)
            for m in methods + list(task["hide"]):
                out.setdefault(name, {}).setdefault(m, []).append(run_method(task, m, seed, device=device, **hp))
            if args.dataset == "cmnist":  # reference: colour never shown, in training or at test
                grey = {**task, "make_model": lambda: task["make_model"](True), "hide": {"hide_all": 1.0}}
                out[name].setdefault("hide_all", []).append(run_method(grey, "hide_all", seed, device=device, **hp))
            json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
