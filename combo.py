"""Combined optimiser: the training loss is sum_k q_k * (mean loss of part k), over up to three parts
of each batch -- easy-signal cases as they come, naturally occurring hard cases as they come, and the
whole batch with the easy signal hidden. Methods differ in which parts they use and how q is set:

    plain            the batch as it comes
    fixed_0.5        easy + hard, equal weight (best raw-data method so far)
    hidden_mix       batch as it comes + batch with the signal hidden, equal weight
    combo_fixed      easy + hard + hidden, a third each
    val_match        easy + hard, q refit after every epoch (see refit_q)
    combo_val_match  easy + hard + hidden, q refit after every epoch
    hide_*           random-hiding reference from reweigh.py

Same protocol as reweigh.py: best epoch by validation score averaged over settings, separate test split.
`importance` (ours to set, one weight per setting, default equal) says how much each setting counts:
it weights the validation gradient that the refit matches and the score used to pick the best epoch.

    python combo.py cmnist|movielens|beijing|synthetic [--seeds 5] [--gpu 3] [--importance 0.2 0.8]
"""
import argparse, json, os
import numpy as np
import torch
from scipy.optimize import nnls
from quick_check import HERE, mlp
from reweigh import cmnist_task, flat_grad, movielens_task

# part -> (which group of the batch, None = everyone; fraction of examples with the easy signal hidden)
PARTS = {"all": (None, 0.0), "easy": (0, 0.0), "hard": (1, 0.0), "hidden": (None, 1.0)}
METHODS = {"plain": (["all"], False), "fixed_0.5": (["easy", "hard"], False),
           "hidden_mix": (["all", "hidden"], False), "combo_fixed": (["easy", "hard", "hidden"], False),
           "val_match": (["easy", "hard"], True), "combo_val_match": (["easy", "hard", "hidden"], True)}


def refit_q(task, model, params, parts, q, gen, device, importance, draws=4, keep=0.5):
    """q <- the non-negative weights whose combined training gradient is closest to the gradient of
    the validation loss weighted over settings by `importance` (non-negative least squares on the
    part gradients), normalised to sum to 1 and averaged with the previous q."""
    train, group = task["train"], task["group"]
    pick = lambda idx: idx[torch.randperm(len(idx), generator=gen, device=device)[:4096]]
    G, g_val = 0, 0
    for _ in range(draws):
        cols = []
        for p in parts:
            g, hide = PARTS[p]
            idx = train if g is None else train[group == g]
            cols.append(flat_grad(task["loss"](model, pick(idx), hide).mean(), params))
        G = G + torch.stack(cols, 1) / draws
        g_val = g_val + flat_grad(sum(w * task["loss"](model, pick(idx), 0.0).mean()
                                      for w, idx in zip(importance, task["val"].values())), params) / draws
    fit, _ = nnls(G.double().cpu().numpy(), g_val.double().cpu().numpy())
    if fit.sum() <= 0:
        return q
    return keep * q + (1 - keep) * torch.tensor(fit / fit.sum(), dtype=q.dtype, device=device)


def run_method(task, method, seed, epochs, batch, lr, wd, device, importance=None):
    importance = importance or [1.0 / len(task["val"])] * len(task["val"])
    weighted = lambda scores: float(np.dot(importance, list(scores.values())))
    torch.manual_seed(seed)
    model = task["make_model"]().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    gen = torch.Generator(device=device).manual_seed(seed)
    train, group = task["train"], task["group"]
    parts, adaptive = METHODS.get(method, (["all"], False))
    p_hide = task["hide"].get(method, 0.0)
    q = torch.full((len(parts),), 1.0 / len(parts), device=device)
    if method.startswith("grid_"):  # fixed mix, e.g. grid_0.5_0.25_0.25 = easy / hard / hidden
        parts, q = ["easy", "hard", "hidden"], torch.tensor([float(x) for x in method.split("_")[1:]], device=device)
    best, curve = None, []
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(train), generator=gen, device=device).split(batch):
            idx, g = train[i], group[i]
            shown = task["loss"](model, idx, p_hide)
            hidden = task["loss"](model, idx, 1.0) if "hidden" in parts else None
            loss = 0
            for k, p in enumerate(parts):
                grp, hide = PARTS[p]
                losses = hidden if hide else shown
                if grp is not None:
                    losses = losses[g == grp]
                if len(losses):
                    loss = loss + q[k] * losses.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        if adaptive:
            q = refit_q(task, model, params, parts, q, gen, device, importance)
        with torch.no_grad():
            val = {s: task["score"](model, idx) for s, idx in task["val"].items()}
            test = {s: task["score"](model, idx) for s, idx in task["test"].items()}
        curve.append({"q": q.tolist(), "val": val, "test": test})
        if best is None or weighted(val) > weighted(curve[best]["val"]):
            best = epoch
    return {"best_epoch": best, **curve[best]["test"], "parts": parts, "q_curve": [c["q"] for c in curve],
            "val_mean": weighted(curve[best]["val"]), "val": curve[best]["val"], "importance": importance}


def beijing_task(seed, device):
    """Beijing multi-station air quality (UCI): hourly PM2.5 at 12 stations. Always-there signal: the
    station's own weather, time of day and season. Easy signal: the PM2.5 reading of its most similar
    other station at the same hour. Hard cases are the hours when that station's sensor was down --
    natural in training, validation and test, so nothing is hidden for evaluation."""
    import glob
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{HERE}/data/beijing/PRSA_Data_*/*.csv"))])
    d["t"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
    d["pm"] = np.log1p(d["PM2.5"])
    wide = d.pivot(index="t", columns="station", values="pm")
    early = wide[wide.index < "2015-09-01"]
    corr = early.corr().values - 2 * np.eye(wide.shape[1])
    partner = dict(zip(wide.columns, wide.columns[corr.argmax(1)]))
    d["partner"] = wide.stack(future_stack=True).reindex(list(zip(d["t"], d["station"].map(partner)))).values
    weather = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    d = d.dropna(subset=weather + ["wd", "pm"]).reset_index(drop=True)
    tr_rows = (d["t"] < "2015-09-01").values
    mu, sd = d.loc[tr_rows, "pm"].mean(), d.loc[tr_rows, "pm"].std()
    z = lambda c: ((d[c] - d.loc[tr_rows, c].mean()) / d.loc[tr_rows, c].std()).values[:, None]
    hour, doy = 2 * np.pi * d["hour"].values / 24, 2 * np.pi * d["t"].dt.dayofyear.values / 365.25
    always = np.concatenate([z(c) for c in weather] + [pd.get_dummies(d["wd"]).values, pd.get_dummies(d["station"]).values,
                             np.stack([np.sin(hour), np.cos(hour), np.sin(doy), np.cos(doy)], 1)], 1).astype(np.float32)
    missing = d["partner"].isna().values
    easy = np.stack([np.where(missing, 0.0, (d["partner"].values - mu) / sd), (~missing).astype(float)], 1).astype(np.float32)
    A, E = torch.tensor(always, device=device), torch.tensor(easy, device=device)
    Y = torch.tensor(((d["pm"].values - mu) / sd).astype(np.float32), device=device)
    t = lambda a: torch.tensor(np.where(a)[0], device=device)
    va_rows, te_rows = ((d["t"] >= "2015-09-01") & (d["t"] < "2016-06-01")).values, (d["t"] >= "2016-06-01").values

    def loss(model, idx, hide):
        e = E[idx]
        if hide:
            e = e * (torch.rand(len(idx), 1, device=device) >= hide)
        return (model(torch.cat([A[idx], e], 1)).squeeze(1) - Y[idx]) ** 2

    def score(model, idx):
        return -loss(model, idx, 0.0).mean().sqrt().item()

    split = lambda rows: {"neighbour_available": t(rows & ~missing), "neighbour_down": t(rows & missing)}
    return {"make_model": lambda: mlp(A.shape[1] + 2, 128, 2), "loss": loss, "score": score, "train": t(tr_rows),
            "group": torch.tensor(missing[tr_rows], device=device).long(), "val": split(va_rows),
            "test": split(te_rows), "hide": {"hide_0.2": 0.2, "hide_0.5": 0.5}}


def synthetic_task(seed, device, kind, share, n=(20000, 5000, 10000)):
    """Controlled task with two dials. y = teacher(u) + noise is the always-there relationship; the easy
    signal is v = y + small noise. A fraction `share` of training examples are hard cases, of one `kind`:
    "missing" (v absent) or "misleading" (v copied from another example, with nothing to mark it).
    Validation and test are half hard cases. Hiding v gives the model the same input as a missing v."""
    g = torch.Generator().manual_seed(1000 + seed)
    W1, W2 = torch.randn(16, 32, generator=torch.Generator().manual_seed(0)), torch.randn(32, generator=torch.Generator().manual_seed(1))
    N = sum(n)
    u = torch.randn(N, 16, generator=g)
    clean = torch.tanh(u @ W1 / 4) @ W2 / 32 ** 0.5 * 2
    y = clean + 0.5 * torch.randn(N, generator=g)
    p_hard = torch.full((N,), 0.5); p_hard[:n[0]] = share
    hard = torch.rand(N, generator=g) < p_hard
    v = y + 0.2 * torch.randn(N, generator=g)
    flag = torch.ones(N)
    if kind == "missing":
        v, flag = v * ~hard, flag * ~hard
    else:
        v = torch.where(hard, v[torch.randperm(N, generator=g)], v)
    U, E, Y, hard = u.to(device), torch.stack([v, flag], 1).to(device), y.to(device), hard.to(device)
    idx = torch.arange(N, device=device)
    tr, va, te = idx[:n[0]], idx[n[0]:n[0] + n[1]], idx[n[0] + n[1]:]

    def loss(model, i, hide):
        e = E[i]
        if hide:
            e = e * (torch.rand(len(i), 1, device=device) >= hide)
        return (model(torch.cat([U[i], e], 1)).squeeze(1) - Y[i]) ** 2

    split = lambda i: {"easy_signal_good": i[~hard[i]], "hard_case": i[hard[i]]}
    return {"make_model": lambda: mlp(18, 64, 2), "loss": loss, "train": tr, "group": hard[tr].long(),
            "score": lambda model, i: -loss(model, i, 0.0).mean().sqrt().item(),
            "val": split(va), "test": split(te), "hide": {"hide_0.5": 0.5}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["cmnist", "movielens", "beijing", "synthetic"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--grid", action="store_true", help="run the grid of fixed mixes instead of the methods")
    ap.add_argument("--importance", type=float, nargs="+", default=None,
                    help="run combo_val_match once per given weight on the hard-case setting (the rest goes to the other)")
    args = ap.parse_args()
    device = f"cuda:{args.gpu}" if args.gpu is not None else "cpu"
    if args.dataset == "cmnist":
        variants = {f"wrong={w}": (lambda s, w=w: cmnist_task(s, device, w)) for w in (0.05, 0.15, 0.25)}
        hp = dict(epochs=15, batch=256, lr=1e-3, wd=1e-4)
    elif args.dataset == "movielens":
        variants = {"movielens": lambda s: movielens_task(s, device)}
        hp = dict(epochs=12, batch=2048, lr=1e-3, wd=1e-6)
    elif args.dataset == "synthetic":
        variants = {f"{k}_{sh}": (lambda s, k=k, sh=sh: synthetic_task(s, device, k, sh))
                    for k in ("missing", "misleading") for sh in (0.005, 0.02, 0.1, 0.25)}
        hp = dict(epochs=30, batch=256, lr=1e-3, wd=1e-5)
    else:
        variants = {"beijing": lambda s: beijing_task(s, device)}
        hp = dict(epochs=12, batch=1024, lr=1e-3, wd=1e-5)
    kind = "grid" if args.grid else "importance" if args.importance else "combo"
    out, path = {}, os.path.join(HERE, "results", f"{kind}_{args.dataset}.json")
    # Fair baseline: every fixed easy/hard/hidden mix on a 0.25 grid that keeps some weight on easy cases;
    # the best one per seed is then picked on validation.
    grid = [f"grid_{a / 4}_{b / 4}_{(4 - a - b) / 4}" for a in range(1, 5) for b in range(0, 5 - a)]
    for name, build in variants.items():
        for seed in range(args.seeds):
            task = build(seed)
            if args.importance:  # settings are ordered (easy signal holds, hard case) in every task
                for w in args.importance:
                    out.setdefault(name, {}).setdefault(f"hard_weight={w}", []).append(
                        run_method(task, "combo_val_match", seed, device=device, importance=[1 - w, w], **hp))
            else:
                for m in grid if args.grid else list(METHODS) + list(task["hide"]):
                    out.setdefault(name, {}).setdefault(m, []).append(run_method(task, m, seed, device=device, **hp))
            json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
