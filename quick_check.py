"""Quick suitability check for candidate datasets: does plain training on the raw data clearly fail in
one setting, compared with reference models (trained for that setting alone, or with the settings
given equal weight)? No new optimiser here -- only the references that tell us whether a dataset has
a problem worth fixing.

    python quick_check.py cmnist|physionet|movielens [--seeds 5] [--gpu 3]
"""
import argparse, glob, json, os, re, struct
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
MNIST_DIR = os.path.join(HERE, "data/MNIST/raw")
P12_DIR = os.path.join(HERE, "data/physionet2012")
ML_DIR = os.path.join(HERE, "data/ml-1m")


def mlp(d_in, hidden=256, layers=2, dropout=0.0):
    mods, d = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, 1))


def fit(model, forward, n, loss_fn, epochs, batch, lr, wd, gen, weights=None):
    """Minibatch Adam. forward(idx) -> (prediction, target); weights are per-example loss weights."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(n, generator=gen, device=gen.device).split(batch):
            pred, target = forward(idx)
            loss = loss_fn(pred, target)
            loss = (loss * weights[idx]).sum() / weights[idx].sum() if weights is not None else loss.mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()


def balance(group):
    """Per-example weights that give each group the same total weight."""
    w = torch.zeros(len(group), device=group.device)
    for g in group.unique():
        w[group == g] = 1.0 / (group == g).float().mean()
    return w / w.mean()


# ----------------------------------------------------------------------------- Colored MNIST
def read_idx(path):
    with open(path, "rb") as f:
        _, _, dims = struct.unpack(">HBB", f.read(4))
        shape = struct.unpack(">" + "I" * dims, f.read(4 * dims))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def run_cmnist(seeds, device):
    """IRM's Colored MNIST: label = digit >= 5 with 25% label noise (so shape tops out at 75%); colour
    disagrees with the label for a fraction `wrong` of training images, and for half the test images
    so both settings are equally represented."""
    X = torch.tensor(read_idx(f"{MNIST_DIR}/train-images-idx3-ubyte")[:, ::2, ::2] / 255.0, dtype=torch.float32)
    D = torch.tensor(read_idx(f"{MNIST_DIR}/train-labels-idx1-ubyte").astype(np.int64))
    out = {}
    for wrong in (0.05, 0.15, 0.25):
        for seed in seeds:
            g = torch.Generator().manual_seed(seed)
            perm = torch.randperm(len(X), generator=g)
            tr, te = perm[:50000], perm[50000:]
            y = ((D >= 5).float() + (torch.rand(len(X), generator=g) < 0.25).float()) % 2
            p_wrong = torch.full((len(X),), wrong); p_wrong[te] = 0.5
            disagree = torch.rand(len(X), generator=g) < p_wrong
            colour = ((y + disagree.float()) % 2).long()
            col = torch.zeros(len(X), 2, 14, 14)
            col[torch.arange(len(X)), colour] = X
            grey = torch.stack([X, X], 1) / 2
            col, grey, yd, dis = col.flatten(1).to(device), grey.flatten(1).to(device), y.to(device), disagree.to(device)
            tr, te = tr.to(device), te.to(device)
            bce = nn.BCEWithLogitsLoss(reduction="none")
            configs = {"plain": (col, None), "colour_removed": (grey, None),
                       "equal_weight": (col, balance(dis[tr].long()))}
            for name, (inp, w) in configs.items():
                torch.manual_seed(seed)
                model = mlp(392).to(device)
                gen = torch.Generator(device=device).manual_seed(seed)
                fit(model, lambda i: (model(inp[tr[i]]).squeeze(1), yd[tr[i]]), len(tr), bce, 15, 256, 1e-3, 1e-4, gen, w)
                with torch.no_grad():
                    correct = ((model(inp[te]).squeeze(1) > 0).float() == yd[te]).float()
                res = {"colour_right": correct[~dis[te]].mean().item(), "colour_wrong": correct[dis[te]].mean().item()}
                out.setdefault(f"wrong={wrong}", {}).setdefault(name, []).append(res)
    return out


# ----------------------------------------------------------------------------- PhysioNet 2012
STATIC = ["Age", "Gender", "Height", "Weight", "ICUType"]
BASIC = ["HR", "Temp", "GCS", "Urine", "NISysABP", "NIDiasABP", "NIMAP", "SysABP", "DiasABP", "MAP", "RespRate",
         "MechVent", "BUN", "Creatinine", "HCT", "Platelets", "WBC", "Na", "HCO3", "K", "Mg", "Glucose"]
# Tests ordered for only some patients -- the informative-but-not-always-there signal.
EXTRA = ["pH", "PaCO2", "PaO2", "FiO2", "SaO2", "Lactate", "AST", "ALT", "Bilirubin", "ALP", "Albumin",
         "TroponinT", "TroponinI", "Cholesterol"]
STATS = 5  # mean, min, max, last, present


def load_p12():
    cache = os.path.join(HERE, "data/p12_features.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], z["y"], z["split"]
    names = STATIC + BASIC + EXTRA
    rows, labels, split = [], [], []
    for s, part in enumerate("abc"):
        outcome = {}
        for line in open(f"{P12_DIR}/Outcomes-{part}.txt").read().splitlines()[1:]:
            f = line.split(",")
            outcome[f[0]] = int(f[5])
        for path in sorted(glob.glob(f"{P12_DIR}/set-{part}/*.txt")):
            vals = {}
            for line in open(path).read().splitlines()[1:]:
                _, p, v = line.split(",")
                if p in names and (float(v) >= 0 or p not in STATIC):
                    vals.setdefault(p, []).append(float(v))
            row = []
            for p in names:
                v = vals.get(p)
                row += [np.mean(v), np.min(v), np.max(v), v[-1], 1.0] if v else [np.nan] * 4 + [0.0]
            rows.append(row); labels.append(outcome[os.path.basename(path)[:-4]]); split.append(s)
    X, y, split = np.array(rows, dtype=np.float32), np.array(labels), np.array(split)
    np.savez(cache, X=X, y=y, split=split)
    return X, y, split


def run_physionet(seeds, device):
    X, y, split = load_p12()
    names = STATIC + BASIC + EXTRA
    present = {p: X[:, i * STATS + 4] > 0 for i, p in enumerate(names)}
    train, test = split < 2, split == 2
    mu, sd = np.nanmean(X[train], 0), np.nanstd(X[train], 0) + 1e-6
    Xn = np.nan_to_num((X - mu) / sd)
    Xn[:, 4::STATS] = X[:, 4::STATS]                      # keep the present flags as 0/1
    extra_cols = np.concatenate([np.arange(names.index(p) * STATS, names.index(p) * STATS + STATS) for p in EXTRA])
    X_hidden = Xn.copy(); X_hidden[:, extra_cols] = 0.0   # every extra test "never taken"
    Xd, Xh, yd = (torch.tensor(a, dtype=torch.float32, device=device) for a in (Xn, X_hidden, y))
    settings = {"no_blood_gas": ~present["pH"], "no_lactate": ~present["Lactate"],
                "no_liver_panel": ~present["ALT"],
                "none_of_these": ~present["pH"] & ~present["Lactate"] & ~present["ALT"]}
    out = {"share_of_train": {k: float(v[train].mean()) for k, v in settings.items()},
           "deaths": float(y[train].mean())}
    bce = nn.BCEWithLogitsLoss(reduction="none")
    tr_all, te_all = np.where(train)[0], np.where(test)[0]

    def train_eval(seed, tr_idx, inp, weights=None):
        torch.manual_seed(seed)
        model = mlp(Xd.shape[1], 64, 2, 0.3).to(device)
        gen = torch.Generator(device=device).manual_seed(seed)
        tr = torch.tensor(tr_idx, device=device)
        fit(model, lambda i: (model(inp[tr[i]]).squeeze(1), yd[tr[i]]), len(tr), bce, 30, 128, 1e-3, 1e-3, gen, weights)
        return lambda x: model(x[torch.tensor(te_all, device=device)]).squeeze(1).detach().cpu().numpy()

    def auc(score, mask=None):
        m = np.ones(len(te_all), bool) if mask is None else mask[te_all]
        return float(roc_auc_score(y[te_all][m], score[m]))

    for seed in seeds:
        plain = train_eval(seed, tr_all, Xd)
        basic = train_eval(seed, tr_all, Xh)
        s_plain, s_plain_hidden, s_basic = plain(Xd), plain(Xh), basic(Xh)
        res = {"everyone": {"plain": auc(s_plain), "plain_extras_hidden": auc(s_plain_hidden),
                            "trained_without_extras": auc(s_basic)}}
        for name, mask in settings.items():
            only = train_eval(seed, np.where(train & mask)[0], Xd)
            w = balance(torch.tensor(mask[tr_all], device=device).long())
            equal = train_eval(seed, tr_all, Xd, w)
            res[name] = {"plain": auc(s_plain, mask), "trained_on_this_setting_only": auc(only(Xd), mask),
                         "equal_weight": auc(equal(Xd), mask), "equal_weight_other_setting": auc(equal(Xd), ~mask),
                         "plain_other_setting": auc(s_plain, ~mask)}
        out.setdefault("runs", []).append(res)
    return out


# ----------------------------------------------------------------------------- MovieLens-1M
class Rater(nn.Module):
    def __init__(self, n_users, n_items, use_item_id, d=32):
        super().__init__()
        self.user, self.item = nn.Embedding(n_users, d), nn.Embedding(n_items + 1, d, padding_idx=0)
        self.gender, self.age, self.job = nn.Embedding(2, 4), nn.Embedding(7, 4), nn.Embedding(21, 8)
        self.use_item_id = use_item_id
        self.net = mlp(d + 16 + 19 + (d if use_item_id else 0), 128, 2)

    def forward(self, u, i, feats, movie, p_hide=0.0):
        parts = [self.user(u), self.gender(feats["gender"][u]), self.age(feats["age"][u]), self.job(feats["job"][u]),
                 feats["content"][movie]]
        if self.use_item_id:
            e = self.item(i)
            if p_hide and self.training:
                e = e * (torch.rand(len(i), 1, device=i.device) >= p_hide)
            parts.append(e)
        return self.net(torch.cat(parts, 1)).squeeze(1)


def run_movielens(seeds, device):
    """Settings: ratings of movies seen in training (known) vs movies held out entirely (new). A movie's
    ID embedding is the easy signal; new movies get the zero vector. `rare_share_one_id` gives training
    movies with < 20 ratings that same zero vector, so the hard case occurs naturally in training."""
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
    U, M, Y = (torch.tensor(r[:, k], device=device) for k in range(3))
    Y = Y.float()
    out = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        movies = np.unique(r[:, 1])
        new = np.zeros(n_items, bool); new[rng.choice(movies, len(movies) // 10, replace=False)] = True
        is_new = new[r[:, 1]]
        known_idx = rng.permutation(np.where(~is_new)[0])
        n_te = len(known_idx) // 10
        te_known, tr = known_idx[:n_te], known_idx[n_te:]
        te_new = np.where(is_new)[0]
        counts = np.bincount(r[tr, 1], minlength=n_items)
        rare = counts < 20
        id_plain = torch.tensor(np.where(new, 0, np.arange(n_items) + 1), device=device)
        id_rare = torch.tensor(np.where(new | rare, 0, np.arange(n_items) + 1), device=device)
        out.setdefault("share_of_train_ratings_from_rare_movies", []).append(float(rare[r[tr, 1]].mean()))
        trd = torch.tensor(tr, device=device)
        mse = nn.MSELoss(reduction="none")
        rare_group = torch.tensor(rare[r[tr, 1]], device=device).long()
        configs = {"plain": (True, id_plain, 0.0, None), "content_only": (False, id_plain, 0.0, None),
                   "rare_share_one_id": (True, id_rare, 0.0, None),
                   "rare_share_one_id_equal_weight": (True, id_rare, 0.0, balance(rare_group)),
                   "random_hiding_0.2": (True, id_plain, 0.2, None)}
        for name, (use_id, ids, p_hide, w) in configs.items():
            torch.manual_seed(seed)
            model = Rater(n_users, n_items, use_id).to(device)
            gen = torch.Generator(device=device).manual_seed(seed)
            fwd = lambda i: (model(U[trd[i]], ids[M[trd[i]]], feats, M[trd[i]], p_hide), Y[trd[i]])
            fit(model, fwd, len(trd), mse, 12, 2048, 1e-3, 1e-6, gen, w)
            res = {}
            with torch.no_grad():
                for setting, idx in (("known_movies", te_known), ("new_movies", te_new)):
                    t = torch.tensor(idx, device=device)
                    res[setting] = ((model(U[t], ids[M[t]], feats, M[t]) - Y[t]) ** 2).mean().sqrt().item()
            out.setdefault(name, []).append(res)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["cmnist", "physionet", "movielens"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    device = f"cuda:{args.gpu}" if args.gpu is not None else "cpu"
    result = {"cmnist": run_cmnist, "physionet": run_physionet, "movielens": run_movielens}[args.dataset](
        list(range(args.seeds)), device)
    path = os.path.join(HERE, "results", f"{args.dataset}.json")
    json.dump(result, open(path, "w"), indent=1)
    print("saved", path)
