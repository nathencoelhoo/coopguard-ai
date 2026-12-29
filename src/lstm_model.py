"""NumPy LSTM with int8-quantised weights. R_t = P(outbreak active at t + 48 h)."""
import json, pathlib
import numpy as np
from data_generator import generate

ROOT = pathlib.Path(__file__).resolve().parents[1]
H, LEAD, SPAN = 16, 192, 92                     # hidden units; 48 h; 24 hourly inputs
MEAN = np.array([5.8, 29.1, 7.85, 19.5, .14], np.float32)
STD = np.array([1.5, 1.1, .2, 3.5, .13], np.float32)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def windows(X, ponds, times):
    idx = times[:, None] + np.arange(-SPAN, 1, 4)
    return np.concatenate([(X[p][idx] - MEAN) / STD for p in ponds]).astype(np.float32)

def forward(w, x):
    h = c = np.zeros((len(x), H), np.float32); cache = []
    for t in range(x.shape[1]):
        v = np.concatenate([x[:, t], h], 1)
        i, f, o, g = np.split(v @ w["W"] + w["b"], 4, 1)
        i, f, o, g = sig(i), sig(f), sig(o), np.tanh(g)
        prev, c = c, f * c + i * g
        h = o * np.tanh(c); cache.append((v, i, f, o, g, prev, c))
    return sig(h @ w["Wy"] + w["by"]), h, cache

def train(x, y, epochs=8, seed=42):
    rng = np.random.default_rng(seed)
    w = {"W": rng.normal(0, .2, (5 + H, 4 * H)), "b": np.zeros(4 * H),
         "Wy": rng.normal(0, .2, H), "by": np.zeros(1)}
    w["b"][H:2 * H] = 1
    m, s, k = {n: 0 for n in w}, {n: 0 for n in w}, 0
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(x)), len(x) // 128):
            pred, h, cache = forward(w, x[batch])
            d = (pred - y[batch]) / len(batch)
            g = {"W": 0, "b": 0, "Wy": h.T @ d, "by": np.array([d.sum()])}
            dh, dc = d[:, None] * w["Wy"], 0
            for v, i, f, o, gg, prev, c in reversed(cache):
                tc = np.tanh(c)
                dc = dc + dh * o * (1 - tc ** 2)
                dz = np.concatenate([dc * gg * i * (1 - i), dc * prev * f * (1 - f),
                                     dh * tc * o * (1 - o), dc * i * (1 - gg ** 2)], 1)
                g["W"] += v.T @ dz; g["b"] += dz.sum(0)
                dh, dc = (dz @ w["W"].T)[:, 5:], dc * f
            k += 1
            for n in w:
                m[n] = .9 * m[n] + .1 * g[n]; s[n] = .999 * s[n] + .001 * g[n] ** 2
                w[n] = w[n] - .01 * (m[n] / (1 - .9 ** k)) / (np.sqrt(s[n] / (1 - .999 ** k)) + 1e-8)
    return w

def quantise(w):
    out = {}
    for n, v in w.items():
        scale = np.abs(v).max() / 127 or 1
        out[n] = np.round(v / scale).astype(np.int8).astype(np.float32) * np.float32(scale)
    return out

def roc(score, y):
    order = np.argsort(-score); y = y[order]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]; fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    grid = np.linspace(0, 1, 41)
    return auc, [[round(float(a), 3), round(float(np.interp(a, fpr, tpr)), 3)] for a in grid]

def samples(severity=1.0):
    X, active = generate(severity=severity)
    t = np.arange(SPAN, X.shape[1] - LEAD, 24)
    split = lambda ids: (windows(X, ids, t), np.concatenate([active[p, t + LEAD] for p in ids]).astype(float))
    test = [p for p in range(50) if p % 10 >= 7]        # 15 held-out ponds, all basins
    return split([p for p in range(50) if p % 10 < 7]), split(test)

def main():
    (x, y), (xt, yt) = samples()
    w = quantise(train(x, y))
    thr = 0.65                                     # score at the Tier 1 trigger actually used
    score = forward(w, xt)[0]; hit = score >= thr
    auc, curve = roc(score, yt)
    scen = {}
    for name, sev in [("Mild", .6), ("Design", 1.0), ("Severe", 1.4)]:
        _, (a, b) = samples(sev)
        area, pts = roc(forward(w, a)[0], b)
        scen[name] = {"auc": round(area, 3), "points": pts}
    res = {"computed_on_synthetic_holdout": {
               "roc_auc": round(auc, 3), "precision": round(float(yt[hit].mean()), 3),
               "fpr": round(float(hit[yt == 0].mean()), 3), "recall": round(float(hit[yt == 1].mean()), 3),
               "positive_rate": round(float(yt.mean()), 3), "threshold": round(thr, 3)},
           "design_targets": {"roc_auc": .91, "precision": .884, "fpr": .065},
           "note": "Synthetic data only. Targets are goals, not results.", "scenarios": scen}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/metrics.json").write_text(json.dumps(res))
    np.savez(ROOT / "results/model_int8.npz", **w)
    print(res["computed_on_synthetic_holdout"])

if __name__ == "__main__":
    main()
