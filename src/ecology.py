"""What identification errors do to ecological estimates: simulated surveys built from the saved field predictions.

Each simulated survey draws a community of the 20 field species, samples photographs of them and replaces every true name by the
name that one trained run gave to that photograph. Nothing is trained. Photographs are split per species into two contiguous blocks
of file order (repeated shots of a leaf are mostly consecutive): one block supplies labelled photographs to estimate the
confusion matrix, the other supplies the survey. Communities are uneven, intermediate or even (Dirichlet 0.3, 1, 3).
The correction is maximum likelihood by EM; whether to correct and when to stop is chosen by two-fold cross-validation
within the labelled photographs of each survey (rule fixed before its results were seen).

  python -m src.ecology results/runs --out results/ecology.csv
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.make_figures import field_scores
from src.make_tables import collect

MODELS = [("ConvNeXt-T plain", "main", "convnext_tiny", "plain"), ("ConvNeXt-T strip pooling", "main", "convnext_tiny", "strip"),
          ("ConvNeXt-T strip pooling, strong aug.", "strongaug", "convnext_tiny", "strip"),
          ("ViT-S/16 plain", "main", "vit_small", "plain"), ("ViT-S/16 mask pooling", "main", "vit_small", "maskpool"),
          ("BioCLIP 2 plain", "main", "bioclip2", "plain")]
LABELLED = (5, 10)  # labelled field photographs per species used for the correction
ALPHAS = {"uneven": 0.3, "medium": 1.0, "even": 3.0}  # Dirichlet parameter of the communities
STOPS, ML = (1, 3, 10, 30, 100), 500  # EM iterations to choose from; iterations of the unregularised estimate
SURVEYS, PHOTOS, CV = 1000, 500, 10  # simulated surveys per model, photographs per survey, communities per cross-validation fold
SITES, PER_SITE, PSI, NEED = 100, 20, 0.3, (1, 2, 3)  # occupancy: sites, photographs per site, true occupancy, photographs needed for a record


def em(counts, conf, stops):
    """EM for the compositions behind predicted counts (B x J x S), given P(predicted | true) in the rows of conf (B x S x S)."""
    p = counts / counts.sum(-1, keepdims=True)
    th, out = np.full(p.shape, 1 / p.shape[-1]), {}
    for i in range(1, max(stops) + 1):
        th = th * ((p / (th @ conf)) @ conf.transpose(0, 2, 1))
        if i in stops:
            out[i] = th
    return out


def rows(pred, S, prior=0.5):
    """Labelled predictions (B x S x m) -> P(predicted | true), starting from half a photograph spread over all names."""
    c = (pred[..., None] == np.arange(S)).sum(2) + prior / S
    return c / c.sum(-1, keepdims=True)


def bray(a, b):
    return 0.5 * np.abs(a - b).sum(-1)


def choose_stop(lab, S, rng):
    """Two-fold cross-validation within the labelled photographs (B x S x m): EM iterations per survey, 0 = leave the counts alone."""
    h, err = lab.shape[2] // 2, 0
    for a, b in ((lab[..., :h], lab[..., h:]), (lab[..., h:], lab[..., :h])):
        th = rng.dirichlet(np.ones(S), (len(lab), CV))
        got = th @ rows(b, S, 1e-9)
        fit = em(got, rows(a, S), STOPS)
        err = err + np.stack([bray(e, th).mean(1) for e in (got, *fit.values())])
    return np.array((0, *STOPS))[err.argmin(0)]


def shannon(p):
    return -(p * np.log(np.where(p > 0, p, 1))).sum(-1)


def split(y, S, rng):
    """Per species: (labelled block, survey block), contiguous in file order from a random starting point."""
    out = []
    for s in range(S):
        i = np.roll(np.flatnonzero(y == s), rng.integers((y == s).sum()))
        out.append((i[: len(i) // 2], i[len(i) // 2:]))
    return out


def simulate(preds, y, S, rng, surveys=SURVEYS):
    """preds: predicted species (0..S-1) of every photograph, one row per run. Returns one row per simulated survey."""
    lab, known = np.zeros((surveys, S, max(LABELLED)), int), np.zeros((surveys, S, S))
    true, got = {a: np.zeros((surveys, S)) for a in ALPHAS}, {a: np.zeros((surveys, S)) for a in ALPHAS}
    for k in range(surveys):
        pred, blocks = preds[rng.integers(len(preds))], split(y, S, rng)
        for s, (l, v) in enumerate(blocks):
            lab[k, s] = pred[rng.choice(l, lab.shape[2], replace=False)]
            known[k, s] = np.bincount(pred[v], minlength=S) + 0.5 / S
        for a, alpha in ALPHAS.items():
            true[a][k] = rng.multinomial(PHOTOS, rng.dirichlet(np.full(S, alpha)))
            pick = np.concatenate([rng.choice(blocks[s][1], int(true[a][k, s])) for s in range(S)])
            got[a][k] = np.bincount(pred[pick], minlength=S)
    known /= known.sum(-1, keepdims=True)
    stop = {m: choose_stop(lab[..., :m], S, rng) for m in LABELLED}
    r = {f"stop_{m}": stop[m] for m in LABELLED}
    for a in ALPHAS:
        t, g = true[a] / PHOTOS, got[a] / PHOTOS
        est = {"raw": g, "equal": np.full_like(g, 1 / S), "known": em(g[:, None], known, (ML,))[ML][:, 0]}
        for m in LABELLED:
            fit = em(g[:, None], rows(lab[..., :m], S), (*STOPS, ML))
            est[f"ml{m}"] = fit[ML][:, 0]
            est[f"cv{m}"] = np.where(stop[m][:, None] == 0, g, sum(fit[i][:, 0] * (stop[m][:, None] == i) for i in STOPS))
        r |= {f"{a}_bray_{n}": bray(e, t) for n, e in est.items()}
        r |= {f"{a}_shannon_{n}": np.abs(shannon(est[n]) - shannon(t)) for n in ("raw", "equal")}
        r[f"{a}_beats_equal"] = r[f"{a}_bray_raw"] < r[f"{a}_bray_equal"]
        r |= {f"{a}_cv{m}_helps": r[f"{a}_bray_cv{m}"] < r[f"{a}_bray_raw"] for m in LABELLED}
        seen = true[a] >= 5
        r[f"{a}_off2"] = (((got[a] > 2 * true[a]) | (got[a] < true[a] / 2)) & seen).sum(1) / seen.sum(1)
    return pd.DataFrame(r)


def occupancy(preds, y, S, rng, reps=100):
    """For every number of photographs needed for a record: share of false records, and share of occupied sites that are recorded."""
    out = []
    for _ in range(reps):
        pred, idx = preds[rng.integers(len(preds))], [np.flatnonzero(y == s) for s in range(S)]
        z, n = rng.random((SITES, S)) < PSI, np.zeros((SITES, S), int)
        for i in range(SITES):
            here = np.flatnonzero(z[i])
            if len(here):
                n[i] = np.bincount([pred[rng.choice(idx[s])] for s in rng.choice(here, PER_SITE)], minlength=S)
        out.append([f((n >= k)) for k in NEED for f in (lambda b: (b & ~z).sum() / max(b.sum(), 1), lambda b: (b & z).sum() / z.sum())])
    return dict(zip([f"occ_{f}_{k}" for k in NEED for f in ("false", "found")], np.mean(out, 0)))


def one_model(job):
    name, dirs = job
    sc = [field_scores(d) for d in dirs]
    y, S, preds = sc[0][1], len(sc[0][2]), np.stack([s[0].argmax(1) for s in sc])
    if name == "Correct names":  # reference for the occupancy table
        return dict(model=name, **occupancy(y[None], y, S, np.random.default_rng(0)))
    assert all((s[1] == y).all() for s in sc) and len(sc) in (15, 25)
    t = simulate(y[None], y, S, np.random.default_rng(1), 20)  # self-check: a perfect classifier makes no error and is left alone
    assert t.filter(regex="bray_raw|off2|stop").to_numpy().max() == 0 and t.filter(regex="bray_cv").to_numpy().max() == 0
    r = simulate(preds, y, S, np.random.default_rng(0))  # the same seed for every model
    q = r.filter(like="bray_raw").quantile([0.025, 0.975])
    return dict(model=name, runs=len(sc), accuracy=(preds == y).mean(), **r.mean().to_dict(), **{f"{c}_lo": q[c].iloc[0] for c in q},
                **{f"{c}_hi": q[c].iloc[1] for c in q}, **occupancy(preds, y, S, np.random.default_rng(0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/ecology.csv")
    a = ap.parse_args()
    df = collect(Path(a.root))
    jobs = [(n, list(df[(df.exp == e) & (df.backbone == b) & (df.model == m)].run_dir)) for n, e, b, m in MODELS]
    jobs.append(("Correct names", jobs[0][1][:1]))
    with Pool(4) as pool:
        r = pd.DataFrame(pool.map(one_model, jobs, chunksize=1))
    r.round(4).to_csv(a.out, index=False)
    print(r.round(3).T.to_string())
    m, ref, tex = r.iloc[:-1], r.iloc[-1], lambda s: s.replace("BioCLIP 2", "BioCLIP~2")
    L = ["\\begin{tabular}{lcccccccccc}", "\\toprule", " & & \\multicolumn{3}{c}{Uneven communities} & \\multicolumn{3}{c}{Intermediate} & \\multicolumn{3}{c}{Even} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}", "Model & Accuracy" + " & None & 10 labelled & Known" * 3 + " \\\\", "\\midrule",
         "All species equally common & -- & " + " & ".join(f"{m[f'{c}_bray_equal'].mean():.2f} & -- & --" for c in ALPHAS) + " \\\\", "\\midrule"]
    L += [f"{tex(x.model)} & {100 * x.accuracy:.1f} & " + " & ".join(f"{x[f'{c}_bray_{e}']:.2f}" for c in ALPHAS for e in ("raw", "cv10", "known")) + " \\\\"
          for _, x in m.iterrows()]
    Path("paper/figures/tab_ecology.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]), encoding="utf-8")
    L = ["\\begin{tabular}{lcccccc}", "\\toprule", " & \\multicolumn{3}{c}{False records} & \\multicolumn{3}{c}{Occupied sites recorded} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Photographs needed for a record & " + " & ".join([str(k) for k in NEED] * 2) + " \\\\", "\\midrule"]
    L += [f"{tex(x.model)} & " + " & ".join(f"{100 * x[f'occ_{f}_{k}']:.0f}" for f in ("false", "found") for k in NEED) + " \\\\" for _, x in pd.concat([r.iloc[-1:], m]).iterrows()]
    Path("paper/figures/tab_occupancy.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]), encoding="utf-8")
