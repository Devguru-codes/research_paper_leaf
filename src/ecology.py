"""What identification errors do to ecological estimates: simulated surveys built from the saved field predictions.

Each simulated survey draws a community of the 20 field species, samples photographs of them and replaces every true name by the
name that one trained run gave to that photograph. Nothing is trained. Photographs are split per species into two contiguous blocks
of file order (repeated shots of a leaf are mostly consecutive): one block supplies labelled photographs to estimate the
confusion matrix, the other supplies the survey.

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
LABELLED = (2, 5, 10)  # labelled field photographs per species used for the correction
SURVEYS, PHOTOS = 1000, 500  # simulated surveys per model, photographs per survey
SITES, PER_SITE, PSI = 100, 20, 0.3  # occupancy: sites, photographs per site, true occupancy of every species


def correct(counts, conf, iters=500):
    """Maximum-likelihood compositions behind predicted counts (B x S), given P(predicted | true) in the rows of conf (B x S x S); EM."""
    th = np.full(counts.shape, 1 / counts.shape[1])
    for _ in range(iters):
        th = th * np.einsum("bsk,bk->bs", conf, counts / np.einsum("bs,bsk->bk", th, conf)) / counts.sum(1, keepdims=True)
    return th


def shannon(p):
    p = p[p > 0]
    return -(p * np.log(p)).sum()


def split(y, S, rng):
    """Per species: (labelled block, survey block), contiguous in file order from a random starting point."""
    out = []
    for s in range(S):
        i = np.roll(np.flatnonzero(y == s), rng.integers((y == s).sum()))
        out.append((i[: len(i) // 2], i[len(i) // 2:]))
    return out


def simulate(preds, y, S, rng, surveys=SURVEYS):
    """preds: predicted species (0..S-1) of every photograph, one row per run. Returns one row per simulated survey."""
    true, got, conf = np.zeros((surveys, S)), np.zeros((surveys, S)), {m: np.full((surveys, S, S), 0.5 / S) for m in (*LABELLED, "known")}
    for k in range(surveys):  # conf starts from a weak prior: half a photograph spread over all names
        pred, blocks = preds[rng.integers(len(preds))], split(y, S, rng)
        true[k] = rng.multinomial(PHOTOS, rng.dirichlet(np.ones(S)))
        pick = np.concatenate([rng.choice(blocks[s][1], int(true[k, s])) for s in range(S)])
        got[k] = np.bincount(pred[pick], minlength=S)
        for s in range(S):
            lab = rng.permutation(blocks[s][0])
            for m in LABELLED:
                np.add.at(conf[m][k, s], pred[lab[:m]], 1)
            np.add.at(conf["known"][k, s], pred[blocks[s][1]], 1)  # error rates of the surveyed photographs themselves
    est = {"raw": got / PHOTOS, "equal": np.full((surveys, S), 1 / S)}  # equal: no classifier, every species assumed equally common
    est |= {str(m): correct(got, c / c.sum(2, keepdims=True)) for m, c in conf.items()}
    r = {f"bray_{n}": 0.5 * np.abs(e - true / PHOTOS).sum(1) for n, e in est.items()}
    r |= {f"shannon_{n}": [shannon(a) - shannon(b / PHOTOS) for a, b in zip(e, true)] for n, e in est.items()}
    seen = true >= 5
    r["off2"] = (((got > 2 * true) | (got < true / 2)) & seen).sum(1) / seen.sum(1)
    return pd.DataFrame(r)


def occupancy(preds, y, S, rng, reps=100):
    """Mean share of sites where a species is recorded at least once: with true names and with predicted names."""
    out = []
    for _ in range(reps):
        pred, idx = preds[rng.integers(len(preds))], [np.flatnonzero(y == s) for s in range(S)]
        z = rng.random((SITES, S)) < PSI
        a, b, fp = np.zeros((SITES, S), bool), np.zeros((SITES, S), bool), 0
        for i in range(SITES):
            here = np.flatnonzero(z[i])
            if len(here):
                sp = rng.choice(here, PER_SITE)
                a[i, sp] = True
                b[i, [pred[rng.choice(idx[s])] for s in sp]] = True
        out.append((a.mean(), b.mean(), (b & ~z).sum() / max(b.sum(), 1)))
    return np.mean(out, 0)


def one_model(job):
    name, dirs = job
    sc = [field_scores(d) for d in dirs]
    y, S, preds = sc[0][1], len(sc[0][2]), np.stack([s[0].argmax(1) for s in sc])
    assert all((s[1] == y).all() for s in sc) and len(sc) in (15, 25)
    t = simulate(y[None], y, S, np.random.default_rng(1), 20)  # self-check: a perfect classifier makes no error
    assert t.bray_raw.max() == 0 and t.off2.max() == 0
    r = simulate(preds, y, S, np.random.default_rng(0))  # the same seed, so the same surveys, for every model
    o, q = occupancy(preds, y, S, np.random.default_rng(0)), r.quantile([0.025, 0.975])
    return dict(model=name, runs=len(sc), accuracy=(preds == y).mean(), **r.mean().to_dict(), **{f"{c}_lo": q[c].iloc[0] for c in r},
                **{f"{c}_hi": q[c].iloc[1] for c in r}, occ_true_names=o[0], occ_predicted=o[1], occ_false_share=o[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/ecology.csv")
    a = ap.parse_args()
    df = collect(Path(a.root))
    jobs = [(n, list(df[(df.exp == e) & (df.backbone == b) & (df.model == m)].run_dir)) for n, e, b, m in MODELS]
    with Pool(5) as pool:
        r = pd.DataFrame(pool.map(one_model, jobs))
    r.round(4).to_csv(a.out, index=False)
    print(r[[c for c in r if not c.endswith(("_lo", "_hi"))]].round(3).T.to_string())
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule", " & & \\multicolumn{4}{c}{Error in species composition (Bray--Curtis)} & Counts off & "
             "\\multicolumn{2}{c}{Species-by-site records} \\\\", "\\cmidrule(lr){3-6}\\cmidrule(lr){8-9}",
             "Model & Accuracy & Uncorrected & 5 labelled & 10 labelled & Rates known & $>2\\times$ & Share of sites & False \\\\", "\\midrule",
             f"Correct names & 100 & 0 & -- & -- & -- & 0 & {100 * r.occ_true_names[0]:.0f} & 0 \\\\",
             f"All species equally common & -- & {r.bray_equal[0]:.2f} & -- & -- & -- & -- & -- & -- \\\\", "\\midrule"]
    for _, m in r.iterrows():
        lines.append(f"{m.model.replace('BioCLIP 2', 'BioCLIP~2')} & {100 * m.accuracy:.1f} & {m.bray_raw:.2f} [{m.bray_raw_lo:.2f}, {m.bray_raw_hi:.2f}] & "
                     f"{m.bray_5:.2f} & {m.bray_10:.2f} & {m.bray_known:.2f} & {100 * m.off2:.0f} & {100 * m.occ_predicted:.0f} & {100 * m.occ_false_share:.0f} \\\\")
    Path("paper/figures/tab_ecology.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), encoding="utf-8")
