"""Secondary contrasts of the paper (augmentation, MixStyle, recipe checks, other backbones); uncorrected for multiple tests.

  python -m src.extra_contrasts results/runs --out results/extra_contrasts.csv
"""
import argparse
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.make_tables import collect
from src.robustness import ttest
from src.stats import corrected_ttest, holm
from src.study_contrasts import correctness

LR = {"lr5e-05": "half", "lr0.0002": "twice"}
COMPOUND = ("Azadirachta", "Moringa", "Murraya", "Pongamia")
CNX = "convnext_tiny"
PAIRS = [  # (setting, exp, backbone, a, b)
    *[("strong augmentation", "strongaug", CNX, a, b) for a, b in
      (("patchpool", "plain"), ("maskpool", "patchpool"), ("strip", "maskpool"), ("sva", "strip"))],
    ("MixStyle", "mixstyle", CNX, "strip", "plain"),
    *[("no rotation augmentation", "norot", CNX, a, b) for a, b in
      (("maskpool", "plain"), ("strip", "maskpool"), ("slabonly", "maskpool"), ("sva", "maskpool"))],
    ("no vein loss", "noveinloss", CNX, "strip", "plain"),
    *[(f"{n} learning rate", f"lrsweep/{t}", CNX, "strip", "plain") for t, n in LR.items()],
    *[("standard", "main", bb, m, "plain") for bb in ("efficientnet_b0", "vit_small", "dinov2_small", "bioclip2")
      for m in ("strip", "slabonly", "sva", "maskpool")],
    *[("standard", "main", "vit_small", a, b) for a, b in (("patchpool", "plain"), ("maskpool", "patchpool"), ("strip", "maskpool"), ("slabonly", "maskpool"), ("sva", "maskpool"))],
    ("strong augmentation", "strongaug", "vit_small", "strip", "plain"),
]
CROSS = [  # (setting, exp a, exp b, backbone, model)
    ("MixStyle - standard", "mixstyle", "main", CNX, "plain"), ("MixStyle - standard", "mixstyle", "main", CNX, "strip"),
    ("strong augmentation - MixStyle", "strongaug", "mixstyle", CNX, "plain"),
    *[("strong augmentation - standard", "strongaug", "main", bb, m) for bb, m in ((CNX, "plain"), ("vit_small", "plain"), ("vit_small", "strip"))],
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/extra_contrasts.csv")
    ap.add_argument("--species", default="results/field_per_species.csv")
    ap.add_argument("--bursts", default="results/field_bursts.csv")
    a = ap.parse_args()
    df = collect(Path(a.root))

    @cache
    def by_species(run_dir):
        c, y = correctness(run_dir, "raw")
        return pd.Series(100 * c).groupby(y).mean()

    burst = pd.read_csv(a.bursts)
    w = 1 / burst.groupby("group").label.transform("size").to_numpy()  # every group of repeated shots counts once

    @cache
    def once(run_dir):
        c, y = correctness(run_dir, "raw")
        assert (y == burst.label.to_numpy()).all()
        return 100 * np.average(c, weights=w)

    def runs(exp, bb, model, mode):
        exp, _, tag = exp.partition("/")
        d = df[(df.exp == exp) & (df.backbone == bb) & (df.model == model)]
        d = d[d.tag == tag] if tag else d
        assert not d.duplicated(["fold", "seed"]).any(), (exp, bb, model)
        r = 100 * d.set_index(["fold", "seed"])[f"crossdomain.{mode}.acc20"].astype(float)
        dirs[id(r)] = r, d.set_index(["fold", "seed"]).run_dir  # r is kept, so its id stays unique
        return r

    rows, dirs = [], {}

    def add(setting, bb, name_a, name_b, mode, x, y):
        d = (x - y).dropna()
        if len(d):
            t = corrected_ttest(d.to_numpy())
            k = d.index
            row = dict(setting=setting, backbone=bb, a=name_a, b=name_b, photos=mode, mean_a=x[k].mean(), mean_b=y[k].mean(),
                       diff=t["mean"], lo=t["lo"], hi=t["hi"], p=t["p"], wins=int((d > 0).sum()), runs=len(d))
            if mode == "raw" and id(x) in dirs:  # the same difference with species as the unit, and with repeated shots counted once
                da, db = dirs[id(x)][1][k], dirs[id(y)][1][k]
                s = ttest(np.mean([by_species(p) - by_species(q) for p, q in zip(da, db)], axis=0))
                row |= dict(species_diff=s["mean"], species_lo=s["lo"], species_hi=s["hi"], once_diff=np.mean([once(p) - once(q) for p, q in zip(da, db)]))
            rows.append(row)

    for mode in ("raw", "masked"):
        for setting, exp, bb, m, n in PAIRS:
            add(setting, bb, m, n, mode, runs(exp, bb, m, mode), runs(exp, bb, n, mode))
        for setting, e1, e2, bb, m in CROSS:
            add(setting, bb, m, m, mode, runs(e1, bb, m, mode), runs(e2, bb, m, mode))
    s = pd.read_csv(a.species)
    s = s[~s.species.str.startswith(COMPOUND)]
    g = s.assign(k=s.n * s.acc).groupby(["model", "fold", "seed"])[["k", "n"]].sum()
    g = 100 * g.k / g.n
    add("without compound-leaved species", CNX, "strip", "plain", "raw", g["strip"], g["plain"])
    vit = [r for r in rows if r["backbone"] == "vit_small" and r["photos"] == "raw" and r["runs"] == 15]  # the other rows stay uncorrected
    for r, h in zip(vit, holm([r["p"] for r in vit])):
        r["holm"] = h
    pd.DataFrame(rows).round(3).to_csv(a.out, index=False)
    print(pd.DataFrame(rows).round(2).to_string())
    for m in ("plain", "maskpool", "strip", "slabonly", "sva"):  # accuracy over all 30 classes instead of the 20 that occur
        d = df[(df.exp == "main") & (df.backbone == CNX) & (df.model == m)]
        print(m, "30-way raw", round(100 * d["crossdomain.raw.acc30"].mean(), 1))
