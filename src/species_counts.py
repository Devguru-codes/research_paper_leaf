"""How often each species is predicted on the raw field photographs, against how often it occurs (mean over runs).

  python -m src.species_counts results/runs --out results/species_counts.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.taxonomy import CLASSES, TAXONOMY
from src.make_figures import field_scores
from src.make_tables import collect
from src.stats import select

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/species_counts.csv")
    a = ap.parse_args()
    df, rows, single = collect(Path(a.root)), [], []
    for bb, m in (("convnext_tiny", "plain"), ("convnext_tiny", "strip"), ("bioclip2", "plain")):
        runs = select(df, m, bb, "main").run_dir
        C, one = 0, []
        for d in runs:
            p, y, seen = field_scores(d)
            c = np.histogram2d(y, p.argmax(1), bins=(np.arange(len(seen) + 1),) * 2)[0]
            C = C + c / len(runs)
            q, b = c.sum(0) / c.sum(1), [TAXONOMY[CLASSES[s]][3] for s in seen].index("Piper betle")
            z = np.load(Path(d) / "preds_dimpsar_raw.npz")["logits"].argmax(1)  # free choice among all 30 species
            one.append(dict(off2=((q > 2) | (q < 0.5)).sum(), betle_ratio=q[b], betle_wrong=1 - c[b, b] / c[:, b].sum(),
                            absent_species=1 - np.isin(z, seen).mean()))
        assert np.allclose(C.sum(), len(y))  # every photograph is counted once per run
        for i, s in enumerate(seen):
            rows.append(dict(backbone=bb, model=m, species=TAXONOMY[CLASSES[s]][3], photographs=C[i].sum(), predicted=C[:, i].sum(),
                             ratio=C[:, i].sum() / C[i].sum(), recall=C[i, i] / C[i].sum(), precision=C[i, i] / C[:, i].sum()))
        for k, v in pd.DataFrame(one).items():
            single.append(dict(backbone=bb, model=m, measure=k, median=v.median(), min=v.min(), max=v.max(), mean=v.mean()))
    s = pd.DataFrame(single).round(4)  # what the user of one trained model would see
    s.to_csv(Path(a.out).with_name("species_counts_single.csv"), index=False)
    print(s.to_string())
    r = pd.DataFrame(rows).round(4)
    r.to_csv(a.out, index=False)
    for k, g in r.groupby(["backbone", "model"], sort=False):
        print(*k, "species whose count is off by more than a factor of two:", int(((g.ratio > 2) | (g.ratio < 0.5)).sum()))
