"""Robustness checks of the field-transfer contrasts, from saved predictions only.

  python -m src.robustness duplicates            field photographs of LeafSnap30 that are exact copies
  python -m src.robustness bursts                consecutive DIMPSAR photographs that look alike (needs the images)
  python -m src.robustness report results/kaggle -> results/robustness.json, paper/figures/tab_{robust,frozen}.tex

duplicates: md5 of the original files. A photograph filed under two species has a contradictory label and is
dropped; of other copies one is kept (column `clean`).
bursts: consecutive files of a species whose 32 x 32 grey thumbnails correlate at 0.6 or more form one group
(results/field_bursts.csv). An estimate: front and back of a leaf can be split, similar leaves can be merged.
report (DIMPSAR, raw, ConvNeXt-T): each contrast without the two species whose field leaves do not look like the
studio leaves, at species level (t over the 20 per-species differences), at seed level (t over seed means), and
the leave-one-species-out range; the raw-minus-masked interaction; accuracy with excluded photographs as errors.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import t as tdist

from src.data.taxonomy import CLASSES
from src.make_tables import collect
from src.stats import corrected_ttest, holm, select
from src.study_contrasts import LABEL, contrast, correctness

N_PHOTOS = 2118  # DIMPSAR photographs of the shared species before the masker's exclusions
MISMATCH = ("Syzygium Cumini (Jamun)", "Nyctanthes Arbor-tristis (Parijata)")
CONTRASTS = [("strip", "plain"), ("slabonly", "plain"), ("sva", "plain"), ("maskpool", "patchpool"),
             ("strip", "maskpool"), ("slabonly", "maskpool"), ("sva", "maskpool"), ("leaftoken", "maskpool"),
             ("strip", "leaftoken")]


def duplicates(field: Path = Path("data_leafsnap/field"), index: Path = Path("cache_leafsnap_field/dimpsar_index.csv")):
    df = pd.read_csv(index)[["stem", "src", "label", "usable"]]
    df["src"] = df.src.str.replace("\\", "/")
    df["md5"] = [hashlib.md5((field / s).read_bytes()).hexdigest() for s in df.src]
    df["conflicting"] = df.groupby("md5").label.transform("nunique") > 1
    df["clean"] = df.usable & ~df.conflicting
    df.loc[df.clean & df[df.clean].duplicated("md5").reindex(df.index, fill_value=False), "clean"] = False
    df.to_csv("results/leafsnap_field_duplicates.csv", index=False)
    print(dict(files=len(df), copies=int(df.duplicated("md5").sum()), conflicting=int(df.conflicting.sum()),
               clean=int(df.clean.sum())))


def bursts(photos: Path = Path("results/kaggle/maskhead/dimpsar"), thr=0.6):
    df = pd.read_csv(photos / "dimpsar_index.csv").query("usable").reset_index(drop=True)
    x = np.stack([np.asarray(Image.open(next((photos / "raw").glob(s + ".*"))).convert("L").resize((32, 32)), float).ravel() for s in df.stem])
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    order = df.assign(num=df.src.str.extract(r"(\d+)\D*$")[0].astype(float)).sort_values(["label", "num"]).index.to_numpy()
    new = [True] + [df.label[a] != df.label[b] or (x[a] * x[b]).mean() < thr for a, b in zip(order[:-1], order[1:])]
    df.loc[order, "group"] = np.cumsum(new)
    df[["stem", "label", "group"]].astype({"group": int}).to_csv("results/field_bursts.csv", index=False)
    print(dict(photographs=len(df), groups=int(df.group.nunique())))


def ttest(d: np.ndarray) -> dict:
    """Ordinary one-sample t-test: mean, 95% interval, p."""
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    q = tdist.ppf(0.975, n - 1)
    return dict(mean=m, lo=m - q * se, hi=m + q * se, p=float(2 * tdist.sf(abs(m / se), n - 1)))


def report(root: Path):
    df = collect(root)
    acc = {}  # (model, photos) -> run x photo correctness, runs sorted by (fold, seed)

    def runs(model):
        return select(df, model, "convnext_tiny", "main").sort_index()

    def C(model, mode):
        if (model, mode) not in acc:
            z = [correctness(r, mode) for r in runs(model).run_dir]
            acc[model, mode] = 100 * np.stack([c for c, _ in z]), z[0][1]
        return acc[model, mode]

    def diff(a, b, mode):
        ia, ib = runs(a).index, runs(b).index
        idx = ia.intersection(ib)  # the leaf-token control has seeds 0-2 only
        return C(a, mode)[0][ia.isin(idx)] - C(b, mode)[0][ib.isin(idx)], idx

    y = C("plain", "raw")[1]
    sp = np.unique(y)
    ok = ~np.isin(y, [CLASSES.index(c) for c in MISMATCH])
    burst = pd.read_csv("results/field_bursts.csv")
    assert (burst.label.to_numpy() == y).all()
    w = 1 / burst.groupby("group").label.transform("size").to_numpy()  # every group of repeated shots counts once
    rows = []
    for a, b in CONTRASTS:
        D, idx = diff(a, b, "raw")
        Dm, _ = diff(a, b, "masked")
        per_sp = np.array([D[:, y == s].mean() for s in sp])
        loo = [D[:, y != s].mean() for s in sp]
        gain = np.sort(np.array([D[:, y == s].mean(0).sum() for s in sp]))[::-1]
        r = dict(a=a, b=b, n=len(idx), diff=D.mean(), no_mismatch=corrected_ttest(D[:, ok].mean(1)),
                 bursts=corrected_ttest(D @ w / w.sum()),
                 species=ttest(per_sp), species_positive=int((per_sp > 0).sum()), species_min=per_sp.min(),
                 species_max=per_sp.max(), top3_share=gain[:3].sum() / gain.sum(), loo=(min(loo), max(loo)),
                 seed=ttest(pd.Series(D.mean(1), index=idx).groupby("seed").mean().to_numpy()),
                 raw_minus_masked=corrected_ttest(D.mean(1) - Dm.mean(1)))
        rows.append(r)
    for k in ("species", "seed", "no_mismatch", "bursts"):
        for r, h in zip(rows, holm([r[k]["p"] for r in rows])):
            r[k]["holm"] = h
    models = {}
    for m in ("plain", "global", "patchpool", "maskpool", "leaftoken", "strip", "slabonly", "sva"):
        c, cm = C(m, "raw")[0], C(m, "masked")[0]
        models[m] = dict(raw=c.mean(), bursts=(c @ w).mean() / w.sum(), excluded_as_errors=c.sum(1).mean() / N_PHOTOS, no_mismatch=c[:, ok].mean(),
                         raw_minus_masked=corrected_ttest(c.mean(1) - cm.mean(1)))
    for bb in ("vit_small", "dinov2_small", "bioclip2"):
        c = 100 * np.stack([correctness(r, "raw")[0] for r in select(df, "plain", bb, "main").run_dir])
        models[f"{bb} plain"] = dict(raw=c.mean(), excluded_as_errors=c.sum(1).mean() / N_PHOTOS, no_mismatch=c[:, ok].mean())
    dup = pd.read_csv("results/leafsnap_field_duplicates.csv")
    clean, ls = dup[dup.usable].clean.to_numpy(), {}
    for (exp, bb, m, tag), g in df[df.exp.isin(["leafsnap", "leafsnap_checks"])].groupby(["exp", "backbone", "model", "tag"]):
        for name, h in (("all seeds", g), ("seeds 0-1", g[g.seed < 2])):
            c = {mode: np.stack([correctness(r, mode)[0] for r in h.run_dir]) for mode in ("raw", "masked")}
            ls[f"{exp} {bb} {m} {tag} {name}"] = {k: 100 * v[:, s].mean() for k, v in c.items() for k, s in
                                                  ((k, slice(None)), (k + " clean", clean))}
    ls["n_clean"] = int(clean.sum())
    backbones = [dict(backbone=bb, **contrast(df, bb, mode, "total", "strip", "plain"))
                 for bb in ("vit_small", "dinov2_small", "bioclip2") for mode in ("raw", "masked")]
    out = dict(contrasts=rows, models=models, leafsnap=ls, backbones=backbones)
    Path("results/robustness.json").write_text(json.dumps(out, indent=1, default=float))
    tables(rows, root)
    return out


def tables(rows, root: Path, out: Path = Path("paper/figures")):
    iv = lambda d: f"[{d['lo']:+.1f}, {d['hi']:+.1f}]"  # noqa: E731
    lines = ["\\begin{tabular}{lrccccc}", "\\toprule", " & & 18 species & Repeated shots once & \\multicolumn{2}{c}{20 species as the unit} & "
             "Seeds as the unit \\\\", "\\cmidrule(lr){5-6}", "Contrast & $\\Delta$ & $\\Delta$ [95\\% CI] & $\\Delta$ [95\\% CI] & 95\\% CI & "
             "one species removed & 95\\% CI \\\\", "\\midrule"]
    for r in rows:
        lines.append(f"{LABEL[r['a']]} $-$ {LABEL[r['b']]} & {r['diff']:+.1f} & {r['no_mismatch']['mean']:+.1f} "
                     f"{iv(r['no_mismatch'])} & {r['bursts']['mean']:+.1f} {iv(r['bursts'])} & {iv(r['species'])} & {r['loo'][0]:+.1f} to {r['loo'][1]:+.1f} & {iv(r['seed'])} \\\\")
    (out / "tab_robust.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), encoding="utf-8")
    fz = {m: json.loads(next(root.rglob(f"frozen/{m}.json")).read_text()) for m in ("xception", "bioclip2")}
    lines = ["\\begin{tabular}{lccc}", "\\toprule", "Model & Studio & Field (mask) & Field (raw) \\\\", "\\midrule"]
    for name, d in (("DeepHerb-style: Xception features + SVM", fz["xception"]["svm"]["mean"]),
                    ("BioCLIP~2, zero-shot from species names", fz["bioclip2"]["zeroshot"]),
                    ("BioCLIP~2, linear classifier on frozen features", fz["bioclip2"]["linear"]["mean"])):
        lines.append(f"{name} & " + " & ".join(f"{100 * d[k]['acc_seen']:.1f}" for k in ("studio", "masked", "raw")) + " \\\\")
    (out / "tab_frozen.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), encoding="utf-8")


if __name__ == "__main__":
    {"duplicates": duplicates, "bursts": bursts}.get(sys.argv[1], lambda: report(Path(sys.argv[2])))()
