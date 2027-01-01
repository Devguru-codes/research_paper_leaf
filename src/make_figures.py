"""Paper figures and LaTeX tables, generated only from run outputs.

  python -m src.make_figures results/kaggle --out paper/figures
Writes:
  fig_crossdomain.pdf   field-photo accuracy (masked / raw), per backbone and model
  fig_rotation.pdf      accuracy vs rotation angle, with and without rotation augmentation
  fig_corruptions.pdf   MedLeaf-C accuracy per corruption family (severity-averaged)
  tab_main.tex          main table (mean +- sd over runs) per backbone and model
  tab_ablations.tex     ablation table (ConvNeXt-T)
  tab_metrics.tex       macro-F1, top-3 accuracy and calibration on raw field photographs
  fig_confusion.pdf     confusion matrices on raw field photographs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.taxonomy import CLASSES, TAXONOMY  # noqa: E402
from src.make_tables import collect  # noqa: E402
from src.metrics import ece, softmax  # noqa: E402
from src.stats import select  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8, "pdf.fonttype": 42})

MODELS = ["plain", "global", "patchpool", "maskpool", "leaftoken", "strip", "slabonly", "sva"]
LABEL = {"plain": "Plain", "global": "Global fusion", "patchpool": "Patch pooling", "maskpool": "Mask pooling", "leaftoken": "Leaf tokens", "strip": "Strip pooling", "slabonly": "Slab-only",
         "sva": "SVA", "euler": "Euler token", "hadwiger": "Hadwiger token"}
COLOR = {"plain": "#7f7f7f", "global": "#56b4e9", "patchpool": "#f0e442", "maskpool": "#009e73", "leaftoken": "#000000",
         "strip": "#e69f00", "slabonly": "#0072b2", "sva": "#d55e00"}  # Okabe-Ito, colour-blind safe
BACKBONES = [("convnext_tiny", "ConvNeXt-T"), ("efficientnet_b0", "EffNet-B0"), ("vit_small", "ViT-S/16"), ("dinov2_small", "DINOv2-S/14"),
             ("bioclip2", "BioCLIP 2")]
FAMILIES = ["gaussian_noise", "gaussian_blur", "jpeg", "low_resolution", "darken", "contrast", "hue_shift",
            "desaturate", "occlusion", "background"]


def main_runs(df):
    return df[(df.exp == "main") & (df.protocol == "grouped") & (df.rot_aug == True)]  # noqa: E712


def fig_crossdomain(df, out):
    d = main_runs(df)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.9), sharex=True, sharey=True)
    for ax, mode in zip(axes, ["raw", "masked"]):
        col = f"crossdomain.{mode}.acc20"
        x = np.arange(len(BACKBONES))
        w = 0.105
        for i, m in enumerate(MODELS):
            vals = [100 * d[(d.backbone == b) & (d.model == m)][col].astype(float) for b, _ in BACKBONES]
            mu = [v.mean() if len(v) else np.nan for v in vals]
            sd = [v.std() if len(v) > 1 else 0 for v in vals]
            ax.bar(x + (i - 3.5) * w, mu, w, yerr=sd, color=COLOR[m], label=LABEL[m], edgecolor="k", linewidth=0.3,
                   error_kw=dict(lw=0.7, capsize=1.5))
        ax.set_title({"raw": "Raw photographs (background kept)", "masked": "Masked photographs (background whitened)"}[mode])
        ax.set_ylabel("20-way accuracy (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xticks(x, [n for _, n in BACKBONES])
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(out / "fig_crossdomain.pdf")
    plt.close(fig)


def per_angle(run_dir):
    p = Path(run_dir) / "eval_rotation.json"
    if not p.exists():
        return None
    pa = json.loads(p.read_text())["per_angle"]
    return pd.Series({int(k): v["acc"] for k, v in pa.items()}).sort_index()


def fig_rotation(df, out):
    d = df[(df.backbone == "convnext_tiny") & (df.exp.isin(["main", "norot"])) & (df.protocol == "grouped")
           & (df.seed == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
    for ax, rot in zip(axes, [True, False]):
        for m in MODELS:
            curves = [c for c in (per_angle(r) for r in d[(d.model == m) & (d.rot_aug == rot)].run_dir) if c is not None]
            if not curves:
                continue
            c = pd.concat(curves, axis=1).mean(1) * 100
            ax.plot(c.index, c.values, marker="o", ms=2.5, lw=1, color=COLOR[m], label=LABEL[m])
        ax.set_title("trained with random rotation" if rot else "trained without random rotation")
        ax.set_xlabel("rotation (degrees)")
        ax.set_xticks(range(0, 360, 60))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (%)")
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(out / "fig_rotation.pdf")
    plt.close(fig)


def fig_corruptions(df, out):
    d = main_runs(df)
    d = d[d.seed == 0]  # MedLeaf-C was run on different seed sets per model; seed 0 is common to all
    d = d[d.backbone == "convnext_tiny"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(FAMILIES))
    models = [m for m in MODELS if m != "leaftoken"]  # the control has no MedLeaf-C runs
    w = 0.115
    for i, m in enumerate(models):
        g = d[d.model == m]
        mu = []
        for f in FAMILIES:
            cols = [f"corruptions.{f}/{s}" for s in (1, 2, 3) if f"corruptions.{f}/{s}" in g]
            mu.append(100 * g[cols].astype(float).mean(1).mean() if cols and len(g) else np.nan)
        ax.bar(x + (i - 3) * w, mu, w, color=COLOR[m], label=LABEL[m], edgecolor="k", linewidth=0.3)
    ax.set_xticks(x, [f.replace("_", " ") for f in FAMILIES], rotation=30, ha="right")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 101)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(out / "fig_corruptions.pdf")
    plt.close(fig)


def fmt(v, scale=100, nd=1):
    v = v.dropna().astype(float)
    if not len(v):
        return "--"
    s = f"{scale * v.mean():.{nd}f}"
    return s + (f"\\,$\\pm$\\,{scale * v.std():.{nd}f}" if len(v) > 1 else "")


MEDLEAF = "corruptions.mean_corrupted_acc"  # reported on seed 0, the one seed with MedLeaf-C for every model
MAIN_COLS = [("test.acc", "Clean"), ("rotation.min_acc", "Rot.\\ min"), ("corruptions.mean_corrupted_acc", "MedLeaf-C"),
             ("cueconflict.all.shape_bias", "Shape bias"), ("crossdomain.masked.acc20", "Field (mask)"),
             ("crossdomain.raw.acc20", "Field (raw)")]


def tab_main(df, out):
    d = main_runs(df)
    lines = ["\\begin{tabular}{ll" + "c" * len(MAIN_COLS) + "}", "\\toprule",
             "Backbone & Model & " + " & ".join(n for _, n in MAIN_COLS) + " \\\\", "\\midrule"]
    for b, bn in BACKBONES:
        rows = [m for m in MODELS if len(d[(d.backbone == b) & (d.model == m)])]
        for j, m in enumerate(rows):
            g = d[(d.backbone == b) & (d.model == m)]
            cells = [fmt((g[g.seed == 0] if c == MEDLEAF else g)[c]) if c in g else "--" for c, _ in MAIN_COLS]
            lines.append((bn if j == 0 else "") + f" & {LABEL[m]} & " + " & ".join(cells) + " \\\\")
        if rows:
            lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (out / "tab_main.tex").write_text("\n".join(lines))


ABL_COLS = [("test.acc", "Clean"), ("rotation.min_acc", "Rot.\\ min"), ("crossdomain.masked.acc20", "Field (mask)"),
            ("crossdomain.raw.acc20", "Field (raw)")]


def tab_ablations(df, out):
    """Two blocks: ablations repeated over 5 folds x seeds 0-2 (vs SVA on the same runs), then the
    single-seed screen (seed 0, folds 0-2, vs SVA on the same runs)."""
    d = df[(df.backbone == "convnext_tiny") & (df.protocol == "grouped") & (df.rot_aug == True)  # noqa: E712
           & (df.seed <= 2)]
    sva = d[(d.exp == "main") & (d.model == "sva")]
    abl = d[d.exp == "ablations"]
    multi = sorted(t for t, g in abl.groupby("tag") if g.seed.nunique() > 1)
    names = {"ap_globalattn": "attention over all leaf patches", "ap_kappa1": "softer relaxation ($\\kappa{=}1$)",
             "ap_kappa16": "sharper relaxation ($\\kappa{=}16$)", "ap_permw": "weights permuted within the leaf",
             "ap_veinonly": "venation field only", "ap_bladeonly": "blade only", "ap_K16T8": "coarse sweep ($K{=}16,T{=}8$)",
             "eu": "Euler token", "had": "Hadwiger token (area, perimeter, Euler)", "ap_unitw": "unit cell weights"}
    def by_raw(items):
        return sorted(items, key=lambda x: -x[1]["crossdomain.raw.acc20"].mean())

    def row(name, g):
        return name + " & " + " & ".join(fmt(g[c]) if c in g else "--" for c, _ in ABL_COLS) + " \\\\"

    nc = len(ABL_COLS) + 1
    lines = ["\\begin{tabular}{l" + "c" * len(ABL_COLS) + "}", "\\toprule",
             "Variant & " + " & ".join(n for _, n in ABL_COLS) + " \\\\", "\\midrule"]
    if multi:
        lines.append(f"\\multicolumn{{{nc}}}{{l}}{{\\emph{{5 folds $\\times$ seeds 0--2}}}} \\\\")
        lines.append(row("SVA (full)", sva))
        lines += [row(n, g) for n, g in by_raw((names.get(t, t), abl[abl.tag == t]) for t in multi)]
        lines += ["\\midrule", f"\\multicolumn{{{nc}}}{{l}}{{\\emph{{seed 0, folds 0--2}}}} \\\\"]
    s0 = lambda x: x[(x.seed == 0) & (x.fold < 3)]  # noqa: E731
    lines.append(row("SVA (full)", s0(sva)))
    lines += [row(n, g) for n, g in by_raw((names.get(t, t), s0(g)) for t, g in abl.groupby("tag"))]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_ablations.tex").write_text("\n".join(lines))


def tab_strongaug(df, out):
    """Standard vs strong (background-composite + blur/noise) augmentation, same seeds."""
    d = df[(df.protocol == "grouped") & (df.rot_aug == True)]  # noqa: E712
    d = d[d.seed.isin(d[d.exp == "strongaug"].seed.unique())]
    cols = [("corruptions.mean_corrupted_acc", "MedLeaf-C"), ("crossdomain.masked.acc20", "Field (mask)"),
            ("crossdomain.raw.acc20", "Field (raw)")]
    lines = ["\\begin{tabular}{lll" + "c" * len(cols) + "}", "\\toprule",
             "Backbone & Training & Model & " + " & ".join(n for _, n in cols) + " \\\\", "\\midrule"]
    for bb, aug, exp in [("ConvNeXt-T", "standard", "main"), ("", "strong augmentation", "strongaug"), ("", "MixStyle", "mixstyle"),
                         ("ViT-S/16", "standard", "main"), ("", "strong augmentation", "strongaug")]:
        key = {v: k for k, v in BACKBONES}[bb] if bb else key
        g = d[(d.exp == exp) & (d.backbone == key)]
        full = [m for m in ["plain", "patchpool", "maskpool", "strip", "sva"] if g[g.model == m].seed.nunique() == 3]
        for j, m in enumerate(full):
            h = g[g.model == m]
            lines.append((bb if j == 0 else "") + " & " + (aug if j == 0 else "") + f" & {LABEL[m]} & "
                         + " & ".join(fmt((h[h.seed == 0] if c == MEDLEAF else h)[c]) for c, _ in cols) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (out / "tab_strongaug.tex").write_text("\n".join(lines))


def field_scores(run_dir, mode="raw"):
    """20-way class probabilities (softmax over the species that occur) and labels 0..19 of one run."""
    z = np.load(Path(run_dir) / f"preds_dimpsar_{mode}.npz")
    seen, y = np.unique(z["label"], return_inverse=True)
    return softmax(z["logits"][:, seen].astype(np.float64)), y, seen


def field_metrics(p, y):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    pred = p.argmax(1)
    top3 = (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1)
    return dict(acc=(pred == y).mean(), bal=balanced_accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"),
                top3=top3.mean(), ece=ece(p, y), conf=p.max(1).mean())


def tab_metrics(df, out):
    """Further metrics on raw field photographs."""
    rows = [("ConvNeXt-T", m, select(df, m, "convnext_tiny", "main")) for m in MODELS]
    strong = df[(df.exp == "strongaug") & (df.backbone == "convnext_tiny")]
    rows += [("ConvNeXt-T, strong aug.", m, strong[strong.model == m]) for m in ("plain", "strip")]
    rows += [("BioCLIP 2", m, select(df, m, "bioclip2", "main")) for m in ("plain", "strip")]
    cols = ["acc", "bal", "f1", "top3", "conf", "ece"]
    lines = ["\\begin{tabular}{llrcccccc}", "\\toprule",
             "Backbone & Model & Runs & Accuracy & Balanced acc. & Macro-F1 & Top-3 acc. & Mean confidence & ECE \\\\", "\\midrule"]
    last = None
    for bb, m, g in rows:
        r = pd.DataFrame([field_metrics(*field_scores(d)[:2]) for d in g.run_dir]).mean() * 100
        if last and bb != last:
            lines.append("\\midrule")
        lines.append(f"{bb if bb != last else ''} & {LABEL[m]} & {len(g)} & " + " & ".join(f"{r[c]:.1f}" for c in cols) + " \\\\")
        last = bb
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_metrics.tex").write_text("\n".join(lines))


def fig_confusion(df, out):
    """Row-normalised confusion on raw field photographs, mean over the 25 runs; prints the largest confusions."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.55), sharey=True)
    for ax, m in zip(axes, ["plain", "strip"]):
        C = 0
        for d in select(df, m, "convnext_tiny", "main").run_dir:
            p, y, seen = field_scores(d)
            C = C + np.histogram2d(y, p.argmax(1), bins=(np.arange(len(seen) + 1),) * 2)[0]
        C = 100 * C / C.sum(1, keepdims=True)
        im = ax.imshow(C, cmap="viridis", vmin=0, vmax=100)
        names = [TAXONOMY[CLASSES[s]][3] for s in seen]
        ax.set_xticks(range(len(seen)), range(1, len(seen) + 1), fontsize=5.5)
        ax.set_yticks(range(len(seen)), [f"{n} {i}" for i, n in enumerate(names, 1)], fontsize=6.5, style="italic")
        ax.set_title(LABEL[m])
        ax.set_xlabel("predicted species")
        off = C - np.diag(np.diag(C))
        for k in np.argsort(-off.ravel())[:6]:
            i, j = divmod(k, len(seen))
            print(f"  {m}: {names[i]} -> {names[j]} {off[i, j]:.0f}%")
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.colorbar(im, cax=fig.add_axes([0.905, 0.2, 0.015, 0.66]), label="% of photographs")
    fig.savefig(out / "fig_confusion.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(Path(a.root))
    for f in (fig_crossdomain, fig_rotation, fig_corruptions, tab_main, tab_ablations, tab_strongaug, tab_metrics, fig_confusion):
        try:
            f(df, out)
            print("ok", f.__name__)
        except Exception as e:  # keep going so partial results still produce the other outputs
            print("skip", f.__name__, repr(e))
