"""Static paper assets: taxonomy table and the method overview figure.

  python -m src.make_paper_assets --out paper/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.hazards import HAZARD_TIER  # noqa: E402
from src.data.taxonomy import CLASSES, TAXONOMY  # noqa: E402
from src.models.cubical_ect import (SweepGeometry, frame_coords, normalise_frame, pixel_coords,  # noqa: E402
                                    valuation_increments)
from src.paths import cache_root  # noqa: E402

TIER_NAME = {0: "", 1: "caution", 2: "high"}


def taxonomy_table(out: Path):
    idx = pd.read_csv(cache_root() / "index.csv")
    n = idx[idx.keep].groupby("label").size()
    rows = []
    for i, c in enumerate(CLASSES):
        o, f, g, s = TAXONOMY[c]
        common = c[c.find("(") + 1:c.find(")")] if "(" in c else ""
        rows.append((o, f, s, common, int(n.get(i, 0))))
    rows.sort()
    lines = ["\\begin{tabular}{lllr}", "\\toprule", "Order / family & Species & Name & $n$ \\\\", "\\midrule"]
    for o, f, s, common, k in rows:
        lines.append(f"{o} / {f} & \\textit{{{s}}} & {common} & {k} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_taxonomy.tex").write_text("\n".join(lines), encoding="utf-8")


def cost_table(out: Path):
    a, b = pd.read_csv("results/cost_cpu.csv"), pd.read_csv("results/cost_cuda.csv")
    a = a.merge(b[["backbone", "model", "latency_ms"]].rename(columns={"latency_ms": "gpu_ms"}), on=["backbone", "model"])
    names = {"convnext_tiny": "ConvNeXt-T", "efficientnet_b0": "EfficientNet-B0", "vit_small": "ViT-S/16"}
    lab = {"plain": "Plain", "maskpool": "Mask pooling", "strip": "Strip pooling", "slabonly": "Slab-only", "sva": "SVA",
           "global": "Global fusion"}
    a["order"] = a.model.map({m: i for i, m in enumerate(lab)})
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Backbone & Model & Params (M) & Added (M) & GFLOPs & GPU ms & CPU ms \\\\", "\\midrule"]
    for bb, g in a.groupby("backbone", sort=False):
        for j, (_, r) in enumerate(g.sort_values("order").iterrows()):
            lines.append(f"{names.get(bb, bb) if j == 0 else ''} & {lab[r.model]} & {r.params_M:.1f} & {r.added_params_M:.2f} & "
                         f"{r.gflops:.1f} & {r.gpu_ms:.0f} & {r.latency_ms:.0f} \\\\")
        lines.append("\\midrule")
    mk = pd.read_csv("results/cost_masker.csv").set_index("device")  # needed by every mask-based model on field photos
    lines.append(f"Leaf masker (448$^2$) & -- & {mk.loc['cpu', 'params_M']:.1f} & -- & {mk.loc['cpu', 'gflops']:.1f} & "
                 f"{mk.loc['cuda', 'latency_ms']:.0f} & {mk.loc['cpu', 'latency_ms']:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_cost.tex").write_text("\n".join(lines), encoding="utf-8")


def overview_figure(out: Path, stem_class: str = "Ficus Religiosa (Peepal Tree)"):
    import cv2
    idx = pd.read_csv(cache_root() / "index.csv")
    r = idx[(idx.class_name == stem_class) & idx.keep].iloc[0]
    img = cv2.cvtColor(cv2.imread(str(cache_root() / "img" / f"{r.stem}.jpg")), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(cache_root() / "mask" / f"{r.stem}.png"), 0) > 127
    vein = cv2.imread(str(cache_root() / "vein" / f"{r.stem}.png"), 0) / 255.0
    G = 96
    m = torch.tensor(cv2.resize(mask.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) > 0.5).float()[None]
    v = torch.tensor(cv2.resize(vein.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA))[None] * m
    geo = SweepGeometry(K=32, T=16).double()
    c, s = normalise_frame(m.double())
    coords = frame_coords(pixel_coords(G, G, dtype=torch.float64), c, s)
    vb = valuation_increments(m.double(), coords, geo)[0]  # (K,T,3)
    vv = valuation_increments(v.double(), coords, geo)[0]
    k = 0  # direction shown: theta = 0 (sweep along the image x axis)
    theta = 2 * np.pi * k / 32
    # slab bands at full resolution, in the same normalised frame as the module
    mf = torch.tensor(mask, dtype=torch.float64)[None]
    cf, sf = normalise_frame(mf)
    hf = frame_coords(pixel_coords(*mask.shape, dtype=torch.float64), cf, sf)[0].numpy()
    h = hf[..., 0] * np.cos(theta) + hf[..., 1] * np.sin(theta)
    band = np.clip(np.floor((h + 2) / 4 * 16), 0, 15)
    fig, ax = plt.subplots(2, 2, figsize=(6.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1.6]))
    ax = [ax[0, 0], ax[1, 0], ax[0, 1], ax[1, 1]]
    ax[0].imshow(img)
    ax[0].imshow(np.ma.masked_where(~mask, band % 2), cmap="coolwarm", alpha=0.35)
    ax[0].contour(np.where(mask, h, np.nan), levels=np.linspace(-2, 2, 17)[1:-1], colors="k", linewidths=0.5)
    ax[0].set_title(r"(a) sweep slabs, $\theta=0^\circ$", fontsize=8.5)
    ax[1].imshow(vein * mask, cmap="magma")
    ax[1].set_title("(b) venation field", fontsize=8.5)
    t = np.arange(1, 17)
    ax[2].bar(t - 0.2, vb[k, :, 0], 0.4, label=r"$\Delta A$ blade", color="#4c78a8")
    ax[2].bar(t + 0.2, vb[k, :, 1], 0.4, label=r"$\Delta P$ blade", color="#f58518")
    ax[2].set_xlabel("slab $k$")
    ax[2].legend(fontsize=8)
    ax[2].set_title(r"(c) valuation increments, blade", fontsize=8.5)
    ax[3].bar(t - 0.2, vv[k, :, 0], 0.4, label=r"$\Delta A$ vein", color="#009e73")
    ax[3].bar(t + 0.2, vv[k, :, 1], 0.4, label=r"$\Delta P$ vein", color="#cc79a7")
    ax[3].set_xlabel("slab $k$")
    ax[3].legend(fontsize=8)
    ax[3].set_title(r"(d) valuation increments, venation", fontsize=8.5)
    for a in ax[:2]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig_overview.pdf")
    plt.close(fig)


def examples_figure(out: Path):
    """Studio photograph, phone photograph and the same photograph with the background whitened by our masker."""
    import cv2
    field = Path("results/kaggle/maskhead/dimpsar")
    med, snap = cache_root() / "img", Path("cache_leafsnap/img")
    cols = [("20_Betel_0003", "Piper betle"), ("10_Hibiscus_0010", "Hibiscus\nrosa-sinensis"), ("03_Neem_0050", "Azadirachta\nindica"),
            ("26_Nerale_0005", "Syzygium cumini\n(leaves differ)"), ("22_Honge_0035", "Pongamia pinnata\n(mask fails)")]
    idx = pd.read_csv(cache_root() / "index.csv")
    rows = [[], [], []]
    for stem, _ in cols:
        lab = int(stem[:2])
        rows[0].append(med / f"{idx[(idx.label == lab) & idx.keep].stem.iloc[3]}.jpg")
        rows[1].append(field / "raw" / f"{stem}.jpg")
        rows[2].append(field / "masked" / f"{stem}.jpg")
    li, lf = pd.read_csv("cache_leafsnap/index.csv"), pd.read_csv("cache_leafsnap_field/dimpsar_index.csv")
    name = "Quercus_alba" if "Quercus_alba" in set(lf.folder) else sorted(set(lf.folder))[10]
    fs = lf[(lf.folder == name) & lf.usable].stem.iloc[0]
    rows[0].append(snap / f"{li[(li.class_name == name) & li.keep].stem.iloc[0]}.jpg")
    rows[1].append(Path("cache_leafsnap_field/raw") / f"{fs}.jpg")
    rows[2].append(Path("cache_leafsnap_field/masked") / f"{fs}.jpg")
    titles = [n for _, n in cols] + [name.replace("_", " ") + "\n(LeafSnap30)"]
    fig, ax = plt.subplots(3, 6, figsize=(6.5, 3.75))
    for i, lab in enumerate(["studio", "phone, raw", "phone, masked"]):
        for j, f in enumerate(rows[i]):
            im = cv2.imread(str(f))
            assert im is not None, f
            ax[i, j].imshow(cv2.cvtColor(cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(titles[j], fontsize=6.5, style="italic")
        ax[i, 0].set_ylabel(lab, fontsize=8.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_examples.pdf", dpi=200)
    plt.close(fig)


def models_figure(out: Path, stem_class: str = "Ficus Religiosa (Peepal Tree)"):
    """What each model averages, drawn on one leaf: the shaded region is what one extra feature vector (token) sees."""
    import cv2
    idx = pd.read_csv(cache_root() / "index.csv")
    r = idx[(idx.class_name == stem_class) & idx.keep].iloc[0]
    S = 240
    img = cv2.cvtColor(cv2.imread(str(cache_root() / "img" / f"{r.stem}.jpg")), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(cv2.imread(str(cache_root() / "mask" / f"{r.stem}.png"), 0), (S, S)) > 127
    yy, xx = np.mgrid[:S, :S]
    none, whole = np.zeros((S, S), bool), np.ones((S, S), bool)
    row, col = (yy // 20 == 6), (xx // 20 == 5)
    ys, xs = np.nonzero(mask)
    h = (xx - xs.mean()) * np.cos(0.6) + (yy - ys.mean()) * np.sin(0.6)
    slab = (h > 5) & (h < 27)
    panels = [("1 plain", "no extra branch", [none]), ("2 patch pooling", "whole image", [whole]),
              ("3 mask pooling", "whole leaf", [mask]), ("8 leaf tokens", "many tokens,\nall the whole leaf", [mask]),
              ("4 strip pooling", "a token per row\nand column", [row & mask, col & mask]),
              ("5 slab-only", "a token per slab\nof a sweep", [slab & mask]), ("6 SVA", "slab tokens plus\nmeasured geometry", [slab & mask])]
    fig, ax = plt.subplots(1, 7, figsize=(6.5, 1.65))
    for a, (title, sub, regions) in zip(ax, panels):
        a.imshow(img)
        for reg, c in zip(regions, ("#0072b2", "#d55e00")):
            o = np.zeros((S, S, 4))
            o[reg] = [int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)] + [0.55]
            a.imshow(o)
        if title.startswith(("5", "6")):
            a.contour(np.where(mask, h, np.nan), levels=np.arange(-105, 116, 22) + 5, colors="k", linewidths=0.4)
        a.set_title(title, fontsize=7.5)
        a.set_xlabel(sub, fontsize=6.5)
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_models.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    taxonomy_table(out)
    cost_table(out)
    overview_figure(out)
    examples_figure(out)
    models_figure(out)
    print("ok")
