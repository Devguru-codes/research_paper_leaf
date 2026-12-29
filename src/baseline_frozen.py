"""Simple field-photo baselines on frozen features, on the same folds and field set as the main study.

  python -m src.baseline_frozen xception   DeepHerb-style: ImageNet Xception features + RBF-SVM
  python -m src.baseline_frozen bioclip2   BioCLIP 2 zero-shot (species names) and a linear classifier
C is chosen on the calibration split, then the classifier is refitted on train + cal (as in baseline_deepherb).
Writes <results>/frozen/<model>.json and per-image scores <model>_<classifier>_<photos>.npz (fold x image x class).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from src.data.dataset import LeafDataset
from src.data.splits import make_split
from src.data.taxonomy import CLASSES, TAXONOMY
from src.paths import cache_root, results_root

MAKE = {"svm": lambda C: make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf")),
        "linear": lambda C: make_pipeline(Normalizer(), LogisticRegression(C=C, max_iter=5000))}
GRID = {"svm": (1, 10, 100), "linear": (1, 10, 100, 1000)}


def accuracy(scores: np.ndarray, y: np.ndarray) -> dict:
    """30-way accuracy and accuracy among the species that occur in y (the paper's 20-way field accuracy)."""
    seen = np.unique(y)
    return dict(acc30=float((scores.argmax(1) == y).mean()),
                acc_seen=float((seen[scores[:, seen].argmax(1)] == y).mean()))


def cross_validate(kind: str, X, y, splits, field: dict, yf) -> tuple[dict, dict]:
    rows, scores = [], {m: [] for m in field}
    for sp in splits:
        fit = lambda C, i: MAKE[kind](C).fit(X[i], y[i])  # noqa: E731
        C = max(GRID[kind], key=lambda c: fit(c, sp["train"]).score(X[sp["cal"]], y[sp["cal"]]))  # ties: smallest C
        clf = fit(C, np.concatenate([sp["train"], sp["cal"]]))
        assert (clf.classes_ == np.arange(len(CLASSES))).all()
        row = dict(C=C, studio=accuracy(clf.decision_function(X[sp["test"]]), y[sp["test"]]))
        for m, F in field.items():
            s = clf.decision_function(F)
            scores[m].append(s.astype(np.float32))
            row[m] = accuracy(s, yf)
        rows.append(row)
    return dict(folds=rows, mean={m: {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m]}
                                  for m in ["studio", *field]}), {m: np.stack(s) for m, s in scores.items()}


def main(name: str):
    from src.crossdomain import find_built, load_items
    from src.evaluate import _prep
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "xception":
        import timm
        encode, size = timm.create_model("legacy_xception.tf_in1k", pretrained=True, num_classes=0).to(dev).eval(), 299
    elif name == "bioclip2":
        import open_clip
        from src.models.backbones import Renorm
        hub = "hf-hub:imageomics/bioclip-2"
        clip, _, pre = open_clip.create_model_and_transforms(hub)
        clip, norm = clip.to(dev).eval(), next(t for t in pre.transforms if hasattr(t, "mean"))
        renorm, size = Renorm(norm.mean, norm.std).to(dev), 224
        encode = lambda x: clip.encode_image(renorm(x))  # noqa: E731
    else:
        raise ValueError(name)

    @torch.no_grad()
    def features(batches):
        return np.concatenate([encode(b.to(dev)).float().cpu().numpy() for b in batches])

    df = pd.read_csv(cache_root() / "index.csv")
    X = features(b["img"] for b in torch.utils.data.DataLoader(LeafDataset(df, df.index, size), 32, num_workers=2))
    y, items = df.label.to_numpy(), load_items(find_built())
    field = {m: features(torch.stack([_prep(a, b, size)[0] for a, b in zip(items[m][i:i + 32], items["mask"][i:i + 32])])
                         for i in range(0, len(items[m]), 32)) for m in ("raw", "masked")}
    kind = "svm" if name == "xception" else "linear"
    res, scores = cross_validate(kind, X, y, [make_split(df, f) for f in range(5)], field, items["label"])
    res = {kind: res}
    out = results_root() / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    for m, s in scores.items():
        np.savez_compressed(out / f"{name}_{kind}_{m}.npz", logits=s, label=items["label"])
    if name == "bioclip2":
        text = [f"a photo of {TAXONOMY[c][3].removesuffix(' sp.')}." for c in CLASSES]  # prompt fixed before the run
        with torch.no_grad():
            T = clip.encode_text(open_clip.get_tokenizer(hub)(text).to(dev)).float().cpu().numpy()
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        keep = df.keep.to_numpy()
        res["zeroshot"] = dict(studio=accuracy(X[keep] @ T.T, y[keep]))
        for m, F in field.items():
            res["zeroshot"][m] = accuracy(F @ T.T, items["label"])
            np.savez_compressed(out / f"{name}_zeroshot_{m}.npz", logits=(F @ T.T)[None], label=items["label"])
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v.get("mean", v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
