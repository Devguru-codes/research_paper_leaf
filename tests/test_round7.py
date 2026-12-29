import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import robustness, study_contrasts
from src.models.esa import StripPoolFusion


def test_leaftoken_is_strip_without_localisation():
    torch.manual_seed(0)
    strip = StripPoolFusion(16, 32).eval()
    leaf = StripPoolFusion(16, 32, localise=False).eval()
    leaf.load_state_dict(strip.state_dict())  # same parameters
    x, m = torch.randn(1, 64, 16), torch.zeros(1, 64)
    m[:, 10:50] = 1
    y = x.clone()
    y[:, 10:50] = x[:, 10:50][:, torch.randperm(40)]  # move content around inside the leaf
    run = lambda f, z: f(z, (8, 8), None, None, None, m)  # noqa: E731
    assert torch.allclose(run(leaf, x), run(leaf, y), atol=1e-5)
    assert not torch.allclose(run(strip, x), run(strip, y), atol=1e-3)


def test_contrast_refuses_unequal_runs(monkeypatch):
    runs = {"a": [(0, 0), (1, 0)], "b": [(0, 0)]}
    monkeypatch.setattr(study_contrasts, "select", lambda df, m, *_: pd.DataFrame(
        index=pd.MultiIndex.from_tuples(runs[m], names=["fold", "seed"])))
    with pytest.raises(ValueError, match="different"):
        study_contrasts.contrast(None, "x", "raw", "total", "a", "b")


def test_queue_sees_failed_skipped_and_missing_runs(tmp_path):
    path = Path(__file__).resolve().parents[1] / "kaggle" / "kqueue.py"
    s = importlib.util.spec_from_file_location("kqueue", path)
    q = importlib.util.module_from_spec(s)
    s.loader.exec_module(q)
    assert q.unfinished(tmp_path)[0]  # nothing pulled
    job = lambda rc, mod="src.train": dict(rc=rc, args=[[mod]])  # noqa: E731
    (tmp_path / "job_status.json").write_text(json.dumps(
        {"0": job(0), "1": job(0), "2": job(1), "3": job("skipped_time"), "4": job(0, "src.train_maskhead")}))
    (tmp_path / "run0").mkdir()
    (tmp_path / "run0" / "metrics.json").write_text("{}")
    assert q.unfinished(tmp_path) == (["2", "3"], 1)


def test_frozen_baseline_accuracy_and_cross_validation():
    from src.baseline_frozen import accuracy, cross_validate
    s = np.array([[0.1, 0.9, 0.5], [0.2, 0.9, 0.3]])  # class 1 never occurs: wrong 30-way, right among seen
    assert accuracy(s, np.array([2, 2])) == dict(acc30=0.0, acc_seen=1.0)
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(30), 12)
    centre = rng.normal(size=(30, 40)) * 5
    X = centre[y] + rng.normal(size=(360, 40))
    part = np.tile(np.arange(12), 30)
    sp = [dict(train=np.flatnonzero(part < 8), cal=np.flatnonzero((part >= 8) & (part < 10)), test=np.flatnonzero(part >= 10))]
    yf = np.repeat(np.arange(20), 3)
    for kind in ("svm", "linear"):
        res, scores = cross_validate(kind, X, y, sp, dict(raw=centre[yf]), yf)
        assert res["mean"]["studio"]["acc30"] > 0.95 and res["mean"]["raw"]["acc_seen"] == 1.0
        assert scores["raw"].shape == (1, 60, 30)


def test_duplicates_drops_contradictions_and_keeps_one_copy(tmp_path, monkeypatch):
    files = {"a.jpg": b"1", "b.jpg": b"1", "c.jpg": b"2", "d.jpg": b"2", "e.jpg": b"3", "f.jpg": b"3"}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    pd.DataFrame(dict(stem=list("abcdef"), src=list(files), label=[0, 0, 1, 2, 3, 3],
                      usable=[True, True, True, True, False, True])).to_csv(tmp_path / "i.csv", index=False)
    (tmp_path / "results").mkdir()
    monkeypatch.chdir(tmp_path)
    robustness.duplicates(tmp_path, tmp_path / "i.csv")
    out = pd.read_csv("results/leafsnap_field_duplicates.csv").set_index("stem")
    assert out.clean.to_dict() == dict(a=True, b=False, c=False, d=False, e=False, f=True)


def test_mixstyle_mixes_statistics_only_in_training():
    from src.models.backbones import mix_style
    from src.train import DEFAULTS, build_model
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16, 16) * torch.tensor([1.0, 2, 3, 4]).view(4, 1, 1, 1) + torch.arange(4.0).view(4, 1, 1, 1)
    y = mix_style(x, p=1.0)
    norm = lambda z: (z - z.mean((2, 3), keepdim=True)) / z.std((2, 3), keepdim=True)  # noqa: E731
    assert not torch.allclose(x, y) and torch.allclose(norm(x), norm(y), atol=1e-3)  # content kept, style changed
    assert mix_style(x, p=0.0) is x
    cfg = dict(DEFAULTS, variant="plain", pretrained=False, mixstyle=True)
    m = build_model(cfg).eval()
    assert m.backbone.mixstyle
    img, mask = torch.randn(2, 3, 64, 64), torch.ones(2, 64, 64)
    with torch.no_grad():
        a = m(img, mask)[0]
        m.backbone.mixstyle = False
        assert torch.equal(a, m(img, mask)[0])  # inactive at test time
