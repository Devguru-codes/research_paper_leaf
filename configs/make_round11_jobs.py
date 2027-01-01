"""Round-11 kernel specs: the leaf mask and strong augmentation on ViT-S/16, the best small backbone.

  python configs/make_round11_jobs.py   -> configs/jobs/r11_vit_mask.yaml, r11_vit_strong.yaml
Fixed before the runs (2026-12-31): the seed-0 plain and strip jobs of main_vit with only variant, seed and augmentation changed;
5 folds x 3 seeds, field photographs only.
  r11_vit_mask    patch and mask pooling, standard augmentation: mask - patch pooling is the leaf-location effect on ViT-S
  r11_vit_strong  plain and strip pooling with strong augmentation: strong - standard for plain, strip - plain with strong
Raw photographs are primary, masked secondary; exploratory, uncorrected like the other backbone contrasts. Reported whatever the outcome.
"""
from pathlib import Path

import yaml

J = Path(__file__).parent / "jobs"

if __name__ == "__main__":
    spec = yaml.safe_load((J / "main_vit.yaml").read_text())
    base = {(j["variant"], j["fold"]): j for j in spec["jobs"] if j["seed"] == 0 and j["variant"] in ("plain", "strip") and "tag" not in j}
    assert len(base) == 10 and {j["backbone"] for j in base.values()} == {"vit_small"}
    new = lambda src, f, s, **kw: {**base[src, f], "seed": s, "evals": ["crossdomain"], **kw}  # noqa: E731
    mask = [new("strip", f, s, variant=v) for s in range(3) for f in range(5) for v in ("patchpool", "maskpool")]
    strong = [new(v, f, s, strong_aug=True, tag="strongaug", exp="strongaug") for s in range(3) for f in range(5) for v in ("plain", "strip")]
    for name, jobs in (("r11_vit_mask", mask), ("r11_vit_strong", strong)):
        assert len(jobs) == 30
        (J / f"{name}.yaml").write_text(yaml.safe_dump({**spec, "jobs": jobs}, sort_keys=False))
        print(name, len(jobs), jobs[0])
