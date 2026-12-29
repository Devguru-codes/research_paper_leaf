"""Round-8 kernel specs (fifth review): the open questions left in the limitations.

  python configs/make_round8_jobs.py   -> configs/jobs/r8_*.yaml
Fixed before the runs (2026-12-24), after the 3-seed control had been seen:
r8_leaftoken34   leaf-token control on DIMPSAR, seeds 3-4 -> 25 runs, same 4 contrasts, one Holm family.
                 Reported as an extension; the 3-seed result stays in the paper.
r8_leafsnap_lt   the control on LeafSnap30, seeds 0-4 (exp "leafsnap", 15 epochs): leaftoken - maskpool and
                 strip - leaftoken on raw and masked photographs, all and corrected photographs. Not pre-registered.
r8_strong_patch  patch pooling with strong augmentation, seeds 0-2: maskpool - patchpool is the leaf-location
                 effect when the model has seen varied backgrounds.
r8_noveinloss    plain and strip without the auxiliary vein loss, seed 0: does strip - plain depend on it?
"""
from pathlib import Path

import yaml

from make_main_jobs import VARIANTS, spec

OUT = Path(__file__).resolve().parent / "jobs"
F = range(5)
CNX = dict(backbone="convnext_tiny", evals=["crossdomain"])


def write(name, s, **extra):
    s.update(extra)
    (OUT / f"{name}.yaml").write_text(yaml.safe_dump(s, sort_keys=False))
    print(f"{name:16s} {len(s['jobs']):3d} jobs")


if __name__ == "__main__":
    write("r8_leaftoken34", spec("main", [dict(CNX, fold=f, seed=s, variant="leaftoken") for s in (3, 4) for f in F]))
    write("r8_leafsnap_lt", spec("leafsnap", [dict(CNX, fold=f, seed=s, epochs=15, variant="leaftoken")
                                              for s in range(5) for f in F]),
          data="medleaf-esa-leafsnap", kernel_sources=[])
    write("r8_strong_patch", spec("strongaug", [dict(CNX, fold=f, seed=s, strong_aug=True, variant="patchpool", tag="strongaug")
                                                for s in range(3) for f in F]))
    write("r8_noveinloss", spec("noveinloss", [dict(CNX, fold=f, seed=0, vein_weight=0.0, tag="noveinloss", **VARIANTS[k])
                                               for f in F for k in ("plain", "strip")]))
