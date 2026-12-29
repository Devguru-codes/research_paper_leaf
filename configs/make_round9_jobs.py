"""Round-9 kernel spec (sixth review): a published domain-generalisation method as a further baseline.

  python configs/make_round9_jobs.py   -> configs/jobs/r9_mixstyle.yaml
Fixed before the runs (2026-12-29): MixStyle with the authors' defaults (p=0.5, alpha=0.1, random shuffle) after the
first two ConvNeXt stages, plain and strip pooling, 5 folds x seeds 0-2, no tuning. Contrasts on raw (primary) and masked
photographs: plain+MixStyle - plain, strip+MixStyle - plain+MixStyle, strip+MixStyle - strip. Reported whatever the outcome.
"""
import yaml

from make_main_jobs import OUT, VARIANTS, spec

if __name__ == "__main__":
    s = spec("mixstyle", [dict(backbone="convnext_tiny", fold=f, seed=s, mixstyle=True, tag="mixstyle", evals=["crossdomain"],
                               **VARIANTS[k]) for s in range(3) for f in range(5) for k in ("plain", "strip")])
    (OUT / "r9_mixstyle.yaml").write_text(yaml.safe_dump(s, sort_keys=False))
    print(len(s["jobs"]), "jobs")
