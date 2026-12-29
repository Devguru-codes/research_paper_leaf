"""Round-7 kernel spec: does the transformer alone explain the localisation gain? Plus simple field baselines.

  python configs/make_round7_jobs.py   -> configs/jobs/r7_leaftoken.yaml
`leaftoken` is strip pooling with every token averaged over the whole leaf: same tokens, parameters and
transformer, no localisation. Fixed before the runs: seeds 0-2 (15 runs), analysed by
`python -m src.study_contrasts results/kaggle control`. strip - leaftoken is the effect of localisation;
leaftoken - maskpool is the effect of the transformer.
The same notebook runs the frozen-feature baselines (src/baseline_frozen.py): DeepHerb-style and BioCLIP 2.
"""
from pathlib import Path

import yaml

from make_main_jobs import spec

OUT = Path(__file__).resolve().parent / "jobs"

if __name__ == "__main__":
    jobs = [dict(backbone="convnext_tiny", fold=f, seed=s, evals=["crossdomain"], variant="leaftoken")
            for s in range(3) for f in range(5)]
    jobs += [dict(chain=[["src.baseline_frozen", m]]) for m in ("xception", "bioclip2")]
    (OUT / "r7_leaftoken.yaml").write_text(yaml.safe_dump(spec("main", jobs, pip=("lpips", "open_clip_torch")), sort_keys=False))
    print("r7_leaftoken", len(jobs), "jobs")
