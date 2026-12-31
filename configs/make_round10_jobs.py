"""Round-10 kernel specs: seeds 1-2 of plain and strip pooling on the three transformer backbones.

  python configs/make_round10_jobs.py   -> configs/jobs/r10_vit_dino.yaml, r10_bioclip.yaml
Fixed before the runs (2026-12-30): copies of the seed-0 jobs with only the seed changed; field photographs only. Contrasts with
all three seeds: strip - plain per backbone, on raw (primary) and masked photographs. Reported whatever the outcome.
"""
from pathlib import Path

import yaml

J = Path(__file__).parent / "jobs"


def repeat(sources, out, n):
    specs = [yaml.safe_load((J / f"{s}.yaml").read_text()) for s in sources]
    assert all(s["common"] == specs[0]["common"] and s["kernel_sources"] == specs[0]["kernel_sources"] for s in specs)
    base = [j for s in specs for j in s["jobs"] if j["seed"] == 0 and j["variant"] in ("plain", "strip") and "tag" not in j]
    jobs = [{**j, "seed": k, "evals": ["crossdomain"]} for k in (1, 2) for j in base]
    assert len(jobs) == n and len({(j["backbone"], j["variant"], j["fold"], j["seed"]) for j in jobs}) == n, len(jobs)
    (J / f"{out}.yaml").write_text(yaml.safe_dump({**specs[0], "jobs": jobs}, sort_keys=False))
    print(out, len(jobs), "jobs")


if __name__ == "__main__":
    repeat(["main_vit", "r4_dinov2"], "r10_vit_dino", 40)
    repeat(["main_bioclip_a", "main_bioclip_b"], "r10_bioclip", 20)
