"""Paired scorecards and TACO error transitions for the locked weight blend."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parents[1] / "results/cross"
DEST = OUT / "weight_mix"
LABELS = ["Food Organics", "Glass", "Metal", "Paper", "Plastic"]
DOMAINS = [
    ("RealWaste", "RealWaste5", LABELS),
    ("RealWaste", "RealWaste4", LABELS[1:]),
    ("TrashNet", "TrashNet4", LABELS[1:]),
    ("TACO", "TACO4", LABELS[1:]),
]


def records():
    base = pd.read_csv(OUT / "predictions.csv", dtype={"source_id": str})
    mix = pd.read_csv(DEST / "predictions.csv", dtype={"source_id": str})
    key = ["seed", "domain", "sample_id", "source_id", "true"]
    wide = mix.set_index(key).pred.rename("mix").to_frame()
    assert wide.index.is_unique and len(wide) == 3 * 5258
    for tag, mode in [("tuned", "layer4"), ("frozen", "frozen")]:
        mask = (
            (base["mode"] == mode)
            & (base.images_per_class == 200)
            & (base.augment == 0)
        )
        v = base[mask].set_index(key).pred
        assert (
            v.index.is_unique
            and v.index.difference(wide.index).empty
            and len(v) == len(wide)
        )
        wide[tag] = v
    assert not wide.isna().any().any()
    return wide.reset_index()


def compute():
    lock = json.loads((DEST / "selection.json").read_text())
    wide = records()
    scores = []
    for domain, scope, labels in DOMAINS:
        for seed, g in wide[(wide.domain == domain) & wide.true.isin(labels)].groupby(
            "seed"
        ):
            r = {"scope": scope, "seed": int(seed)}
            for model in ["tuned", "mix", "frozen"]:
                r[model] = f1_score(
                    g.true, g[model], average="macro", labels=labels, zero_division=0
                )
            r["delta"] = r["mix"] - r["tuned"]
            scores.append(r)
    scores = pd.DataFrame(scores)
    previous = pd.read_csv(OUT / "scores.csv").set_index(
        ["condition", "domain", "scope"]
    )
    for row in scores.itertuples():
        domain = row.scope[:-1]
        scope = "original5" if row.scope.endswith("5") else "shared4"
        for label, method in [("tuned", "layer4"), ("frozen", "frozen")]:
            reference = previous.loc[
                (f"{method}_n200_noaug_s{row.seed}", domain, scope), "macro_f1"
            ]
            assert abs(getattr(row, label) - reference) < 1e-10
    scores.to_csv(DEST / "paired_scores.csv", index=False)
    means = scores.groupby("scope").mean(numeric_only=True)
    gates = {k: bool(means.loc[k, "delta"] >= v) for k, v in lock["criteria"].items()}
    taco = wide[wide.domain == "TACO"].copy()
    ann = json.loads((OUT.parents[1] / "data/cross_cache/annotations.json").read_text())
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    type_by_id = {f"taco/{a['id']}": cats[a["category_id"]] for a in ann["annotations"]}
    taco["subtype"] = taco.sample_id.map(type_by_id)
    assert taco.subtype.notna().all()
    errors = []
    subsets = []
    for seed, grp in taco.groupby("seed"):
        for model in ("tuned", "mix", "frozen"):
            g = grp[grp.true == "Glass"]
            p = grp[grp.true == "Plastic"]
            right = int(g[model].eq("Glass").sum())
            calls = int(grp[model].eq("Glass").sum())
            errors.append(
                dict(
                    seed=seed,
                    model=model,
                    glass_n=len(g),
                    plastic_n=len(p),
                    glass_right=right,
                    glass_paper=int(g[model].eq("Paper").sum()),
                    plastic_glass=int(p[model].eq("Glass").sum()),
                    glass_calls=calls,
                    precision=right / calls,
                    recall=right / len(g),
                )
            )
            for sub, sg in [("all_glass", g), *g.groupby("subtype")]:
                hit = sg[model].eq("Glass")
                as_paper = sg[model].eq("Paper")
                subsets.append(
                    dict(
                        seed=seed,
                        model=model,
                        subtype=sub,
                        instances=len(sg),
                        photos=sg.source_id.nunique(),
                        correct=int(hit.sum()),
                        as_paper=int(as_paper.sum()),
                        image_weighted_recall=hit.groupby(sg.source_id).mean().mean(),
                        image_weighted_as_paper=as_paper.groupby(sg.source_id)
                        .mean()
                        .mean(),
                    )
                )
    e = pd.DataFrame(errors)
    s = pd.DataFrame(subsets)
    e.to_csv(DEST / "glass_by_seed.csv", index=False)
    s.to_csv(DEST / "glass_subtypes.csv", index=False)
    (DEST / "gates.json").write_text(json.dumps(gates, indent=2))
    print(means.to_string(), gates, flush=True)
    print(
        e.groupby("model")[
            ["glass_right", "glass_paper", "plastic_glass", "glass_calls"]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    compute()
