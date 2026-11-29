"""Compute the four- and five-class scorecards, paired differences and defense figures."""

import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from images import ROOT, load_image

OUT = ROOT / "results/cross"
FIG = OUT / "figures"
ALL = ["Food Organics", "Glass", "Metal", "Paper", "Plastic"]
MATERIALS = ALL[1:]
DOMAINS = ["RealWaste", "TrashNet", "TACO"]
METHODS = [
    "frozen_n10_noaug",
    "frozen_n200_noaug",
    "frozen_n200_aug",
    "layer4_n200_noaug",
    "layer4_n200_aug",
]
LABELS = [
    "Frozen · 10",
    "Frozen · 200",
    "Frozen · 200 + aug",
    "Fine-tuned · 200",
    "Fine-tuned · 200 + aug",
]
COLORS = ["#8b9097", "#156aab", "#1897ac", "#ba4a18", "#c28b08"]
CONTRASTS = {
    "fine_tune_noaug": (3, 1),
    "fine_tune_aug": (4, 2),
    "augment_frozen": (2, 1),
    "augment_layer4": (4, 3),
    "more_data_frozen": (1, 0),
}


def metrics(pred, manifest):
    rows, matrices = [], []
    duplicates = pd.read_csv(OUT / "near_duplicates.csv")
    source_pairs = duplicates[
        (duplicates.domain1 == "RealWaste")
        & (duplicates.domain2 == "RealWaste")
        & (duplicates.split1 != duplicates.split2)
    ]
    flagged = set(source_pairs.loc[source_pairs.split2 == "test", "second"])
    flagged.update(source_pairs.loc[source_pairs.split1 == "test", "first"])
    pred["method"] = pred["condition"].str.rsplit("_s", n=1).str[0]
    keys = {f"{m}_s{s}" for m in METHODS for s in range(3)}
    assert (
        set(pred.condition) == keys
        and not pred.duplicated(["condition", "sample_id"]).any()
    )
    truth = manifest.set_index("sample_id").sort_index()[
        ["domain", "source_id", "label"]
    ]
    for cond, group in pred.groupby("condition"):
        check = (
            group.set_index("sample_id")
            .sort_index()[["domain", "source_id", "true"]]
            .copy()
        )
        check.columns = truth.columns
        assert check.equals(truth), f"Sample or truth mismatch for {cond}"
        for domain in DOMAINS:
            dg = group[group.domain == domain]
            scopes = (
                ["shared4", "original5", "shared4_clean", "original5_clean"]
                if domain == "RealWaste"
                else ["shared4"]
            )
            for scope in scopes:
                labels = ALL if scope.startswith("original5") else MATERIALS
                selected = dg[dg.true.isin(labels)]
                if scope.endswith("_clean"):
                    selected = selected[~selected.sample_id.isin(flagged)]
                cm = (
                    pd.crosstab(selected.true, selected.pred)
                    .reindex(index=ALL, columns=ALL, fill_value=0)
                    .to_numpy()
                )
                assert cm.sum() == len(selected)
                support = cm.sum(axis=1)
                diag = np.diag(cm)
                f1 = 2 * diag / np.maximum(support + cm.sum(axis=0), 1)
                recall = diag / np.maximum(support, 1)
                idx = [ALL.index(c) for c in labels]
                row = {
                    "condition": cond,
                    "method": group.method.iloc[0],
                    "seed": int(group.seed.iloc[0]),
                    "domain": domain,
                    "scope": scope,
                    "n": int(cm.sum()),
                    "macro_f1": f1[idx].mean(),
                    "accuracy": diag.sum() / cm.sum(),
                }
                for i in idx:
                    row["recall_" + ALL[i]] = recall[i]
                rows.append(row)
                matrices.append(
                    {
                        "condition": cond,
                        "domain": domain,
                        "scope": scope,
                        "classes": ALL,
                        "matrix": cm.tolist(),
                    }
                )
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    (OUT / "confusion.json").write_text(json.dumps(matrices, indent=1))
    summary = scores.groupby(["method", "domain", "scope"], sort=False)[
        ["macro_f1", "accuracy"] + ["recall_" + c for c in ALL]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(OUT / "summary.csv", index=False)
    wide = scores.pivot(
        index=["domain", "scope", "seed"], columns="method", values="macro_f1"
    )
    diffs = pd.DataFrame(
        {k: wide[METHODS[i]] - wide[METHODS[j]] for k, (i, j) in CONTRASTS.items()}
    )
    diffs["augmentation_interaction"] = diffs.augment_layer4 - diffs.augment_frozen
    diffs.to_csv(OUT / "paired_differences.csv")
    return scores, summary


def ranking_plot(scores):
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    data = scores[scores.scope == "shared4"]
    for i, (m, label, c) in enumerate(zip(METHODS, LABELS, COLORS)):
        table = (
            data[data.method == m]
            .groupby("domain")
            .macro_f1.agg(["mean", "std"])
            .reindex(DOMAINS)
        )
        x = np.arange(3) + (i - 2) * 0.028
        ax.errorbar(
            x,
            table["mean"],
            yerr=table["std"],
            color=c,
            marker=["o", "s", "s", "D", "D"][i],
            ls="--" if i in (2, 4) else "-",
            label=label,
            capsize=3,
            lw=2,
        )
    ax.set(
        xticks=range(3),
        xticklabels=[
            "RealWaste\nLandfill",
            "TrashNet\nWhite backdrop",
            "TACO\nIndoor and outdoor crops",
        ],
        ylabel="Macro-F1 on four shared materials",
        ylim=(0, 1),
    )
    ax.set_title(
        "Does the model ranking travel across scenes?", loc="left", weight="bold"
    )
    ax.legend(loc="lower left", frameon=True, ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(FIG / "cross_scene.png", dpi=185)
    plt.close(fig)


def material_plot(scores):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, domain in zip(axes, DOMAINS):
        values = (
            scores[(scores.scope == "shared4") & (scores.domain == domain)]
            .groupby("method")[["recall_" + c for c in MATERIALS]]
            .mean()
            .reindex(METHODS)
            .values
        )
        img = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v > 0.58 else "#17212b",
                fontsize=9,
            )
        ax.set(
            xticks=range(4),
            xticklabels=MATERIALS,
            yticks=range(5),
            yticklabels=LABELS,
            title=domain,
        )
        ax.tick_params(axis="x", rotation=35)
    fig.colorbar(img, ax=axes, shrink=0.75, label="Mean recall over three seeds")
    fig.suptitle("Which materials are missed in each scene?", weight="bold")
    fig.savefig(FIG / "material_recall.png", dpi=185)
    plt.close(fig)


def case_plot(pred, manifest):
    comparison = [METHODS[1] + "_s0", METHODS[3] + "_s0"]
    sel = pred[pred.condition.isin(comparison) & (pred.domain != "RealWaste")]
    wide = sel.pivot(index="sample_id", columns="condition", values="pred")
    wide.columns = ["frozen", "tuned"]
    cases = manifest.set_index("sample_id").join(wide, how="inner").sort_index()
    ok = cases.frozen == cases.label
    new = cases.tuned == cases.label
    groups = [
        ("Both correct", ok & new),
        ("Corrected by tuning", ~ok & new),
        ("Lost after tuning", ok & ~new),
    ]
    rng = random.Random(5701)
    fig, axes = plt.subplots(3, 3, figsize=(10, 9), layout="constrained")
    drawn = []
    for (title, mask), axs in zip(groups, axes):
        subset = cases[mask]
        ids = rng.sample(sorted(subset.index), min(3, len(subset)))
        for j, ax in enumerate(axs):
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(f"{title}\n{len(subset):,} cases", weight="bold")
            if j >= len(ids):
                ax.axis("off")
                continue
            r = cases.loc[ids[j]].to_dict()
            ax.imshow(load_image(r))
            ax.set_title(
                f"{r['domain']} · true {r['label']}\n{r['frozen']} → {r['tuned']}",
                fontsize=10,
            )
            drawn.append(dict(sample_id=ids[j], group=title, total=len(subset), **r))
    pd.DataFrame(drawn).to_csv(OUT / "case_examples.csv", index=False)
    fig.suptitle(
        "External examples · frozen → fine-tuned\n200 images per class, no augmentation, seed 0",
        weight="bold",
    )
    fig.savefig(FIG / "external_cases.png", dpi=165)
    plt.close(fig)
    counts = {title: int(mask.sum()) for title, mask in groups}
    counts["Both wrong"] = int((~ok & ~new).sum())
    return counts


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(
        OUT / "manifest.csv", keep_default_na=False, dtype={"source_id": str}
    )
    pred = pd.read_csv(OUT / "predictions.csv", dtype={"source_id": str})
    scores, summary = metrics(pred, manifest)
    ranking_plot(scores)
    material_plot(scores)
    counts = case_plot(pred, manifest)
    (OUT / "case_counts.json").write_text(json.dumps(counts, indent=2))
    print(summary[["macro_f1_mean", "macro_f1_std"]].round(4).to_string())
    print(counts)


if __name__ == "__main__":
    main()
