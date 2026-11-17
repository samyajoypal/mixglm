"""Build manuscript figures from completed, audited summaries; never fit models."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(data_root, out, comparison_root):
    root, out = Path(data_root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "production_summary_20261112.json").read_text())
    analysis = json.loads((root / "analysis_20261112.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    families = [("gaussian_t", "Gaussian / Student-t", "#287C8E"),
                ("gamma_lognormal", "Gamma / lognormal", "#B84C65"),
                ("poisson_nb2", "Poisson / NB2", "#747025")]
    cells = [c for c in summary["cells"] if c["budget"] == 50]
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.0), constrained_layout=True)
    for dgm, label, color in families:
        search = sorted([c for c in cells if c["experiment"] == "search" and c["dgm"] == dgm], key=lambda c: c["n_train"])
        coverage = sorted([c for c in cells if c["experiment"] == "coverage" and c["dgm"] == dgm], key=lambda c: c["n_train"])
        x = [c["n_train"] for c in search]
        ax[0, 0].errorbar(x, [c["strict_family_recovery"]["unconditional"]["rate"] for c in search],
                         yerr=[c["strict_family_recovery"]["unconditional"]["mcse"] for c in search],
                         color=color, marker="o", capsize=2, label=label)
        rmse = [np.sqrt(np.mean([v["rmse"] ** 2 for k, v in c["coverage"].items() if k.startswith("beta[")])) for c in coverage]
        ax[0, 1].plot(x, rmse, color=color, marker="o", label=label)
        ax[1, 0].errorbar(x, [c["beta_coordinates"]["unconditional_coverage"] for c in coverage],
                         yerr=[c["beta_coordinates"]["replication_level_mcse"] for c in coverage],
                         color=color, marker="o", capsize=2)
    for name, label, color in [("count_empirical_heterogeneous", "Correct heterogeneous tuple", "#287C8E"),
                               ("count_empirical_homogeneous_control", "Heterogeneous selection under control", "#B84C65")]:
        selected = sorted([c for c in cells if c["experiment"] == "inspired" and c["dgm"] == name], key=lambda c: c["n_train"])
        ax[1, 1].plot([c["n_train"] for c in selected], [c["heterogeneous_selected"]["unconditional"]["rate"] for c in selected],
                      marker="o", color=color, label=label)
    for panel, title, ylabel in zip(ax.flat,
        ("(a) Family recovery", "(b) Estimation error", "(c) Fixed-model intervals", "(d) Application-inspired counts"),
        ("Strict recovery probability", "Pooled coefficient RMSE", "Marginal coverage", "Selection probability")):
        panel.set(title=title, xlabel="Training sample size", ylabel=ylabel, xticks=[500, 1000, 1500])
        panel.grid(axis="y", alpha=.18)
    ax[0, 0].set_ylim(.4, 1.05)
    ax[0, 0].legend(fontsize=7, loc="lower right", frameon=False)
    ax[0, 1].set_yscale("log")
    ax[1, 0].axhline(.95, color="#555555", ls="--", lw=1)
    ax[1, 0].set_ylim(.82, .98)
    ax[1, 1].set_ylim(-.03, .65)
    ax[1, 1].legend(fontsize=6.3, loc="upper left", frameon=False)
    fig.savefig(out / "fig1.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.4), sharey=True, constrained_layout=True)
    for axis, (dgm, label, _) in zip(axes, families):
        rows = [next(r for r in analysis["support"] if r["dgm"] == dgm and r["scheme"] == scheme)
                for scheme in ("absolute", "score_scaled")]
        tp = np.array([r["true_positives"] for r in rows])
        fp = np.array([r["false_positives"] for r in rows])
        axis.bar([0, 1], tp, width=.6, color="#287C8E", label="True active slopes")
        axis.bar([0, 1], fp, bottom=tp, width=.6, color="#D18B96", label="False selections")
        axis.axhline(8, color="#555555", ls="--", lw=1)
        axis.set(title=label, xticks=[0, 1], xticklabels=["Absolute", "Score-scaled"], ylim=(0, 30))
        axis.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Mean selected slopes across components")
    axes[1].legend(loc="upper center", fontsize=7, frameon=False)
    fig.savefig(out / "fig2.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), constrained_layout=True)
    for j, dataset in enumerate(("rand", "parkinsons")):
        dataset_label = "RAND" if dataset == "rand" else "Parkinson"
        for scheme, label, color in (("absolute", "Absolute", "#287C8E"), ("score_scaled", "Score-scaled", "#B84C65")):
            fit = next(r for r in analysis["start_sensitivity"] if r["id"] == f"fullfit-{dataset}-nall-r0000" and r["scheme"] == scheme)
            axes[0, j].plot([2, 10, 25, 50], [fit["budgets"][str(b)]["selection_bic"] for b in (2, 10, 25, 50)],
                            color=color, marker="o", label=label)
            rows = sorted([r for r in analysis["splits"] if r["dataset"] == dataset and r["scheme"] == scheme], key=lambda r: r["id"])
            if len(rows) != 5:
                raise ValueError(f"Expected five splits for {dataset}, {scheme}")
            offset = -.09 if scheme == "absolute" else .09
            axes[1, j].scatter(np.arange(1, 6) + offset, [r["test_logscore_gain_vs_single"] for r in rows],
                               color=color, s=24, zorder=3, label=label)
        paired = {}
        for row in analysis["splits"]:
            if row["dataset"] == dataset:
                paired.setdefault(row["id"], {})[row["scheme"]] = row["test_logscore_gain_vs_single"]
        for split, (_, values) in enumerate(sorted(paired.items()), start=1):
            axes[1, j].plot([split - .09, split + .09],
                            [values["absolute"], values["score_scaled"]], color=".65", lw=.9, zorder=1)
        axes[0, j].set(title=f"{'(a)' if j == 0 else '(b)'} {dataset_label}: full-data BIC", xlabel="Start budget", ylabel="Selected BIC", xticks=[2, 10, 25, 50])
        axes[1, j].set(title=f"{'(c)' if j == 0 else '(d)'} {dataset_label}: held-out prediction", xlabel="Repeated split", ylabel="Log-score gain over single component", xticks=range(1, 6))
        axes[1, j].axhline(0, color="#555555", lw=1, ls="--")
        axes[0, j].legend(fontsize=8, frameon=False)
        for axis in axes[:, j]:
            axis.grid(axis="y", alpha=.18)
    fig.savefig(out / "fig3.pdf")
    plt.close(fig)
    homogeneous = json.loads((Path(comparison_root) / "homogeneous_comparisons_v3.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), constrained_layout=True)
    names = {"poisson": "Poisson", "nb2": "NB2", "gaussian": "Gaussian", "student_t": "Student-t"}
    for axis, dataset, component_families in zip(axes, ("rand", "parkinsons"),
                                                (("poisson", "nb2"), ("gaussian", "student_t"))):
        groups = [(family, k) for family in component_families for k in (2, 3)]
        axis.axvline(0, color=".4", lw=1, ls="--")
        for scheme, label, color, shift in (("absolute", "Absolute", "#287C8E", -.13),
                                            ("score_scaled", "Score-scaled", "#B84C65", .13)):
            for i, (family, k) in enumerate(groups):
                rows = sorted([r for r in homogeneous["applications"]
                               if r["dataset"] == dataset and r["experiment"] == "application"
                               and r["scheme"] == scheme and r["policy"] == "primary_50"
                               and r["family"] == family and r["k"] == k], key=lambda r: r["id"])
                if len(rows) != 5 or not all(r["eligible"] for r in rows):
                    raise ValueError(f"Incomplete comparison: {dataset}, {scheme}, {family}, K={k}")
                gains = [r["test"]["logscore_gain_heterogeneous"] for r in rows]
                axis.scatter(gains, i + shift + np.linspace(-.045, .045, 5),
                             color=color, s=15, alpha=.65, label=label if i == 0 else None)
                axis.scatter([np.mean(gains)], [i + shift], marker="D", color=color, s=30)
        axis.set_yticks(range(len(groups)), [f"{names[family]}, K={k}" for family, k in groups])
        axis.set_title("RAND" if dataset == "rand" else "Parkinson")
        axis.set_xlabel("Test log-score gain\nheterogeneous minus homogeneous", fontsize=8)
        axis.tick_params(labelsize=8)
        axis.invert_yaxis()
        axis.grid(axis="y", alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=2, fontsize=8, frameon=False)
    fig.savefig(out / "fig4.pdf")
    plt.close(fig)
    full = next(r for r in analysis["fullfit"] if r["dataset"] == "rand" and r["scheme"] == "absolute")
    names = full["coefficient_coordinates"]["feature_names"][1:]
    frequencies, available = Counter(), Counter()
    for row in analysis["splits"]:
        if row["dataset"] == "rand" and row["scheme"] == "absolute":
            for family, mask in zip(row["best"]["families"], row["best"]["support"]["mask"]):
                for name, selected in zip(row["coefficient_coordinates"]["feature_names"][1:], mask[1:]):
                    available[family, name] += 1
                    frequencies[family, name] += selected
    values = np.array([[frequencies[fam, name] / available[fam, name] for fam in ("nb2", "poisson")] for name in names])
    fig, axis = plt.subplots(figsize=(5.5, 10.0), constrained_layout=True)
    grid = axis.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    axis.set(xticks=[0, 1], xticklabels=["NB2", "Poisson"], yticks=np.arange(len(names)), yticklabels=names)
    axis.tick_params(axis="y", labelsize=7)
    for i, name in enumerate(names):
        for j, fam in enumerate(("nb2", "poisson")):
            axis.text(j, i, f"{frequencies[fam, name]}/{available[fam, name]}", va="center", ha="center", fontsize=7,
                      color="white" if values[i, j] >= .6 else "black")
    fig.colorbar(grid, ax=axis, label="Selection frequency across five splits", fraction=.05, pad=.05)
    fig.savefig(out / "fig5.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--comparison-root", required=True)
    args = parser.parse_args()
    main(args.data_root, args.out, args.comparison_root)
