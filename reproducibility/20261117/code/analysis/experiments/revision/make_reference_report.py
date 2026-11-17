"""Create a readable comparison report and split-level plot from saved audits."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make(root):
    homogeneous = json.loads((root / "homogeneous_comparisons_v3.json").read_text())
    external = json.loads((root / "flexmix_review_native.json").read_text())
    louis = json.loads((root / "full_louis_validation.json").read_text())
    archive = json.loads((root / "cached_audit_v3.json").read_text())
    if not external["complete"]:
        raise ValueError("External benchmark is incomplete")
    attempts = [json.loads(p.read_text()) for p in (root / "mixture_benchmark/records").glob("*.json")]
    if len(attempts) != 210:
        raise ValueError(f"Expected 210 external attempt records, found {len(attempts)}")
    errors = sum(r["result"]["status"] != "ok" for r in attempts)
    nonconverged = sum(r["result"]["status"] == "ok" and not r["result"].get("converged") for r in attempts)
    reconstruction = sum(r["result"]["status"] == "ok" and r["result"].get("converged")
                         and not r["result"].get("eligible") for r in attempts)
    lines = ["HOMOGENEOUS MIXTURE COMPARISONS AND SAVED-FIT CHECKS", "",
        "Original simulation and mixglm application fits were not rerun. Lambda grid unchanged.",
        "Archived comparison: best train-BIC heterogeneous candidate versus each homogeneous family/K.",
        "External reference: original BIC-selected mixglm pipeline versus native FlexMix selected by training BIC.",
        "The two comparisons are different; neither uses test outcomes to select a fit.", "",
        "1. FULL-DATA APPLICATIONS AND FIVE ORIGINAL SPLITS", "",
        "Positive BIC difference = homogeneous BIC minus heterogeneous BIC.",
        "Positive test gains favour heterogeneous mixtures. Mean log score is per test observation.",
        "All five splits contribute; repeated splits overlap and are not independent replicates.",
        "One Parkinson split has an unavailable heterogeneous tuning candidate; survivor comparison retained.", ""]
    summaries = {(r["dataset"], r["scheme"], r["family"], r["k"]): r for r in homogeneous["application_summary"] if r["policy"] == "primary_50"}
    lines.append("Dataset     Scale          Family              K    BIC gap  Log-score gain     RMSE gain")
    for row in homogeneous["applications"]:
        if row["experiment"] != "fullfit" or row["policy"] != "primary_50" or row["k"] < 2:
            continue
        summary = summaries[(row["dataset"], row["scheme"], row["family"], row["k"])]
        lines.append(f'{row["dataset"]:11} {row["scheme"]:14} {row["family"]:18} {row["k"]:1d} {row["bic_gain_heterogeneous"]:10.2f} '
                     f'{summary["logscore_gain_heterogeneous"]["mean"]:15.7f} {summary["rmse_gain_heterogeneous"]["mean"]:13.6f}')
    lines.extend(["", "The large score-scaled NB2 K=3 RMSE loss includes an extreme held-out extrapolation;",
                  "it is not evidence of a uniform predictive advantage.", "",
                  "2. CONTROLLED SIMULATIONS: HOMOGENEOUS TWO-COMPONENT REFERENCES", "",
                  "100 replications per cell, 50 original starts, independent test n=2000; no additional fits.",
                  "DGM                 n    Comparator         Mean BIC gap  Mean log-score gain  BIC wins/100"])
    for row in homogeneous["simulation_summary"]:
        if row["experiment"] != "search" or row["k"] != 2:
            continue
        lines.append(f'{row["dgm"]:19} {row["n_train"]:4d} {row["family"]:18} {row["bic_gain_heterogeneous"]["mean"]:12.3f} '
                     f'{row["logscore_gain_heterogeneous"]["mean"]:20.7f} {row["bic_gain_heterogeneous"]["positive"]:6d}/100')
    lines.extend(["", "Beta mixtures were not fitted: neither application is a proportion response in (0,1).",
                  "Lognormal comparisons use the existing positive-response simulation, without outcome rescaling.", "",
                  "3. EXPLORATORY NATIVE FLEXMIX REFERENCES", "",
                  "FlexMix 2.3-21; Gaussian for Parkinson, Poisson for RAND; K=1,2,3.",
                  "One start for K=1, ten starts each for K=2,3; maximum 500 EM iterations; 60-second process deadline.",
                  "Same original training/test rows and train-only predictor preparation; constant mixing weights.",
                  "Native convergence plus finite likelihood reconstruction defines reference eligibility.",
                  "Common-coordinate stationarity is reported separately; Gaussian's native variance update is not ML-matched.",
                  "Poisson predictions use the native R floor max(exp(eta), machine epsilon), not unrestricted exp(eta).",
                  "Earlier unclipped re-evaluations are preserved in JSON; corrected scoring does not change selected fits or eligibility.",
                  "Original mixglm pipeline uses 50 starts and penalty/support search: this is NOT equal-compute comparison.",
                  "Full pipeline differences cannot isolate the effect of heterogeneous families from regularization or optimization.",
                  f'Attempt statuses: {external["attempt_status"]}; native eligible: {external["native_eligible"]}/{external["planned"]}.',
                  f'Exclusions: {errors} package errors, {nonconverged} native nonconvergence, {reconstruction} likelihood-reconstruction checks.',
                  'Reconstruction tolerance is 1e-7 * (1 + abs(package loglikelihood)); excluded checks are not package nonconvergence.',
                  f'Serial benchmark time including process startup: {external["wall_seconds_serial"] / 60:.2f} minutes.', "",
                  "Dataset     Scale          n  Mean LS gain   Median LS gain  Mean RMSE gain  LS wins"])
    for row in external["prediction_summary"]:
        if row["policy"] != "primary":
            continue
        ls, rmse = row["logscore_gain"], row["rmse_gain"]
        lines.append(f'{row["dataset"]:11} {row["scheme"]:14} {ls["n"]:1d} {ls["mean"]:13.6f} '
                     f'{ls["median"]:15.6f} {rmse["mean"]:15.6f} {ls["positive"]}/{ls["n"]}')
    rand = [r["scores"] for r in external["paired_predictions"] if r["dataset"] == "rand" and r["policy"] == "primary" and r["scheme"] == "absolute"]
    ls, rmse = [r["logscore_gain"] for r in rand], [r["rmse_gain"] for r in rand]
    lines.extend(["", "RAND's average gains are influenced by individual poor held-out reference fits:",
                  f'absolute-scale log-score gains range {min(ls):.5f} to {max(ls):.5f}, with median {np.median(ls):.5f};',
                  f'RMSE gains range {min(rmse):.5f} to {max(rmse):.5f}, with median {np.median(rmse):.5f}. Report split-level results, not only averages.'])
    lines.extend(["", "Native-package selected references (K, train BIC, test log score, RMSE):"])
    for row in external["native_references"]:
        fit = row["result"]
        lines.append(f'{row["id"]}: K={fit["actual_k"]}, BIC={fit["bic"]:.3f}, '
                     f'LS={fit["test"]["logscore"]:.6f}, RMSE={fit["test"]["rmse"]:.6f}; '
                     f'all-K coverage={row["comparison_complete"]}; per-K={row["per_k"]}')
    lines.extend(["", "Same-submodel comparison against saved dense unpenalized 10-start mixglm fits:",
                  "The best native fit and the best common-certified fit are retained separately.",
                  "Matched likelihood gaps are unavailable when no reference passes the common check."])
    for row in external["matched_comparisons"]:
        if row["dataset"] == "rand":
            lines.append(f'{row["id"]} K={row["k"]}: native LL={row["native_loglik"]}; '
                         f'matched-certified LL={row["matched_loglik"]}; mixglm-minus-certified gap={row["matched_gap_mixglm_minus_flexmix"]}')
    lines.extend(["", "FlexMix documentation: https://cran.r-project.org/web/packages/flexmix/refman/flexmix.html",
                  "Leisch (2004): https://doi.org/10.18637/jss.v011.i08", "",
                  "4. SAVED-FIT AND DERIVATIVE CHECKS", "",
                  f'Full Louis matrices: {louis["passed"]}/{louis["total"]} randomized checks pass; all three finite-difference steps pass.',
                  "No model fitting in the Louis or archive-retention checks.",
                  "Eight mapped saved states pass the target-coordinate first-order check at tolerance 1e-5.",
                  "Passing this finite-tolerance check does not establish exact stationarity or global/interior maxima."])
    for row in archive["comparisons"]:
        if row["augmented_gain"] > .001:
            lines.append(f'{row["id"]} {row["scheme"]}: original={row["primary"]["selection_bic"]:.4f}, '
                         f'retained={row["retained"]["selection_bic"]:.4f}, augmented={row["augmented"]["selection_bic"]:.4f}, '
                         f'tuple={row["augmented"]["families"]}')
    lines.extend(["", "Native FlexMix results are a qualified exploratory reference, not an equal-compute comparison.",
                  "Remaining limitations: restricted penalty path, nonregular boundary selection, and unexplained problematic coverage modes.",
                  "Neither a full rerun nor a lambda-grid expansion was performed."])
    (root / "comparison_report.txt").write_text("\n".join(lines) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, dataset, families in zip(axes, ("rand", "parkinsons"), (("poisson", "nb2"), ("gaussian", "student_t"))):
        groups = [(family, k) for family in families for k in (2, 3)]
        ax.axvline(0, color=".3", lw=1)
        for scale, color, shift in (("absolute", "#237d91", -.12), ("score_scaled", "#bd4765", .12)):
            for i, (family, k) in enumerate(groups):
                rows = [r for r in homogeneous["applications"] if r["dataset"] == dataset and r["experiment"] == "application"
                        and r["scheme"] == scale and r["policy"] == "primary_50" and r["family"] == family and r["k"] == k]
                values = [r["test"]["logscore_gain_heterogeneous"] for r in rows]
                ax.scatter(values, i + shift + np.linspace(-.04, .04, len(values)), color=color, s=28,
                           alpha=.6, label=scale.replace("_", " ") if i == 0 else None)
                ax.scatter([np.mean(values)], [i + shift], marker="D", color=color, s=45)
        names = {"poisson": "Poisson", "nb2": "NB2", "gaussian": "Gaussian", "student_t": "Student-t"}
        ax.set_yticks(range(len(groups)), [f'{names[family]}, K={k}' for family, k in groups])
        ax.set_title("RAND" if dataset == "rand" else "Parkinson (participant-held-out)")
        ax.set_xlabel("Test log-score gain: heterogeneous minus homogeneous")
        ax.invert_yaxis()
        ax.grid(axis="y", alpha=.15)
        ax.legend(loc="best", frameon=False)
    fig.suptitle("Training-BIC-selected candidates; dots = five splits, diamonds = mean", fontsize=12)
    fig.savefig(root / "homogeneous_comparisons.png", dpi=170)
    plt.close(fig)
    print(root / "comparison_report.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    make(parser.parse_args().root)
