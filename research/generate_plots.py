"""
Generate publication-quality evaluation figures from research/outputs/experiment_results.json.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUT_DIR
from metrics import compute_roc_pr_auc


def main():
    with open(OUTPUT_DIR / "experiment_results.json") as f:
        res = json.load(f)

    plots_dir = OUTPUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    })

    # Fig 1: ROC & PR Curves on Held-Out 8 Test Trips
    s42 = res["exp8_frozen_test"]["seed42_arrays_for_plots"]
    yt = np.asarray(s42["y_test"], dtype=np.int32)
    series = [
        ("Phase 1 Baseline (V1 Global)", np.asarray(s42["sc_base"]), "#9E9E9E", "--"),
        ("Mode A: Global Consensus", np.asarray(s42["sc_glob"]), "#2196F3", "-."),
        ("Mode B: Session-Adaptive IF", np.asarray(s42["sc_loc_if"]), "#FF9800", ":"),
        ("Mode B: Session-Adaptive LOF", np.asarray(s42["sc_loc_lof"]), "#9C27B0", "-."),
        ("Mode B: Local IF+LOF Consensus", np.asarray(s42["sc_loc_cons"]), "#00C853", "-"),
        ("Mode C: Hybrid Global+Local", np.asarray(s42["sc_hyb"]), "#E91E63", "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for label, sc, col, ls in series:
        roc_auc, pr_auc, fpr, tpr, rec, prec = compute_roc_pr_auc(yt, sc)
        axes[0].plot(fpr, tpr, color=col, linestyle=ls, lw=1.9, label=f"{label} (AUC={roc_auc:.3f})")
        axes[1].plot(rec, prec, color=col, linestyle=ls, lw=1.9, label=f"{label} (AP={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.4)
    axes[0].set_title("Held-Out Test ROC Curves (8 Disjoint Trips)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8, loc="lower right")

    pos_rate = float(np.mean(yt))
    axes[1].axhline(pos_rate, color="k", linestyle=":", alpha=0.4, label=f"Random Baseline ({pos_rate:.3f})")
    axes[1].set_title("Held-Out Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 0.35)
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(plots_dir / "fig1_roc_pr_curves.png")
    plt.close(fig)

    # Fig 2: Feature Schema Ablation + IF Hyperparameter Grid (Validation)
    exp2 = res["exp2_feature_ablation"]
    exp3 = res["exp3_iforest_grid"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    f_keys = list(exp2.keys())
    x = np.arange(len(f_keys))
    rocs = [exp2[k]["roc_mean"] for k in f_keys]
    prs = [exp2[k]["pr_mean"] for k in f_keys]
    axes[0].bar(x - 0.18, rocs, width=0.36, color="#5C6BC0", label="ROC-AUC")
    axes[0].bar(x + 0.18, [p * 4.0 for p in prs], width=0.36, color="#26A69A", label="PR-AUC x 4")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([k.replace("_", "\n") for k in f_keys], fontsize=8)
    axes[0].set_ylim(0.4, 0.85)
    axes[0].set_title("Validation Feature Ablation (5-Seed Mean)")
    axes[0].legend(fontsize=8)

    g_keys = list(exp3.keys())
    gx = np.arange(len(g_keys))
    g_prs = [exp3[k]["pr_mean"] for k in g_keys]
    g_stds = [exp3[k]["seed_score_std"] for k in g_keys]
    ax2 = axes[1].twinx()
    axes[1].bar(gx, g_prs, width=0.5, color="#7E57C2", alpha=0.85, label="PR-AUC")
    ax2.plot(gx, g_stds, color="#FF7043", marker="o", lw=2, label="Cross-Seed Score Std")
    axes[1].set_xticks(gx)
    axes[1].set_xticklabels(g_keys, fontsize=8, rotation=20)
    axes[1].set_ylabel("Validation PR-AUC")
    ax2.set_ylabel("Score Instability (Lower Better)")
    axes[1].set_title("Isolation Forest (Trees, Subsample) Trade-off")
    fig.tight_layout()
    fig.savefig(plots_dir / "fig2_feature_and_if_ablation.png")
    plt.close(fig)

    # Fig 3: Adaptation Duration Curves & Speed-Stratified Performance
    exp6 = res["exp6_adaptation_durations"]
    exp7 = res["exp7_speed_regimes"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    durs = [30, 60, 120, 300]
    for label, field, col in [
        ("Mode A: Global Consensus", "ModeA_Global", "#2196F3"),
        ("Mode B: Local Untrimmed", "ModeB_Untrimmed", "#FFA726"),
        ("Mode B: Local Trimmed (90%)", "ModeB_Trimmed90", "#00C853"),
        ("Mode C: Hybrid Global+Local", "ModeC_Hybrid", "#E91E63"),
    ]:
        vals = [exp6[f"dur_{d}s"][field]["roc_auc"] for d in durs]
        axes[0].plot(durs, vals, marker="o", lw=2, color=col, label=label)
    axes[0].set_title("Validation ROC-AUC vs Adaptation Duration")
    axes[0].set_xlabel("Unlabeled Adaptation Prefix (seconds)")
    axes[0].set_ylabel("Validation ROC-AUC (Post-300s Tail)")
    axes[0].set_xticks(durs)
    axes[0].legend(fontsize=8)

    sp_keys = list(exp7.keys())
    sx = np.arange(len(sp_keys))
    axes[1].bar(sx - 0.18, [exp7[k]["roc_auc"] for k in sp_keys], width=0.35, color="#42A5F5", label="ROC-AUC")
    axes[1].bar(sx + 0.18, [exp7[k]["pr_auc"] for k in sp_keys], width=0.35, color="#66BB6A", label="PR-AUC")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(sp_keys, fontsize=9)
    axes[1].set_title("Speed-Stratified Performance (Validation)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig3_adaptation_and_speed.png")
    plt.close(fig)

    # Fig 4: Per-Defect Detection Rate & Calibrated Score Distribution (Held-Out Test)
    tb = res["exp8_frozen_test"]["per_tag_breakdown"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    tags = [t for t in ["Pothole", "Bumper", "BrokenRoad", "Turn", "BusStop", "Normal"] if t in tb]
    tx = np.arange(len(tags))
    r_base = [100.0 * tb[t]["baseline_flagged"] / tb[t]["total"] for t in tags]
    r_loc = [100.0 * tb[t]["local_cons_flagged"] / tb[t]["total"] for t in tags]
    r_hyb = [100.0 * tb[t]["hybrid_cons_flagged"] / tb[t]["total"] for t in tags]
    axes[0].bar(tx - 0.25, r_base, width=0.25, color="#9E9E9E", label="Phase 1 Baseline")
    axes[0].bar(tx, r_loc, width=0.25, color="#00C853", label="Mode B Local Consensus")
    axes[0].bar(tx + 0.25, r_hyb, width=0.25, color="#E91E63", label="Mode C Hybrid")
    axes[0].set_xticks(tx)
    axes[0].set_xticklabels(tags, fontsize=9)
    axes[0].set_ylabel("Flagged Windows (%)")
    axes[0].set_title("Per-Category Detection vs False-Alarm Rate (Test)")
    axes[0].legend(fontsize=8)

    sc_loc = np.asarray(s42["sc_loc_cons"])
    axes[1].hist(sc_loc[yt == 0], bins=35, density=True, alpha=0.55, color="#42A5F5", label="Normal / Maneuvers")
    axes[1].hist(sc_loc[yt == 1], bins=35, density=True, alpha=0.65, color="#FF5252", label="Road Defects (Pothole/Bump/Broken)")
    axes[1].set_title("Calibrated Consensus Score Distribution (Held-Out Test)")
    axes[1].set_xlabel("Calibrated Consensus Score [0, 1]")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig4_tag_breakdown_and_scores.png")
    plt.close(fig)

    print("Generated 4 plots in:", plots_dir)


if __name__ == "__main__":
    main()
