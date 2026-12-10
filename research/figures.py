"""Publication-style figures from results.json (matplotlib; PNG + PDF)."""
from __future__ import annotations

from pathlib import Path


def make_figures(r: dict, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
    HEMA, EOS = "#2f3d73", "#c23b57"

    def save(fig, name):
        fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=200); fig.savefig(out / f"{name}.pdf"); plt.close(fig)

    # 1 forest plot of AUROC
    names = sorted(r["models"], key=lambda k: r["models"][k]["metrics"]["cal.auroc"]["mean"])
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(names) + 1.3))
    for i, n in enumerate(names):
        m = r["models"][n]["metrics"]["cal.auroc"]
        ax.errorbar(m["mean"], i, xerr=[[m["mean"] - m["lo"]], [m["hi"] - m["mean"]]], fmt="o", color=EOS if n == r["primary"] else HEMA, capsize=3)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace("_", " ") for n in names]); ax.set_xlabel("ROC-AUC (calibrated, 95% corrected interval)")
    save(fig, "fig_auroc_forest")
    # 2 reliability
    c = r["calibration"]; fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.plot(c["prob_pred"], c["prob_true"], "o-", color=HEMA)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed fraction malignant")
    ax.set_title(f"slope {c['slope']:.2f}, intercept {c['intercept']:.2f}", fontsize=9); save(fig, "fig_calibration")
    # 3 decision curve
    d = r["decision_curve"]; fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.fill_between(d["thresholds"], d["model_lo"], d["model_hi"], color=HEMA, alpha=.18); ax.plot(d["thresholds"], d["model"], color=HEMA, label="model")
    ax.plot(d["thresholds"], d["treat_all"], color=EOS, label="treat all"); ax.axhline(0, color="k", lw=.8, label="treat none")
    ax.set_ylim(-0.05, max(d["treat_all"] + d["model"]) * 1.1); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit"); ax.legend(frameon=False); save(fig, "fig_decision_curve")
    # 4 ablation, 5 noise, 6 learning curve
    ab = r["ablation"]; fig, ax = plt.subplots(figsize=(5.4, 3))
    ax.barh([a["features"] for a in ab], [a["auroc"] for a in ab], xerr=[[a["auroc"] - a["lo"] for a in ab], [a["hi"] - a["auroc"] for a in ab]], color=HEMA)
    ax.set_xlim(min(a["lo"] for a in ab) - .01, 1.0); ax.set_xlabel("ROC-AUC"); save(fig, "fig_ablation")
    nz = r["noise"]; fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.errorbar([n["relative_noise"] * 100 for n in nz], [n["auroc"] for n in nz], yerr=[[n["auroc"] - n["auroc_lo"] for n in nz], [n["auroc_hi"] - n["auroc"] for n in nz]], marker="o", color=EOS, capsize=3)
    ax.set_xlabel("Relative measurement noise (%)"); ax.set_ylabel("ROC-AUC"); save(fig, "fig_noise")
    lc = r["learning_curve"]; fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.errorbar([l["n_train"] for l in lc], [l["auroc"] for l in lc], yerr=[l["sd"] for l in lc], marker="o", color=HEMA, capsize=3)
    ax.set_xlabel("Training samples"); ax.set_ylabel("ROC-AUC"); save(fig, "fig_learning_curve")
