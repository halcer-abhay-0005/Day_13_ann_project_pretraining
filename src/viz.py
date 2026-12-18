"""Figures for the Day 13 report. Agg backend, no interactive windows."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLOT_STYLE = {
    "figure.dpi": 135,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
}

COLORS = {
    "S0_scratch": "#333333",
    "S0t_scratch_target_scaler": "#777777",
    "T1_frozen_encoder": "#1b6ca8",
    "T2_unfreeze_last_block": "#2a9d8f",
    "T3_finetune_all": "#e9a33a",
    "T4_ssl_finetune_all": "#9b5de5",
    "N1_shifted_finetune_all": "#c1121f",
    "N2_shifted_frozen_encoder": "#7f0000",
}
LABELS = {
    "S0_scratch": "scratch",
    "S0t_scratch_target_scaler": "scratch (target scaler)",
    "T1_frozen_encoder": "frozen encoder",
    "T2_unfreeze_last_block": "last block",
    "T3_finetune_all": "full fine-tune",
    "T4_ssl_finetune_all": "SSL + fine-tune",
    "N1_shifted_finetune_all": "inverted init, fine-tune",
    "N2_shifted_frozen_encoder": "inverted init, frozen",
}


def plot_full_data(table: dict, path) -> None:
    arms = list(table)
    means = [table[a]["pr_auc_mean"] for a in arms]
    stds = [table[a]["pr_auc_std"] for a in arms]
    x = np.arange(len(arms))
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(9.0, 3.8))
        ax.bar(x, means, yerr=stds, capsize=4,
               color=[COLORS.get(a, "grey") for a in arms], alpha=0.88)
        for i, arm in enumerate(arms):
            folds = [f["pr_auc_mean"] for f in table[arm]["folds"]]
            ax.scatter(np.full(len(folds), i), folds, color="black", s=14, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(a, a) for a in arms], rotation=18, ha="right")
        ax.set_ylabel("dev PR-AUC (mean of 3 folds, 3 seeds)")
        ax.set_title("Same folds, same budget: what the initialisation buys")
        ax.axhline(table["S0_scratch"]["pr_auc_mean"], color="#333333", ls=":", lw=1)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_data_efficiency(summary: dict, path,
                         arms=("S0_scratch", "T1_frozen_encoder", "T2_unfreeze_last_block",
                               "T3_finetune_all", "T4_ssl_finetune_all",
                               "N1_shifted_finetune_all",
                               "N2_shifted_frozen_encoder")) -> None:
    frame = pd.DataFrame(summary.values())
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for arm in arms:
            part = frame[frame.arm == arm].sort_values("n_train")
            ax.plot(part.n_train, part.pr_auc_mean, marker="o", ms=4,
                    color=COLORS.get(arm, "grey"), label=LABELS.get(arm, arm),
                    lw=2.0 if arm != "S0_scratch" else 2.4,
                    ls="--" if arm == "S0_scratch" else "-")
            ax.fill_between(part.n_train,
                            part.pr_auc_mean - part.pr_auc_seed_sd,
                            part.pr_auc_mean + part.pr_auc_seed_sd,
                            color=COLORS.get(arm, "grey"), alpha=0.10)
        ax.set_xscale("log", base=2)
        ax.set_xticks([120, 250, 500, 1000, 2000, 3600])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("target training rows (log scale)")
        ax.set_ylabel("validation PR-AUC (fold 2, mean of 3 seeds)")
        ax.set_title("How much target data replaces the pretrained encoder")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_gain_vs_data(summary: dict, path,
                      arms=("T1_frozen_encoder", "T2_unfreeze_last_block", "T3_finetune_all",
                            "T4_ssl_finetune_all", "N1_shifted_finetune_all",
                            "N2_shifted_frozen_encoder")) -> None:
    frame = pd.DataFrame(summary.values())
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.0, 3.9))
        for arm in arms:
            part = frame[frame.arm == arm].sort_values("n_train")
            ax.plot(part.n_train, part.vs_scratch_mean, marker="o", ms=4,
                    color=COLORS.get(arm, "grey"), label=LABELS.get(arm, arm),
                    lw=2.0 if arm != "N1_shifted_finetune_all" else 1.6,
                    ls="--" if arm == "N1_shifted_finetune_all" else "-")
        ax.axhline(0.0, color="black", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([120, 250, 500, 1000, 2000, 3600])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("target training rows (log scale)")
        ax.set_ylabel("PR-AUC gain over scratch")
        ax.set_title("Transfer gain shrinks as target data grows, and can go negative")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_compute_curve(curve: pd.DataFrame, path,
                       arms=("S0_scratch", "T1_frozen_encoder", "T2_unfreeze_last_block",
                             "T3_finetune_all", "T4_ssl_finetune_all",
                             "N1_shifted_finetune_all",
                             "N2_shifted_frozen_encoder")) -> None:
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for arm in arms:
            part = curve[curve.arm == arm].sort_values("budget")
            ax.plot(part.budget, part.pr_auc_mean, marker="o", ms=4,
                    color=COLORS.get(arm, "grey"), label=LABELS.get(arm, arm),
                    lw=2.0 if arm != "S0_scratch" else 2.4,
                    ls="--" if arm == "S0_scratch" else "-")
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 400, 800, 1600])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("parameter updates (batch 64, fold 2)")
        ax.set_ylabel("validation PR-AUC at that budget")
        ax.set_title("What the pretrained encoder is worth per update")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_domain_shift(report: dict, path) -> None:
    rows = report["rows"]
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
        for ax, row in zip(axes, rows):
            top = row["largest_standardised_mean_differences"][::-1]
            names = [t["feature"] for t in top]
            values = [t["smd"] for t in top]
            ax.barh(names, values, color=COLORS["T1_frozen_encoder"] if row["domain"] == "source"
                    else COLORS["N1_shifted_finetune_all"], alpha=0.85)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title(f"{row['domain']} vs target\n"
                         f"domain AUC {row['domain_classifier_auc']:.2f}, "
                         f"coef cosine {row['coef_cosine_vs_target']:+.2f}")
            ax.set_xlabel("standardised mean difference")
            ax.tick_params(axis="y", labelsize=7)
        fig.suptitle("Covariate shift is visible; concept shift is not", y=1.02)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_frozen_layers(table: dict, path, fold: int = 2) -> None:
    arms = ("T1_frozen_encoder", "T2_unfreeze_last_block", "T3_finetune_all")
    keys = ["W1", "b1", "W2", "b2", "W3", "b3"]
    x = np.arange(len(keys))
    width = 0.26
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        for i, arm in enumerate(arms):
            changes = table[arm]["folds"][fold]["weight_change_rms"]
            values = [max(changes.get(k, 0.0), 1e-9) for k in keys]
            ax.bar(x + (i - 1) * width, values, width, label=LABELS.get(arm, arm),
                   color=COLORS[arm], alpha=0.9)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(keys)
        ax.set_ylabel("RMS change from initial value (log)")
        ax.set_title("Frozen means zero: weight movement by parameter (fold 2, seed 42)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_pretraining(histories: dict, path) -> None:
    sup = histories["supervised"]
    masked = histories["masked"]
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
        axes[0].plot(sup["epoch"], sup["train_loss"], label="train BCE")
        axes[0].plot(sup["epoch"], sup["val_loss"], label="source val BCE")
        axes[0].set_title("Supervised pretraining (source labels)")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("loss")
        axes[0].legend(frameon=False)

        axes[1].plot(masked["epoch"], masked["val_hidden"], label="source val, hidden cells",
                     lw=2.2)
        axes[1].plot(masked["epoch"], masked["train_hidden"], label="train, hidden cells",
                     lw=1.2, ls="--")
        axes[1].plot(masked["epoch"], masked["val_recon"], label="source val, full row",
                     lw=1.2, ls=":", color="grey")
        axes[1].set_title("Masked reconstruction (no labels)")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("reconstruction MSE")
        axes[1].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
