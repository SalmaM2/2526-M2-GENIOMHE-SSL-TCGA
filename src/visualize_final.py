# src/visualize_final.py

from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Helpers
# ============================================================
def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _pick_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    """
    Pick the first existing column from candidates.
    Raises a clear error if none found.
    """
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not find {label} column. Tried: {candidates}. "
        f"Found columns: {list(df.columns)}"
    )


# ============================================================
# Core plotting logic
# ============================================================
def plot_accuracy_only(
    baseline_csv: str | Path | None,
    ssl_csvs: dict[str, str | Path],
    out_path: str | Path,
    title: str,
):
    """
    Plot accuracy curves only.
    Used for Experiment B.
    """
    plt.figure(figsize=(8, 6))

    # Baseline (optional)
    if baseline_csv is not None:
        base_df = pd.read_csv(baseline_csv)
        acc_col = _pick_col(base_df, ["mean_acc", "acc_mean"], "accuracy")
        plt.plot(
            base_df["proportion"],
            base_df[acc_col],
            marker="o",
            linestyle="--",
            label="Baseline",
        )

    # SSL curves
    for label, csv_path in ssl_csvs.items():
        df = pd.read_csv(csv_path)
        acc_col = _pick_col(df, ["mean_acc", "acc_mean"], "accuracy")
        plt.plot(
            df["proportion"],
            df[acc_col],
            marker="o",
            label=label,
        )

    plt.xlabel("Proportion of fine-tuning data")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"[Visualize] Saved: {out_path}")


def plot_accuracy_and_f1(
    baseline_csv: str | Path,
    frozen_csv: str | Path,
    unfrozen_csv: str | Path,
    out_dir: str | Path,
    prefix: str,
):
    """
    Plot Accuracy + F1-macro.
    Used for Experiment A.
    """
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    base_df = pd.read_csv(baseline_csv)
    fr_df = pd.read_csv(frozen_csv)
    un_df = pd.read_csv(unfrozen_csv)

    acc_base = _pick_col(base_df, ["mean_acc", "acc_mean"], "accuracy")
    f1_base  = _pick_col(base_df, ["mean_f1_macro", "f1_macro_mean"], "f1")

    acc_fr = _pick_col(fr_df, ["mean_acc", "acc_mean"], "accuracy")
    f1_fr  = _pick_col(fr_df, ["mean_f1_macro", "f1_macro_mean"], "f1")

    acc_un = _pick_col(un_df, ["mean_acc", "acc_mean"], "accuracy")
    f1_un  = _pick_col(un_df, ["mean_f1_macro", "f1_macro_mean"], "f1")

    # ---------------- Accuracy ----------------
    plt.figure(figsize=(8, 6))
    plt.plot(base_df["proportion"], base_df[acc_base], "--o", label="Baseline")
    plt.plot(fr_df["proportion"], fr_df[acc_fr], "-o", label="SSL Frozen")
    plt.plot(un_df["proportion"], un_df[acc_un], "-o", label="SSL Unfrozen")
    plt.xlabel("Proportion of fine-tuning data")
    plt.ylabel("Accuracy")
    plt.title("Baseline vs SSL Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    acc_path = out_dir / f"{prefix}_accuracy.png"
    plt.savefig(acc_path, dpi=300)
    plt.close()

    # ---------------- F1 ----------------
    plt.figure(figsize=(8, 6))
    plt.plot(base_df["proportion"], base_df[f1_base], "--o", label="Baseline")
    plt.plot(fr_df["proportion"], fr_df[f1_fr], "-o", label="SSL Frozen")
    plt.plot(un_df["proportion"], un_df[f1_un], "-o", label="SSL Unfrozen")
    plt.xlabel("Proportion of fine-tuning data")
    plt.ylabel("F1-macro")
    plt.title("Baseline vs SSL F1-macro")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    f1_path = out_dir / f"{prefix}_f1_macro.png"
    plt.savefig(f1_path, dpi=300)
    plt.close()

    print(f"[Visualize] Saved: {acc_path}")
    print(f"[Visualize] Saved: {f1_path}")
