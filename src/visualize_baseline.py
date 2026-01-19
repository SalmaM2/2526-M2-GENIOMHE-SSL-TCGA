# src/visualize.py
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Baseline plots
# --------------------------------------------------
def plot_baseline_performance(
    csv_path=None,
    out_dir=None,
    show=True,
    save=True,
):
    """
    Plot baseline performance curves (Accuracy + Macro F1)
    WITHOUT std shading.
    """

    ROOT = _project_root()

    csv_path = Path(csv_path) if csv_path else ROOT / "data" / "results" / "baseline" / "baseline_results.csv"
    out_dir = Path(out_dir) if out_dir else ROOT / "data" / "results" / "baseline"
    _ensure_dir(out_dir)

    df = pd.read_csv(csv_path).sort_values("proportion")

    # --- Accuracy ---
    plt.figure()
    plt.plot(df["proportion"], df["mean_acc"], marker="o")
    plt.title("Baseline MLP - Accuracy vs Training Proportion")
    plt.xlabel("Training proportion (from fine-tune set)")
    plt.ylabel("Mean test accuracy")
    plt.grid(True)
    if save:
        plt.savefig(out_dir / "baseline_accuracy.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

    # --- Macro F1 ---
    plt.figure()
    plt.plot(df["proportion"], df["mean_f1_macro"], marker="o")
    plt.title("Baseline MLP - Macro F1 vs Training Proportion")
    plt.xlabel("Training proportion (from fine-tune set)")
    plt.ylabel("Mean test F1 (macro)")
    plt.grid(True)
    if save:
        plt.savefig(out_dir / "baseline_f1_macro.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


# --------------------------------------------------
# Baseline vs SSL (Accuracy only)
# --------------------------------------------------
def plot_baseline_vs_ssl(
    baseline_csv=None,
    frozen_csv=None,
    unfrozen_csv=None,
    out_dir=None,
    show=True,
    save=True,
):
    """
    Plot baseline vs SSL (frozen & unfrozen) — Accuracy only.
    """

    ROOT = _project_root()

    baseline_csv = Path(baseline_csv) if baseline_csv else ROOT / "data" / "results" / "baseline" / "baseline_results.csv"
    frozen_csv = Path(frozen_csv) if frozen_csv else ROOT / "data" / "results" / "ssl_finetune_expB" / "freeze" / "finetune_results.csv"
    unfrozen_csv = Path(unfrozen_csv) if unfrozen_csv else ROOT / "data" / "results" / "ssl_finetune_expB" / "unfreeze" / "finetune_results.csv"

    out_dir = Path(out_dir) if out_dir else ROOT / "data" / "results" / "figures"
    _ensure_dir(out_dir)

    base = pd.read_csv(baseline_csv).sort_values("proportion")
    frz = pd.read_csv(frozen_csv).sort_values("proportion")
    unfrz = pd.read_csv(unfrozen_csv).sort_values("proportion")

    plt.figure(figsize=(8, 6))
    plt.plot(base["proportion"], base["mean_acc"], marker="o", label="Baseline MLP")
    plt.plot(frz["proportion"], frz["acc_mean"], marker="o", label="SSL Frozen Encoder")
    plt.plot(unfrz["proportion"], unfrz["acc_mean"], marker="o", label="SSL Unfrozen Encoder")

    plt.title("Baseline vs SSL Fine-tuning (Accuracy)")
    plt.xlabel("Training proportion (fine-tuning set)")
    plt.ylabel("Mean test accuracy")
    plt.legend()
    plt.grid(True)

    if save:
        plt.savefig(out_dir / "baseline_vs_ssl_accuracy.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


# --------------------------------------------------
# CLI
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Visualization utilities")
    parser.add_argument("--mode", required=True, choices=["baseline", "compare"])
    parser.add_argument("--baseline-csv", type=Path)
    parser.add_argument("--frozen-csv", type=Path)
    parser.add_argument("--unfrozen-csv", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    show = not args.no_show

    if args.mode == "baseline":
        plot_baseline_performance(
            csv_path=args.baseline_csv,
            out_dir=args.out_dir,
            show=show,
        )

    elif args.mode == "compare":
        plot_baseline_vs_ssl(
            baseline_csv=args.baseline_csv,
            frozen_csv=args.frozen_csv,
            unfrozen_csv=args.unfrozen_csv,
            out_dir=args.out_dir,
            show=show,
        )


if __name__ == "__main__":
    main()
