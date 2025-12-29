from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_baseline_performance(
    csv_path=None,
    out_dir=None,
    show=True,
    save=True,
):
    """
    Plot baseline performance curves (Accuracy + Macro F1) from baseline_results.csv
    WITHOUT the shaded halo (std area).
    """

    # Resolve defaults relative to project root: .../src/visualize.py -> root is parent of src
    ROOT = Path(__file__).resolve().parents[1]

    if csv_path is None:
        csv_path = ROOT / "data" / "results" / "baseline" / "baseline_results.csv"
    else:
        csv_path = Path(csv_path)

    if out_dir is None:
        out_dir = ROOT / "data" / "results" / "baseline"
    else:
        out_dir = Path(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path).sort_values("proportion")

    # --- Accuracy ---
    plt.figure()
    plt.plot(df["proportion"], df["mean_acc"], marker="o")
    plt.title("Baseline MLP - Accuracy vs Training Proportion")
    plt.xlabel("Training proportion (from finetune set)")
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
    plt.xlabel("Training proportion (from finetune set)")
    plt.ylabel("Mean test F1 (macro)")
    plt.grid(True)
    if save:
        plt.savefig(out_dir / "baseline_f1_macro.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()
def plot_baseline_vs_ssl(
    baseline_csv=None,
    frozen_csv=None,
    unfrozen_csv=None,
    out_dir=None,
    show=True,
    save=True,
):