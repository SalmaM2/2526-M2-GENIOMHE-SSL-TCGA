from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def _root() -> Path:
    # .../src/visualize.py -> project root is parent of src
    return Path(__file__).resolve().parents[1]


def _pick_col(df: pd.DataFrame, candidates: list[str], df_name: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"[visualize.py] None of {candidates} found in {df_name}. "
        f"Available columns: {list(df.columns)}"
    )


def plot_baseline_vs_ssl_accuracy(
    baseline_csv=None,
    frozen_csv=None,
    unfrozen_csv=None,
    out_path=None,
    show=True,
    save=True,
):
    """
    One plot: Baseline vs SSL-Frozen vs SSL-Unfrozen (Accuracy), Nhi-style.
    Handles your real CSV schemas:
      - baseline: mean_acc
      - ssl: acc_mean
    """
    ROOT = _root()

    baseline_csv = Path(baseline_csv) if baseline_csv else ROOT / "data" / "results" / "baseline" / "baseline_results.csv"
    frozen_csv   = Path(frozen_csv)   if frozen_csv   else ROOT / "data" / "results" / "ssl_finetune" / "ssl_finetune_frozen.csv"
    unfrozen_csv = Path(unfrozen_csv) if unfrozen_csv else ROOT / "data" / "results" / "ssl_finetune" / "ssl_finetune_unfrozen.csv"

    base = pd.read_csv(baseline_csv).sort_values("proportion")
    frz  = pd.read_csv(frozen_csv).sort_values("proportion")
    unf  = pd.read_csv(unfrozen_csv).sort_values("proportion")

    base_acc = _pick_col(base, ["mean_acc", "acc_mean"], "baseline")
    frz_acc  = _pick_col(frz,  ["acc_mean", "mean_acc"], "ssl_frozen")
    unf_acc  = _pick_col(unf,  ["acc_mean", "mean_acc"], "ssl_unfrozen")

    plt.figure()
    plt.plot(base["proportion"], base[base_acc], marker="o", label="Baseline MLP")
    plt.plot(frz["proportion"],  frz[frz_acc],   marker="s", label="SSL Frozen Encoder")
    plt.plot(unf["proportion"],  unf[unf_acc],   marker="^", label="SSL Unfrozen Encoder")
    plt.xlabel("Training proportion")
    plt.ylabel("Mean test accuracy")
    plt.title("Baseline vs SSL Fine-tuning Performance (Accuracy)")
    plt.legend()
    plt.tight_layout()

    if out_path is None:
        out_dir = ROOT / "data" / "results" / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "baseline_vs_ssl_accuracy.png"
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    if save:
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"[Visualize] Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_baseline_vs_ssl_f1(
    baseline_csv=None,
    frozen_csv=None,
    unfrozen_csv=None,
    out_path=None,
    show=True,
    save=True,
):
    """
    Second plot: Baseline vs SSL-Frozen vs SSL-Unfrozen (Macro F1).
    Handles:
      - baseline: mean_f1_macro
      - ssl: f1_macro_mean
    """
    ROOT = _root()

    baseline_csv = Path(baseline_csv) if baseline_csv else ROOT / "data" / "results" / "baseline" / "baseline_results.csv"
    frozen_csv   = Path(frozen_csv)   if frozen_csv   else ROOT / "data" / "results" / "ssl_finetune" / "ssl_finetune_frozen.csv"
    unfrozen_csv = Path(unfrozen_csv) if unfrozen_csv else ROOT / "data" / "results" / "ssl_finetune" / "ssl_finetune_unfrozen.csv"

    base = pd.read_csv(baseline_csv).sort_values("proportion")
    frz  = pd.read_csv(frozen_csv).sort_values("proportion")
    unf  = pd.read_csv(unfrozen_csv).sort_values("proportion")

    base_f1 = _pick_col(base, ["mean_f1_macro", "f1_macro_mean"], "baseline")
    frz_f1  = _pick_col(frz,  ["f1_macro_mean", "mean_f1_macro"], "ssl_frozen")
    unf_f1  = _pick_col(unf,  ["f1_macro_mean", "mean_f1_macro"], "ssl_unfrozen")

    plt.figure()
    plt.plot(base["proportion"], base[base_f1], marker="o", label="Baseline MLP")
    plt.plot(frz["proportion"],  frz[frz_f1],   marker="s", label="SSL Frozen Encoder")
    plt.plot(unf["proportion"],  unf[unf_f1],   marker="^", label="SSL Unfrozen Encoder")
    plt.xlabel("Training proportion")
    plt.ylabel("Mean test F1 (macro)")
    plt.title("Baseline vs SSL Fine-tuning Performance (Macro F1)")
    plt.legend()
    plt.tight_layout()

    if out_path is None:
        out_dir = ROOT / "data" / "results" / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "baseline_vs_ssl_f1_macro.png"
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    if save:
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"[Visualize] Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    plot_baseline_vs_ssl_accuracy(show=True, save=True)
    plot_baseline_vs_ssl_f1(show=True, save=True)