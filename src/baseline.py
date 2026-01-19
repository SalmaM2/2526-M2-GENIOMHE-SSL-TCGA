# src/baseline.py
"""
Baseline model for the TCGA SSL project.

This script trains a standard MLP classifier on fractions of the
fine-tuning dataset and evaluates performance on the held-out test set.

Purpose:
- Provide a supervised baseline
- Serve as a comparison point for SSL experiments
"""

from __future__ import annotations

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score


# ---------------------------------------------------------------------
# Reproducibility utilities
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Ensures deterministic:
    - NumPy operations
    - Python random
    - Torch CPU / CUDA ops (best effort)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------
class MLP(nn.Module):
    """
    Simple MLP baseline:
    - 2 hidden layers
    - ReLU activations
    - Dropout regularization
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden1: int = 1024,
        hidden2: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _build_Xy(df: pd.DataFrame, label_col: str):
    """
    Build numeric feature matrix X and integer labels y from dataframe.

    Notes:
    - Non-numeric columns (caseID, cancer_type, etc.) are dropped
    - Features are assumed to be already scaled
    """
    if label_col not in df.columns:
        raise ValueError(
            f"Label column '{label_col}' not found. "
            f"Columns: {list(df.columns)[:20]}"
        )

    # Drop metadata and label columns
    X_df = df.drop(columns=["caseID", "cancer_type", label_col], errors="ignore")

    # Keep numeric columns only
    X_df = X_df.select_dtypes(include=[np.number])

    X = X_df.to_numpy(dtype=np.float32)

    y_raw = df[label_col].to_numpy()
    if np.issubdtype(y_raw.dtype, np.number):
        y = y_raw.astype(np.int64)
    else:
        y, _ = pd.factorize(y_raw)
        y = y.astype(np.int64)

    return X, y


def _train_and_evaluate(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    epochs: int,
    lr: float,
    batch_size: int,
    dropout: float,
    hidden1: int,
    hidden2: int,
):
    """
    Train a single MLP and evaluate on the test set.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MLP(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
        hidden1=hidden1,
        hidden2=hidden2,
        dropout=dropout,
    ).to(device)

    loader = DataLoader(
        TensorDataset(X_train.to(device), y_train.to(device)),
        batch_size=batch_size,
        shuffle=True,
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test.to(device)).argmax(dim=1).cpu().numpy()

    y_true = y_test.cpu().numpy()

    acc = accuracy_score(y_true, preds)
    f1m = f1_score(y_true, preds, average="macro")

    return acc, f1m, model


# ---------------------------------------------------------------------
# Main baseline logic
# ---------------------------------------------------------------------
def run_baseline(
    finetune_path: str | Path,
    test_path: str | Path,
    out_dir: str | Path,
    label_col: str = "y",
    proportions: list[float] | None = None,
    repeats: int = 3,
    epochs: int = 30,
    lr: float = 5e-4,
    batch_size: int = 64,
    dropout: float = 0.3,
    hidden1: int = 1024,
    hidden2: int = 512,
    random_state: int = 42,
) -> dict:
    """
    Train baseline MLP on fractions of the fine-tuning set
    and evaluate on the test set.
    """

    set_seed(random_state)

    finetune_path = Path(finetune_path)
    test_path = Path(test_path)
    out_dir = Path(out_dir)

    _ensure_dir(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    _ensure_dir(ckpt_dir)

    if proportions is None:
        proportions = np.linspace(0.1, 1.0, 10)

    # Load data
    finetune_df = pd.read_parquet(finetune_path)
    test_df = pd.read_parquet(test_path)

    X_ft_np, y_ft_np = _build_Xy(finetune_df, label_col)
    X_test_np, y_test_np = _build_Xy(test_df, label_col)

    X_ft = torch.tensor(X_ft_np)
    y_ft = torch.tensor(y_ft_np)
    X_test = torch.tensor(X_test_np)
    y_test = torch.tensor(y_test_np)

    num_classes = int(len(np.unique(y_ft_np)))

    results = []
    best_acc = -1.0
    best_ckpt = None

    for p in proportions:
        p = float(p)
        accs, f1s = [], []

        if p >= 1.0:
            splits = [(np.arange(len(X_ft)), None)] * repeats
        else:
            splitter = StratifiedShuffleSplit(
                n_splits=repeats,
                train_size=p,
                random_state=random_state + int(p * 1000),
            )
            splits = splitter.split(X_ft_np, y_ft_np)

        for r, (idx_train, _) in enumerate(splits, start=1):
            acc, f1m, model = _train_and_evaluate(
                X_ft[idx_train],
                y_ft[idx_train],
                X_test,
                y_test,
                num_classes,
                epochs,
                lr,
                batch_size,
                dropout,
                hidden1,
                hidden2,
            )

            accs.append(acc)
            f1s.append(f1m)

            ckpt = ckpt_dir / f"baseline_prop_{int(p*100):02d}_run{r}.pth"
            torch.save(model.state_dict(), ckpt)

            if acc > best_acc:
                best_acc = acc
                best_ckpt = str(ckpt)

        results.append({
            "proportion": p,
            "repeats": repeats,
            "mean_acc": float(np.mean(accs)),
            "std_acc": float(np.std(accs)),
            "mean_f1_macro": float(np.mean(f1s)),
            "std_f1_macro": float(np.std(f1s)),
        })

        print(
            f"Prop {p:.1f} | "
            f"Acc = {results[-1]['mean_acc']:.4f} | "
            f"F1 = {results[-1]['mean_f1_macro']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values("proportion")
    csv_path = out_dir / "baseline_results.csv"
    results_df.to_csv(csv_path, index=False)

    return {
        "results_csv": str(csv_path),
        "best_ckpt": best_ckpt,
        "best_acc": float(best_acc),
        "out_dir": str(out_dir),
    }


# ---------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Baseline MLP training for TCGA SSL project"
    )

    parser.add_argument("--finetune", required=True, help="finetune.parquet path")
    parser.add_argument("--test", required=True, help="test.parquet path")
    parser.add_argument("--out", required=True, help="Output directory")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden1", type=int, default=1024)
    parser.add_argument("--hidden2", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    result = run_baseline(
        finetune_path=args.finetune,
        test_path=args.test,
        out_dir=args.out,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        dropout=args.dropout,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        repeats=args.repeats,
        random_state=args.seed,
    )

    # Save CLI config for reproducibility
    config_path = Path(args.out) / "baseline_cli_config.json"
    config_path.write_text(
        json.dumps(vars(args), indent=2),
        encoding="utf-8",
    )

    print("[Baseline] Finished successfully")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()