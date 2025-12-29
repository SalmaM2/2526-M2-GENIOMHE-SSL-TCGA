# src/baseline.py

import os
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score


# -------------------------
# Model: 2 hidden layers + dropout only
# -------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden1: int = 1024, hidden2: int = 512, dropout: float = 0.3):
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

    def forward(self, x):
        return self.net(x)


# -------------------------
# Helpers
# -------------------------
def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _build_Xy(df: pd.DataFrame, label_col: str):
    """
    Build numeric X and integer y from a dataframe.
    Fixes your error by removing non-numeric columns (e.g., caseID).
    """
    if label_col not in df.columns:
        raise ValueError(f"label_col='{label_col}' not found in df columns: {list(df.columns)[:20]} ...")

    # Drop meta columns + label column
    X_df = df.drop(columns=["caseID", "cancer_type", label_col], errors="ignore")

    # Keep ONLY numeric columns (prevents numpy.object_ -> torch error)
    X_df = X_df.select_dtypes(include=[np.number])

    # Convert to float32 explicitly
    X = X_df.to_numpy(dtype=np.float32)

    # Ensure labels are integer-coded
    y_raw = df[label_col].to_numpy()
    if np.issubdtype(y_raw.dtype, np.number):
        y = y_raw.astype(np.int64)
    else:
        # Safety: if somehow y is not numeric
        y, _ = pd.factorize(y_raw)
        y = y.astype(np.int64)

    return X, y


def _single_run_train_eval(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    epochs: int = 30,
    lr: float = 5e-4,
    batch_size: int = 64,
    dropout: float = 0.3,
    hidden1: int = 1024,
    hidden2: int = 512,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MLP(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
        hidden1=hidden1,
        hidden2=hidden2,
        dropout=dropout,
    ).to(device)

    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(X_test).argmax(dim=1).cpu().numpy()

    y_true = y_test.cpu().numpy()
    acc = accuracy_score(y_true, pred)
    f1m = f1_score(y_true, pred, average="macro")

    return acc, f1m, model


# -------------------------
# Main entry point
# -------------------------
def run_baseline(
    finetune_path,
    test_path,
    label_col="y",
    proportions=None,
    repeats=3,
    epochs=30,
    lr=5e-4,
    batch_size=64,
    dropout=0.3,
    hidden1=1024,
    hidden2=512,
    random_state=42,
    out_dir="data/results/baseline",
):
    """
    Train baseline MLP on fractions of FINETUNE set, evaluate on TEST set.
    Saves baseline_results.csv and checkpoints.
    """
    finetune_path = Path(finetune_path)
    test_path = Path(test_path)
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    _ensure_dir(ckpt_dir)

    if proportions is None:
        proportions = np.linspace(0.1, 1.0, 10)

    # Load
    finetune_df = pd.read_parquet(finetune_path)
    test_df = pd.read_parquet(test_path)

    # Build X,y (numeric only)
    X_finetune_np, y_finetune_np = _build_Xy(finetune_df, label_col=label_col)
    X_test_np, y_test_np = _build_Xy(test_df, label_col=label_col)

    # Torch tensors
    X_finetune = torch.tensor(X_finetune_np, dtype=torch.float32)
    y_finetune = torch.tensor(y_finetune_np, dtype=torch.long)
    X_test = torch.tensor(X_test_np, dtype=torch.float32)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    num_classes = int(len(np.unique(y_finetune_np)))

    results = []
    best_acc = -1.0
    best_ckpt = None

    for p in proportions:
        p = float(p)
        run_accs, run_f1s = [], []

        if p >= 1.0:
            # Full finetune set
            for r in range(repeats):
                acc, f1m, model = _single_run_train_eval(
                    X_finetune, y_finetune, X_test, y_test,
                    num_classes=num_classes,
                    epochs=epochs, lr=lr, batch_size=batch_size,
                    dropout=dropout, hidden1=hidden1, hidden2=hidden2,
                )
                run_accs.append(acc)
                run_f1s.append(f1m)

                ckpt = ckpt_dir / f"baseline_prop_100_run{r+1}.pth"
                torch.save(model.state_dict(), ckpt)

                if acc > best_acc:
                    best_acc = acc
                    best_ckpt = str(ckpt)

        else:
            splitter = StratifiedShuffleSplit(
                n_splits=repeats,
                train_size=p,
                random_state=random_state + int(p * 1000),
            )

            X_np = X_finetune_np
            y_np = y_finetune_np

            for r, (idx_train, _) in enumerate(splitter.split(X_np, y_np), start=1):
                X_sub = X_finetune[idx_train]
                y_sub = y_finetune[idx_train]

                acc, f1m, model = _single_run_train_eval(
                    X_sub, y_sub, X_test, y_test,
                    num_classes=num_classes,
                    epochs=epochs, lr=lr, batch_size=batch_size,
                    dropout=dropout, hidden1=hidden1, hidden2=hidden2,
                )
                run_accs.append(acc)
                run_f1s.append(f1m)

                ckpt = ckpt_dir / f"baseline_prop_{int(p*100):02d}_run{r}.pth"
                torch.save(model.state_dict(), ckpt)

                if acc > best_acc:
                    best_acc = acc
                    best_ckpt = str(ckpt)

        row = {
            "proportion": p,
            "repeats": repeats,
            "mean_acc": float(np.mean(run_accs)),
            "std_acc": float(np.std(run_accs)),
            "mean_f1_macro": float(np.mean(run_f1s)),
            "std_f1_macro": float(np.std(run_f1s)),
        }
        results.append(row)

        print(f"Prop {p:.1f} -> Mean Acc = {row['mean_acc']:.4f} | Mean F1(macro) = {row['mean_f1_macro']:.4f}")

    results_df = pd.DataFrame(results).sort_values("proportion")
    csv_path = out_dir / "baseline_results.csv"
    results_df.to_csv(csv_path, index=False)

    return {
        "results_csv": str(csv_path),
        "best_ckpt": best_ckpt,
        "best_acc": float(best_acc),
        "out_dir": str(out_dir),
    }
