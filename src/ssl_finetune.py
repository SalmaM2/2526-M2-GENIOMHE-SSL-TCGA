# src/ssl_finetune.py

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Utilities
# ============================================================
def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def build_Xy(df: pd.DataFrame, label_col: str):
    """
    Build X and y from mapped dataframe.
    Drops metadata columns and keeps all remaining features.
    """
    X_df = df.drop(columns=["caseID", "cancer_type", label_col], errors="ignore")
    X = X_df.to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=np.int64)
    return X, y


# ============================================================
# Classification head
# ============================================================
class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Fine-tuning (Experiment-aware, FIXED)
# ============================================================
def run_finetune(
    encoder: nn.Module,
    finetune_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
    experiment: str,                 # "expA" or "expB"
    proportions: list[float],
    repeats: int,
    epochs: int,
    batch_size: int,
    lr: float,
    head_hidden: int,
    dropout: float,
    freeze_encoder: bool,
    seed: int,
    out_root: str | Path = "data/results",
):
    """
    Fine-tune a pretrained SSL encoder for Experiment A or B.
    """

    assert experiment in {"expA", "expB"}, "experiment must be 'expA' or 'expB'"

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --------------------------------------------------------
    # Output structure
    # --------------------------------------------------------
    out_dir = Path(out_root) / f"ssl_finetune_{experiment}"
    mode = "freeze" if freeze_encoder else "unfreeze"
    out_dir = out_dir / mode
    _ensure_dir(out_dir)

    # --------------------------------------------------------
    # Prepare data
    # --------------------------------------------------------
    X_ft_np, y_ft_np = build_Xy(finetune_df, label_col)
    X_test_np, y_test_np = build_Xy(test_df, label_col)

    X_test = torch.tensor(X_test_np, dtype=torch.float32).to(device)
    y_test = torch.tensor(y_test_np, dtype=torch.long).to(device)

    num_classes = int(len(np.unique(y_ft_np)))

    encoder = encoder.to(device)
    encoder.eval()

    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False

    # --------------------------------------------------------
    # Infer encoder output dimension
    # --------------------------------------------------------
    with torch.no_grad():
        dummy = torch.zeros(1, X_ft_np.shape[1], device=device)
        encoder_dim = encoder(dummy).shape[1]

    results = []

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    for p in proportions:
        accs, f1s = [], []

     
        if p < 1.0:
            splitter = StratifiedShuffleSplit(
                n_splits=repeats,
                train_size=p,
                random_state=seed,
            )
            splits = splitter.split(X_ft_np, y_ft_np)
        else:
            # p == 1.0 → use FULL finetune set (old behavior)
            splits = [(np.arange(len(X_ft_np)), None)]

        for idx_train, _ in splits:
            X_sub = torch.tensor(X_ft_np[idx_train], dtype=torch.float32).to(device)
            y_sub = torch.tensor(y_ft_np[idx_train], dtype=torch.long).to(device)

            head = ClassifierHead(
                in_dim=encoder_dim,
                hidden=head_hidden,
                num_classes=num_classes,
                dropout=dropout,
            ).to(device)

            optimizer = optim.Adam(
                list(head.parameters()) +
                ([] if freeze_encoder else list(encoder.parameters())),
                lr=lr,
            )
            loss_fn = nn.CrossEntropyLoss()

            loader = DataLoader(
                TensorDataset(X_sub, y_sub),
                batch_size=batch_size,
                shuffle=True,
            )

            head.train()
            if not freeze_encoder:
                encoder.train()

            for _ in range(epochs):
                for xb, yb in loader:
                    optimizer.zero_grad()
                    with torch.set_grad_enabled(not freeze_encoder):
                        z = encoder(xb)
                    logits = head(z)
                    loss = loss_fn(logits, yb)
                    loss.backward()
                    optimizer.step()

            encoder.eval()
            head.eval()
            with torch.no_grad():
                z_test = encoder(X_test)
                preds = head(z_test).argmax(dim=1).cpu().numpy()

            accs.append(accuracy_score(y_test.cpu().numpy(), preds))
            f1s.append(f1_score(y_test.cpu().numpy(), preds, average="macro"))

        results.append({
            "proportion": p,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "f1_macro_mean": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s)),
        })

        print(
            f"[Fine-tune {experiment} | {mode}] "
            f"p={p:.1f} | acc={np.mean(accs):.4f} | f1={np.mean(f1s):.4f}"
        )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values("proportion")
    results_df.to_csv(out_dir / "finetune_results.csv", index=False)

    config = {
        "experiment": experiment,
        "freeze_encoder": freeze_encoder,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "head_hidden": head_hidden,
        "dropout": dropout,
        "seed": seed,
    }

    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    return {
        "out_dir": str(out_dir),
        "results_csv": str(out_dir / "finetune_results.csv"),
    }
