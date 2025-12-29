# src/ssl_finetune.py

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

try:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedShuffleSplit
except Exception as e:
    raise ImportError(
        "scikit-learn is required for ssl_finetune.py. "
        "Install with: pip install scikit-learn"
    ) from e


def _set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def df_to_xy_tensor(df: pd.DataFrame, label_col: str = "y", drop_cols=("caseID", "cancer_type")):
    """
    Converts a mapped dataframe to tensors:
      X: float32 (all numeric features)
      y: long (class indices)
    We keep label_col, drop drop_cols if present.
    """
    df = df.copy()

    # y tensor
    if label_col not in df.columns:
        raise ValueError(f"label_col='{label_col}' not found in df columns.")

    y = df[label_col]
    if y.dtype == object:
        # if user accidentally uses 'cancer_type', factorize
        y, _ = pd.factorize(y)
    y = torch.tensor(y.values, dtype=torch.long)

    # X tensor
    Xdf = df.drop(columns=[label_col], errors="ignore")
    Xdf = Xdf.drop(columns=list(drop_cols), errors="ignore")
    Xdf = Xdf.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = torch.tensor(Xdf.values, dtype=torch.float32)

    return X, y


class SSLClassifier(nn.Module):
    """
    Encoder + small MLP head (baseline-like).
    """
    def __init__(self, encoder: nn.Module, latent_dim: int, num_classes: int,
                 head_hidden: int = 256, dropout: float = 0.3, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x):
        if self.freeze_encoder:
            with torch.no_grad():
                z = self.encoder(x)
        else:
            z = self.encoder(x)
        return self.classifier(z)


def _train_one_model(
    encoder: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    head_hidden: int = 256,
    dropout: float = 0.3,
    freeze_encoder: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = encoder.to(device)
    if freeze_encoder:
        encoder.eval()
    else:
        encoder.train()

    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test  = X_test.to(device)
    y_test  = y_test.to(device)

    # detect latent dim
    with torch.no_grad():
        latent_dim = encoder(X_train[:1]).shape[1]

    model = SSLClassifier(
        encoder=encoder,
        latent_dim=latent_dim,
        num_classes=num_classes,
        head_hidden=head_hidden,
        dropout=dropout,
        freeze_encoder=freeze_encoder,
    ).to(device)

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

    # eval
    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).detach().cpu().numpy()
        true  = y_test.detach().cpu().numpy()

    acc = accuracy_score(true, preds)
    f1m = f1_score(true, preds, average="macro")
    return acc, f1m, model


def run_finetune(
    encoder: nn.Module,
    finetune_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str = "y",
    proportions=None,
    runs: int = 5,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    head_hidden: int = 256,
    dropout: float = 0.3,
    freeze_encoder: bool = True,
    out_dir: str | Path = "data/results/ssl_finetune",
    seed: int = 42,
    print_every: int = 1,
):
    """
    Proportions experiment:
      - For each proportion p in [0.1..1.0], do 'runs' stratified subsamples from finetune_df (train set)
      - Train on subsample, evaluate on test_df (fixed)
      - Report mean Accuracy (primary) + mean Macro-F1 (secondary)
      - Save checkpoints and best model (selected by Accuracy, tie-break by F1)
    """
    _set_seed(seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_ft, y_ft = df_to_xy_tensor(finetune_df, label_col=label_col)
    X_te, y_te = df_to_xy_tensor(test_df, label_col=label_col)

    # sanity: classes
    num_classes = int(torch.unique(y_ft).numel())

    mode = "frozen" if freeze_encoder else "unfrozen"

    if proportions is None:
        proportions = np.linspace(0.1, 1.0, 10)

    X_np = X_ft.numpy()
    y_np = y_ft.numpy()

    results = {}
    best_acc = -1.0
    best_f1 = -1.0
    best_state = None
    best_info = None

    for p in proportions:
        p = float(p)
        acc_list = []
        f1_list = []

        if p == 1.0:
            # Train multiple runs on full set (different shuffles)
            for run_id in range(1, runs + 1):
                acc, f1m, model = _train_one_model(
                    encoder, X_ft, y_ft, X_te, y_te,
                    num_classes=num_classes,
                    epochs=epochs, batch_size=batch_size, lr=lr,
                    head_hidden=head_hidden, dropout=dropout,
                    freeze_encoder=freeze_encoder,
                )
                acc_list.append(acc)
                f1_list.append(f1m)

                ckpt = out_dir / f"ssl_prop_{int(p*100)}_run{run_id}_{mode}.pth"
                torch.save(model.state_dict(), ckpt)

                # BEST model selection: Accuracy primary, F1 tie-break
                if (acc > best_acc) or (acc == best_acc and f1m > best_f1):
                    best_acc, best_f1 = acc, f1m
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    best_info = {"proportion": p, "run": run_id, "mode": mode, "acc": acc, "f1_macro": f1m}

        else:
            splitter = StratifiedShuffleSplit(n_splits=runs, train_size=p, random_state=seed)

            for run_id, (idx, _) in enumerate(splitter.split(X_np, y_np), start=1):
                X_sub = X_ft[idx]
                y_sub = y_ft[idx]

                acc, f1m, model = _train_one_model(
                    encoder, X_sub, y_sub, X_te, y_te,
                    num_classes=num_classes,
                    epochs=epochs, batch_size=batch_size, lr=lr,
                    head_hidden=head_hidden, dropout=dropout,
                    freeze_encoder=freeze_encoder,
                )
                acc_list.append(acc)
                f1_list.append(f1m)

                ckpt = out_dir / f"ssl_prop_{int(p*100)}_run{run_id}_{mode}.pth"
                torch.save(model.state_dict(), ckpt)

                if (acc > best_acc) or (acc == best_acc and f1m > best_f1):
                    best_acc, best_f1 = acc, f1m
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    best_info = {"proportion": p, "run": run_id, "mode": mode, "acc": acc, "f1_macro": f1m}

        results[p] = {"acc": acc_list, "f1_macro": f1_list}

        if print_every and (int(round(p * 10)) % print_every == 0):
            print(f"Prop {p:.1f} → Mean Acc = {np.mean(acc_list):.4f} | Mean F1(macro) = {np.mean(f1_list):.4f}")

    # Save best model
    best_path = out_dir / f"best_model_{mode}.pth"
    torch.save(best_state, best_path)

    meta = {
        "mode": mode,
        "label_col": label_col,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "head_hidden": head_hidden,
        "dropout": dropout,
        "seed": seed,
        "best": best_info,
    }
    with open(out_dir / f"best_model_{mode}.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Save CSV summary (no plots here)
    rows = []
    for p, d in results.items():
        row = {
            "proportion": p,
            "acc_mean": float(np.mean(d["acc"])),
            "acc_std": float(np.std(d["acc"])),
            "f1_macro_mean": float(np.mean(d["f1_macro"])),
            "f1_macro_std": float(np.std(d["f1_macro"])),
        }
        for i, v in enumerate(d["acc"], start=1):
            row[f"acc_run{i}"] = float(v)
        for i, v in enumerate(d["f1_macro"], start=1):
            row[f"f1_macro_run{i}"] = float(v)
        rows.append(row)

    df_out = pd.DataFrame(rows).sort_values("proportion")
    csv_path = out_dir / f"ssl_finetune_{mode}.csv"
    df_out.to_csv(csv_path, index=False)

    print(f"[best model saved] {best_path.name} | acc={best_acc:.4f} f1={best_f1:.4f}")
    print(f"[saved csv] {csv_path}")
    return {"best_model_path": str(best_path), "best": best_info, "csv": str(csv_path)}
