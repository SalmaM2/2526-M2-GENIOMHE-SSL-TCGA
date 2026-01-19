# src/ssl_pretrain.py
"""
Self-Supervised Learning (SSL) pretraining for the TCGA project.

This script supports two experiments:
- Experiment A: Pathway prediction + MAE + contrastive loss
- Experiment B: Pathway prediction only (no regularization)

The encoder architecture is aligned with the supervised baseline MLP
to ensure fair downstream comparisons.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------
# Reproducibility utilities
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    This controls:
    - Python random
    - NumPy
    - PyTorch (CPU / CUDA, best effort)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------
def df_to_tensor(
    df: pd.DataFrame,
    drop_cols=("caseID", "cancer_type", "y"),
) -> torch.Tensor:
    """
    Convert a dataframe to a float32 tensor.

    - Drops metadata columns
    - Forces numeric values
    - NaNs are replaced with 0.0
    """
    Xdf = df.drop(columns=list(drop_cols), errors="ignore")
    Xdf = Xdf.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return torch.tensor(Xdf.values, dtype=torch.float32)


# ---------------------------------------------------------------------
# MAE masking
# ---------------------------------------------------------------------
def mask_genes(x: torch.Tensor, mask_ratio: float):
    """
    Randomly mask a fraction of genes (per sample).
    """
    B, G = x.shape
    num_mask = int(G * mask_ratio)

    mask = torch.zeros_like(x, dtype=torch.bool)
    x_masked = x.clone()

    for i in range(B):
        idx = torch.randperm(G, device=x.device)[:num_mask]
        mask[i, idx] = True
        x_masked[i, idx] = 0.0

    return x_masked, mask


# ---------------------------------------------------------------------
# Contrastive augmentation
# ---------------------------------------------------------------------
def augment_genes(
    x: torch.Tensor,
    noise_std: float = 0.1,
    dropout_ratio: float = 0.1,
):
    """
    Simple gene-level augmentation:
    - Gaussian noise
    - Random feature dropout
    """
    x_aug = x + torch.randn_like(x) * noise_std
    if dropout_ratio > 0:
        drop_mask = (torch.rand_like(x) < dropout_ratio).float()
        x_aug = x_aug * (1.0 - drop_mask)
    return x_aug


# ---------------------------------------------------------------------
# NT-Xent (SimCLR) loss
# ---------------------------------------------------------------------
def simclr_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)

    sim = (z @ z.T) / temperature
    sim = sim.masked_fill(
        torch.eye(2 * B, device=z.device).bool(), -1e9
    )

    labels = (torch.arange(2 * B, device=z.device) + B) % (2 * B)
    return F.cross_entropy(sim, labels)


# ---------------------------------------------------------------------
# SSL model definition
# ---------------------------------------------------------------------
class SSL_MLP(nn.Module):
    """
    SSL model with:
    - Encoder aligned with baseline MLP (2 hidden layers)
    - Pathway prediction head
    - MAE reconstruction head
    - Contrastive projection head
    """

    def __init__(
        self,
        input_dim: int,
        pathway_dim: int,
        hidden1: int = 1024,
        hidden2: int = 512,
        proj_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden2)

        self.head_pathway = nn.Sequential(
            nn.Linear(hidden2, 256),
            nn.ReLU(),
            nn.Linear(256, pathway_dim),
        )

        self.head_mae = nn.Sequential(
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, input_dim),
        )

        self.head_proj = nn.Sequential(
            nn.Linear(hidden2, 256),
            nn.ReLU(),
            nn.Linear(256, proj_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.encoder(x))


# ---------------------------------------------------------------------
# Pretraining loop
# ---------------------------------------------------------------------
def run_pretrain(
    X_mapped_df: pd.DataFrame,
    X_pathways_df: pd.DataFrame,
    experiment: str,
    save_root: str | Path,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    mask_ratio: float = 0.4,
    temperature: float = 0.5,
    dropout: float = 0.3,
    hidden1: int = 1024,
    hidden2: int = 512,
    proj_dim: int = 128,
    seed: int = 42,
):
    """
    Run SSL pretraining for Experiment A or B.
    """

    set_seed(seed)

    experiment = experiment.upper()
    if experiment not in {"A", "B"}:
        raise ValueError("experiment must be 'A' or 'B'")

    # Loss weights
    if experiment == "A":
        alpha, beta, gamma = 1.0, 0.3, 0.1
    else:
        alpha, beta, gamma = 1.0, 0.0, 0.0

    save_dir = Path(save_root) / f"exp{experiment}"
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_maps = df_to_tensor(X_mapped_df).to(device)
    X_paths = df_to_tensor(X_pathways_df, drop_cols=()).to(device)

    input_dim = X_maps.shape[1]
    pathway_dim = X_paths.shape[1]

    model = SSL_MLP(
        input_dim=input_dim,
        pathway_dim=pathway_dim,
        hidden1=hidden1,
        hidden2=hidden2,
        proj_dim=proj_dim,
        dropout=dropout,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(X_maps, X_paths),
        batch_size=batch_size,
        shuffle=True,
    )

    print(f"[SSL] Experiment {experiment} | device={device}")
    model.train()

    for epoch in range(epochs):
        last_loss = None

        for xb, pb in loader:
            xb = xb.to(device)
            pb = pb.to(device)

            xb_masked, mask_mae = mask_genes(xb, mask_ratio)

            z_raw = model.encode(xb)
            pred_path = model.head_pathway(z_raw)

            z_masked = model.encode(xb_masked)
            recon = model.head_mae(z_masked)

            loss_path = mse(pred_path, pb)

            if beta > 0:
                diff = (recon - xb) ** 2
                loss_mae = diff[mask_mae].mean()
            else:
                loss_mae = torch.tensor(0.0, device=device)

            if gamma > 0:
                aug1 = augment_genes(xb)
                aug2 = augment_genes(xb)
                proj1 = model.head_proj(model.encode(aug1))
                proj2 = model.head_proj(model.encode(aug2))
                loss_ctr = simclr_loss(proj1, proj2, temperature)
            else:
                loss_ctr = torch.tensor(0.0, device=device)

            loss = alpha * loss_path + beta * loss_mae + gamma * loss_ctr

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            last_loss = loss.item()

        if (epoch + 1) % 10 == 0 or (epoch + 1) == epochs:
            print(
                f"[SSL][Exp {experiment}] Epoch {epoch+1}/{epochs} | loss={last_loss:.4f}"
            )

    torch.save(model.state_dict(), save_dir / "ssl_model.pth")

    config = {
        "experiment": experiment,
        "input_dim": int(input_dim),
        "pathway_dim": int(pathway_dim),
        "hidden1": hidden1,
        "hidden2": hidden2,
        "proj_dim": proj_dim,
        "dropout": dropout,
        "mask_ratio": mask_ratio,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "temperature": temperature,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
    }

    (save_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(f"[SSL] Experiment {experiment} completed. Saved to {save_dir}")
    return save_dir


# ---------------------------------------------------------------------
# Encoder loader (for fine-tuning)
# ---------------------------------------------------------------------
def load_ssl_encoder(model_path: str | Path, config_path: str | Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    model = SSL_MLP(
        input_dim=cfg["input_dim"],
        pathway_dim=cfg["pathway_dim"],
        hidden1=cfg["hidden1"],
        hidden2=cfg["hidden2"],
        proj_dim=cfg["proj_dim"],
        dropout=cfg["dropout"],
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    encoder = nn.Sequential(model.encoder, model.norm).to(device)
    encoder.eval()

    return encoder


# ---------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="SSL pretraining (Experiment A / B)")
    parser.add_argument("--mapped", required=True, help="Mapped gene expression parquet")
    parser.add_argument("--pathways", required=True, help="Pathway score parquet")
    parser.add_argument("--experiment", required=True, choices=["A", "B"])
    parser.add_argument("--out", required=True, help="Root output directory")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    X_mapped_df = pd.read_parquet(args.mapped)
    X_pathways_df = pd.read_parquet(args.pathways)

    run_pretrain(
        X_mapped_df=X_mapped_df,
        X_pathways_df=X_pathways_df,
        experiment=args.experiment,
        save_root=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()