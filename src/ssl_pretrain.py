import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# -----------------------
# 1) DataFrame -> Tensor
# -----------------------
def df_to_tensor(
    df: pd.DataFrame,
    drop_cols=("caseID", "cancer_type", "y"),
) -> torch.Tensor:
    """
    Converts df to a float32 tensor.
    - Drops common metadata columns (caseID, cancer_type, y)
    - Forces numeric; NaNs -> 0.0
    """
    Xdf = df.drop(columns=list(drop_cols), errors="ignore")
    Xdf = Xdf.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = torch.tensor(Xdf.values, dtype=torch.float32)
    return X


# -----------------------
# 2) MAE masking
# -----------------------
def mask_genes(x: torch.Tensor, mask_ratio: float = 0.4):
    B, G = x.shape
    num_mask = int(G * mask_ratio)

    mask = torch.zeros_like(x, dtype=torch.bool)
    x_masked = x.clone()

    for i in range(B):
        idx = torch.randperm(G, device=x.device)[:num_mask]
        mask[i, idx] = True
        x_masked[i, idx] = 0.0

    return x_masked, mask


# -----------------------
# 3) SimCLR augmentation
# -----------------------
def augment_genes(x: torch.Tensor, noise_std: float = 0.1, dropout_ratio: float = 0.1):
    x_aug = x + torch.randn_like(x) * noise_std
    if dropout_ratio > 0:
        drop_mask = (torch.rand_like(x) < dropout_ratio).float()
        x_aug = x_aug * (1.0 - drop_mask)
    return x_aug


# -----------------------
# 4) NT-Xent loss
# -----------------------
def simclr_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)

    sim = (z @ z.T) / temperature
    sim = sim.masked_fill(torch.eye(2 * B, device=z.device).bool(), -1e9)

    labels = (torch.arange(2 * B, device=z.device) + B) % (2 * B)
    return F.cross_entropy(sim, labels)


# -----------------------
# 5) SSL model (baseline-aligned encoder: 2 layers)
# -----------------------
class SSL_MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        pathway_dim: int,
        hidden1: int = 1024,
        hidden2: int = 512,   # representation size (matches your baseline)
        proj_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Encoder = EXACTLY 2 hidden layers (+ dropout), like baseline trunk
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden2)

        # Pathway regression head
        self.head_pathway = nn.Sequential(
            nn.Linear(hidden2, 256),
            nn.ReLU(),
            nn.Linear(256, pathway_dim),
        )

        # MAE decoder head (simple)
        self.head_mae = nn.Sequential(
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, input_dim),
        )

        # Contrastive projection head
        self.head_proj = nn.Sequential(
            nn.Linear(hidden2, 256),
            nn.ReLU(),
            nn.Linear(256, proj_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.norm(z)

    def forward(self, x_raw: torch.Tensor, x_masked: torch.Tensor):
        z_raw = self.encode(x_raw)
        pred_pathway = self.head_pathway(z_raw)

        z_masked = self.encode(x_masked)
        recon = self.head_mae(z_masked)

        proj = self.head_proj(z_raw)
        return pred_pathway, recon, proj, z_raw


# -----------------------
# 6) Pretraining loop
# -----------------------
def run_pretrain(
    X_mapped_df: pd.DataFrame,
    X_pathways_df: pd.DataFrame,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    mask_ratio: float = 0.4,
    alpha: float = 1.0,
    beta: float = 0.3,
    gamma: float = 0.1,
    temperature: float = 0.5,
    dropout: float = 0.3,
    hidden1: int = 1024,
    hidden2: int = 512,
    proj_dim: int = 128,
    save_dir: str | Path = "data/results/ssl_pretrain",
    save_every: int = 0,  # set to 10 to checkpoint each 10 epochs if you want
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    X_maps = df_to_tensor(X_mapped_df)
    X_paths = df_to_tensor(X_pathways_df, drop_cols=())  # pathway df should be all numeric

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_maps = X_maps.to(device)
    X_paths = X_paths.to(device)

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

    print(f"[SSL] Pretraining for {epochs} epochs on device: {device}")
    model.train()

    for epoch in range(epochs):
        last_loss = None

        for xb, pb in loader:
            xb = xb.to(device)
            pb = pb.to(device)

            # MAE masking
            xb_masked, mask_mae = mask_genes(xb, mask_ratio)

            # Forward (pathway + MAE + proj)
            pred_path, recon, _, _ = model(xb, xb_masked)

            # Pathway loss
            loss_path = mse(pred_path, pb)

            # MAE loss only on masked positions
            diff = (recon - xb) ** 2
            loss_mae = diff[mask_mae].mean()

            # Contrastive augmentation
            aug1 = augment_genes(xb)
            aug2 = augment_genes(xb)

            z1 = model.encode(aug1)
            z2 = model.encode(aug2)
            proj1 = model.head_proj(z1)
            proj2 = model.head_proj(z2)

            loss_ctr = simclr_loss(proj1, proj2, temperature)

            loss = alpha * loss_path + beta * loss_mae + gamma * loss_ctr

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            last_loss = loss.item()

        if (epoch + 1) % 10 == 0 or (epoch + 1) == epochs:
            print(f"[SSL] Epoch {epoch+1}/{epochs} - loss={last_loss:.4f}")

        if save_every and (epoch + 1) % save_every == 0:
            torch.save(model.state_dict(), save_dir / f"ssl_model_epoch{epoch+1}.pth")

    # Save final model + config
    torch.save(model.state_dict(), save_dir / "ssl_model.pth")

    config = {
        "input_dim": int(input_dim),
        "pathway_dim": int(pathway_dim),
        "hidden1": int(hidden1),
        "hidden2": int(hidden2),
        "proj_dim": int(proj_dim),
        "dropout": float(dropout),
        "mask_ratio": float(mask_ratio),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "temperature": float(temperature),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
    }
    with open(save_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    print(f"[SSL] Training completed. Saved to: {save_dir}")
    return model


# -----------------------
# 7) Load encoder for finetuning
# -----------------------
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

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    encoder = nn.Sequential(model.encoder, model.norm).to(device)
    encoder.eval()

    print(f"[SSL] Encoder loaded from {model_path}")
    return encoder
