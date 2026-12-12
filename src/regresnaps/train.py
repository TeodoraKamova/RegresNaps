"""Training a RegresNaps model on a binary feature matrix and a continuous target."""
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR

from . import losses
from .model import RegresNapsNet


@dataclass
class TrainConfig:
    hidden_dim: int = 1000
    n_components: int = 3
    epochs: int = 40
    warmup_epochs: int = 10
    lambda_c: float = 50.0
    weight_decay: float = 1.0
    lr: float = 0.01
    batch_size: int = 512
    encoder_wd: float = 0.05
    head_wd: float = 0.01
    mean_error_weight: float = 1.0
    binarize_k: float = 0.5
    binarize_lambda: float = 0.5
    binarize_growth: float = 1.08
    lr_gamma: float = 0.1
    train_fraction: float = 0.9
    seed: int = 0


def lambda_schedule(epoch, cfg):
    """Reconstruction alone for the first half of the warm-up, then a linear ramp to lambda_c."""
    half = cfg.warmup_epochs / 2.0
    if epoch <= half:
        return 0.0
    if epoch <= cfg.warmup_epochs:
        return cfg.lambda_c * (epoch - half) / (cfg.warmup_epochs - half)
    return cfg.lambda_c


def fit(X, y, cfg, device=None):
    """Train on the first 'train_fraction' of the rows. X: binary (n, d), y: (n,)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    density = np.count_nonzero(X) / X.size
    n_train = math.ceil(cfg.train_fraction * len(X))
    data = torch.utils.data.TensorDataset(torch.from_numpy(X[:n_train]), torch.from_numpy(y[:n_train]))
    loader = torch.utils.data.DataLoader(data, batch_size=cfg.batch_size, shuffle=True)

    hidden_dim = min(cfg.hidden_dim, X.shape[1])
    model = RegresNapsNet(X.shape[1], hidden_dim, cfg.n_components).to(device)
    head = [p for n, p in model.named_parameters() if n.startswith("head.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    optimizer = torch.optim.Adam([{"params": rest, "weight_decay": cfg.encoder_wd},
                                  {"params": head, "weight_decay": cfg.head_wd}], lr=cfg.lr)
    milestones = [int(cfg.epochs * 0.60), int(cfg.epochs * 0.85)]
    scheduler = MultiStepLR(optimizer, milestones, gamma=cfg.lr_gamma)

    bin_k, bin_lambda = cfg.binarize_k, cfg.binarize_lambda
    for epoch in range(1, cfg.epochs + 1):
        lam = lambda_schedule(epoch, cfg)
        model.train()
        model.clip()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            x_hat, mu, log_var, pi_logits, _ = model(xb)
            w = model.encoder.weight
            loss = (losses.reconstruction(x_hat, xb, density)
                    + losses.sparsity(w, cfg.weight_decay)
                    + losses.binarization(w, bin_k, bin_lambda)
                    + lam * losses.prediction(mu, log_var, pi_logits, yb, cfg.mean_error_weight))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.clip()
        scheduler.step()
        bin_k *= cfg.binarize_growth
        bin_lambda *= cfg.binarize_growth
    model.eval()
    return model
