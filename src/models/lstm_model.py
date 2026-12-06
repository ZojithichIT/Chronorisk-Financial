"""PyTorch LSTM volatility and return forecasting model with QLIKE + directional loss."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.base import ModelPrediction, VolatilityModel
from src.utils.seeding import seed_everything

_MIN_SIGMA = 1e-6


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Zero-copy sliding-window dataset over a 2D scaled feature matrix."""

    def __init__(
        self,
        X: np.ndarray,
        y_ret: np.ndarray,
        y_vol: np.ndarray,
        seq_len: int = 20,
    ) -> None:
        """Initialize zero-copy sequence dataset."""
        self.X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        self.y_ret = torch.as_tensor(np.asarray(y_ret, dtype=np.float32))
        self.y_vol = torch.as_tensor(np.asarray(y_vol, dtype=np.float32))
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = idx - self.seq_len + 1
        if start >= 0:
            seq = self.X[start : idx + 1]
        else:
            pad_count = -start
            pad = self.X[0:1].repeat(pad_count, 1)
            seq = torch.cat([pad, self.X[0 : idx + 1]], dim=0)
        return seq, self.y_ret[idx], self.y_vol[idx]


class LSTMVolatilityNet(nn.Module):
    """Compact LSTM network with Softplus volatility head and bounded return head."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        """Initialize LSTM layers and dual prediction heads."""
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.sigma_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(mu_norm, sigma)`` tensors of shape ``(B,)``."""
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        # Bound normalized return prediction within [-0.5, +0.5] train stds
        mu_norm = 0.5 * torch.tanh(self.mu_head(last_hidden).squeeze(-1))
        sigma = self.sigma_head(last_hidden).squeeze(-1) + _MIN_SIGMA
        return mu_norm, sigma


def _qlike_directional_loss(
    mu_norm_pred: torch.Tensor,
    sigma_pred: torch.Tensor,
    ret_norm_true: torch.Tensor,
    vol_true: torch.Tensor,
) -> torch.Tensor:
    vol_t = torch.clamp(vol_true, min=_MIN_SIGMA)
    sig_p = torch.clamp(sigma_pred, min=_MIN_SIGMA)
    ratio = (vol_t**2) / (sig_p**2)
    qlike_term = torch.mean(ratio - torch.log(ratio) - 1.0)
    mse_term = torch.mean((mu_norm_pred - ret_norm_true) ** 2)
    dir_penalty = torch.mean(torch.relu(-mu_norm_pred * ret_norm_true))
    return qlike_term + 0.15 * mse_term + 0.10 * dir_penalty


class LSTMVolatilityModel(VolatilityModel):
    """PyTorch LSTM volatility forecaster with gradient clipping and validation early stopping."""

    def __init__(
        self,
        seq_len: int = 20,
        hidden_dim: int = 32,
        num_layers: int = 1,
        lr: float = 1e-3,
        epochs: int = 25,
        batch_size: int = 32,
        patience: int = 5,
        seed: int = 42,
    ) -> None:
        """Initialize LSTM training and architecture hyperparameters."""
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.name = "lstm"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network: LSTMVolatilityNet | None = None
        self._train_sigma: float = 0.01
        self._vol_scale: float = 1.0

    def fit(
        self,
        X_train: np.ndarray,
        y_ret_train: np.ndarray,
        y_vol_train: np.ndarray,
        X_val: np.ndarray,
        y_ret_val: np.ndarray,
        y_vol_val: np.ndarray,
    ) -> LSTMVolatilityModel:
        """Train a fresh LSTM per walk-forward fold using early stopping on validation loss."""
        seed_everything(self.seed)
        y_ret_tr = np.asarray(y_ret_train, dtype=np.float64)
        y_ret_va = np.asarray(y_ret_val, dtype=np.float64)
        self._train_sigma = max(float(np.std(y_ret_tr, ddof=1)), _MIN_SIGMA)

        ret_norm_tr = y_ret_tr / self._train_sigma
        ret_norm_va = y_ret_va / self._train_sigma

        input_dim = X_train.shape[1]
        self.network = LSTMVolatilityNet(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
        ).to(self.device)

        eff_batch = 128 if len(X_train) >= 1000 else self.batch_size
        train_ds = SequenceDataset(X_train, ret_norm_tr, y_vol_train, seq_len=self.seq_len)
        val_ds = SequenceDataset(X_val, ret_norm_va, y_vol_val, seq_len=self.seq_len)
        train_loader = DataLoader(train_ds, batch_size=eff_batch, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=eff_batch, shuffle=False)

        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=1e-4)
        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.network.state_dict())
        stale_epochs = 0

        for _ in range(self.epochs):
            self.network.train()
            for x_b, r_b, v_b in train_loader:
                x_b, r_b, v_b = x_b.to(self.device), r_b.to(self.device), v_b.to(self.device)
                optimizer.zero_grad()
                mu_p, sig_p = self.network(x_b)
                loss = _qlike_directional_loss(mu_p, sig_p, r_b, v_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                optimizer.step()

            self.network.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for x_b, r_b, v_b in val_loader:
                    x_b, r_b, v_b = x_b.to(self.device), r_b.to(self.device), v_b.to(self.device)
                    mu_p, sig_p = self.network(x_b)
                    val_losses.append(float(_qlike_directional_loss(mu_p, sig_p, r_b, v_b).item()))

            mean_val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
            if mean_val_loss < best_val_loss - 1e-6:
                best_val_loss = mean_val_loss
                best_state = copy.deepcopy(self.network.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        self.network.load_state_dict(best_state)
        self.network.eval()

        # Calibrate predicted volatility scale strictly on validation fold
        self._vol_scale = 1.0
        val_pred = self.predict(X_val)
        ratio_sq = (y_ret_va**2) / (np.maximum(val_pred.sigma, _MIN_SIGMA) ** 2)
        raw_scale = float(np.sqrt(np.mean(ratio_sq)))
        if np.isfinite(raw_scale):
            self._vol_scale = float(np.clip(raw_scale, 0.4, 5.0))
        return self

    def predict(self, X_test: np.ndarray) -> ModelPrediction:
        """Predict bounded mean return and calibrated volatility on scaled ``X_test``.

        Input shape: ``X_test (N_test, F)``.
        Output shape: ``ModelPrediction(mu=(N_test,), sigma=(N_test,))``.
        """
        if self.network is None:
            raise RuntimeError("LSTMVolatilityModel must be fitted before calling predict().")

        dummy_zeros = np.zeros(len(X_test), dtype=np.float32)
        ds = SequenceDataset(X_test, dummy_zeros, dummy_zeros, seq_len=self.seq_len)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False)

        mus: list[np.ndarray] = []
        sigmas: list[np.ndarray] = []
        self.network.eval()
        with torch.no_grad():
            for x_b, _, _ in loader:
                mu_norm_p, sig_p = self.network(x_b.to(self.device))
                mus.append(mu_norm_p.cpu().numpy() * self._train_sigma)
                sigmas.append(sig_p.cpu().numpy() * self._vol_scale)

        raw_sigma = np.concatenate(sigmas).astype(np.float64)
        sigma = np.clip(raw_sigma, max(_MIN_SIGMA, 0.1 * self._train_sigma), 3.0 * self._train_sigma)
        return ModelPrediction(
            mu=np.concatenate(mus).astype(np.float64),
            sigma=sigma,
        )
