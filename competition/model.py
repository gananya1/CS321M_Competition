"""predict() is called once per hidden (model_id, item_id) pair.
All setup runs at module scope — once when the container starts.
No outbound network calls are made; the encoder is loaded from the
pre-fetched HF cache declared in models.txt.
"""
from __future__ import annotations

import math
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer


# Inlined MLP and NCFHead — no torch_measure dependency needed
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers=3, dropout=0.0):
        super().__init__()
        if n_layers == 1:
            layers = [nn.Linear(input_dim, output_dim)]
        else:
            layers = [nn.Linear(input_dim, hidden_dim), nn.ELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            for _ in range(n_layers - 2):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ELU()])
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class NCFHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, n_layers=3, dropout=0.1):
        super().__init__()
        self.net = MLP(input_dim=input_dim, hidden_dim=hidden_dim,
                       output_dim=1, n_layers=n_layers, dropout=dropout)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# Module-level init — runs once when the container starts
_HERE  = os.path.dirname(os.path.abspath(__file__))
EMBED_DIM = 384
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

_encoder_path = snapshot_download("sentence-transformers/all-MiniLM-L6-v2")
_encoder      = SentenceTransformer(_encoder_path)

_net = NCFHead(input_dim=EMBED_DIM * 2, hidden_dim=256, n_layers=3, dropout=0.1).to(DEVICE)
_net.load_state_dict(torch.load(os.path.join(_HERE, "ncf_head.pt"),
                                map_location=DEVICE, weights_only=True))
_net.eval()

with open(os.path.join(_HERE, "subject_cache.pkl"), "rb") as _f:
    _SUBJECT_CACHE: dict[str, np.ndarray] = pickle.load(_f)

_platt_a: float     = 1.0
_platt_b: float     = 0.0
_platt_fitted: bool = False


# Internal helpers

def _encode_item(inp: dict) -> torch.Tensor:
    text = f"[{inp['benchmark']} / {inp['condition']}] {inp['item_content']}"
    return _encoder.encode(text, convert_to_tensor=True, device=DEVICE)


def _raw_logit(inp: dict) -> float:
    s_key = inp["subject_content"]
    if s_key in _SUBJECT_CACHE:
        u = torch.tensor(_SUBJECT_CACHE[s_key], dtype=torch.float32, device=DEVICE)
    else:
        u = _encoder.encode(s_key, convert_to_tensor=True, device=DEVICE)
    v = _encode_item(inp)
    with torch.no_grad():
        x = torch.cat([u, v], dim=-1).unsqueeze(0)
        return float(_net(x).squeeze(-1).item())


def _fit_platt(labeled: list[dict]) -> None:
    from scipy.optimize import minimize
    from scipy.special import expit
    global _platt_a, _platt_b
    logits = np.array([_raw_logit(ex) for ex in labeled])
    ys     = np.array([float(ex["label"]) for ex in labeled])
    def neg_ll(params):
        a, b = params
        p = expit(a * logits + b).clip(1e-7, 1 - 1e-7)
        return -float(np.mean(ys * np.log(p) + (1 - ys) * np.log(1 - p)))
    res = minimize(neg_ll, x0=[1.0, 0.0], method="Nelder-Mead",
                   options={"maxiter": 500})
    _platt_a, _platt_b = float(res.x[0]), float(res.x[1])


# Required predict

def predict(input: dict, labeled: list[dict] | None = None) -> float:
    global _platt_fitted
    if labeled and not _platt_fitted:
        _fit_platt(labeled)
        _platt_fitted = True
    logit = _raw_logit(input)
    prob  = 1.0 / (1.0 + math.exp(-(_platt_a * logit + _platt_b)))
    return float(np.clip(prob, 1e-7, 1 - 1e-7))