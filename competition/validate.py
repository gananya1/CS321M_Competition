"""Validation and ablation study for the NCF.

Splits the training data into train/validation, trains lightweight
ablation models, and reports log-loss and AUC-ROC on the held-out set.

Usage (from the torch_measure repo root):
    python -m competition.validate

Requires:
    competition/ncf_embeddings.pt   -- pre-computed embeddings from train_ncf.py
    competition/ncf_head.pt         -- trained MLP head from train_ncf.py

Produces:
    competition/ablation_results.txt -- table of results for the report
"""
from __future__ import annotations

import glob
import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from huggingface_hub import snapshot_download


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


# Helpers

DEVICE     = "cpu"
EMBED_DIM  = 384
HIDDEN_DIM = 256
N_LAYERS   = 3
DROPOUT    = 0.1
BATCH_SIZE = 256
EPOCHS     = 10
LR         = 1e-3
VAL_FRAC   = 0.2
RANDOM_SEED = 42


def render_subject_content(subject: dict, fallback_subject_id: str) -> str:
    display_name = subject.get("display_name") or fallback_subject_id
    lines = [f"Name: {display_name}"]
    for key, label in (
        ("provider",     "Organization"),
        ("params",       "Parameters"),
        ("release_date", "Released"),
        ("family",       "Family"),
    ):
        value = subject.get(key)
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def train_head(X_train: torch.Tensor, y_train: torch.Tensor,
               embed_dim: int = EMBED_DIM) -> NCFHead:
    """Train a fresh NCFHead on the given embeddings and labels."""
    net = NCFHead(input_dim=embed_dim * 2, hidden_dim=HIDDEN_DIM,
                  n_layers=N_LAYERS, dropout=DROPOUT).to(DEVICE)
    dataset  = TensorDataset(X_train, y_train)
    loader   = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    net.train()
    for epoch in range(EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
    net.eval()
    return net


def evaluate(net: nn.Module, X: torch.Tensor, y: np.ndarray,
             platt_a: float = 1.0, platt_b: float = 0.0) -> dict:
    """Return log-loss and AUC-ROC for a model on held-out data."""
    with torch.no_grad():
        logits = net(X).numpy()
    probs = torch.sigmoid(torch.tensor(platt_a * logits + platt_b)).numpy()
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    return {
        "log_loss": log_loss(y, probs),
        "neg_log_loss": -log_loss(y, probs),
        "auc_roc":  roc_auc_score(y, probs),
    }


def fit_platt(net: nn.Module, X_labeled: torch.Tensor,
              y_labeled: np.ndarray) -> tuple[float, float]:
    """Fit Platt scaling parameters on a small labeled set."""
    from scipy.optimize import minimize
    from scipy.special import expit
    with torch.no_grad():
        logits = net(X_labeled).numpy()
    def neg_ll(params):
        a, b = params
        p = expit(a * logits + b).clip(1e-7, 1 - 1e-7)
        return -float(np.mean(
            y_labeled * np.log(p) + (1 - y_labeled) * np.log(1 - p)
        ))
    res = minimize(neg_ll, x0=[1.0, 0.0], method="Nelder-Mead",
                   options={"maxiter": 500})
    return float(res.x[0]), float(res.x[1])


# Main

def main() -> None:
    os.makedirs("competition", exist_ok=True)

    # 1. Load dataset metadata
    print("Loading dataset metadata ...")
    snap = snapshot_download(
        repo_id="aims-foundations/measurement-db", repo_type="dataset"
    )
    subjects_df   = pd.read_parquet(os.path.join(snap, "subjects.parquet"))
    items_df      = pd.read_parquet(os.path.join(snap, "items.parquet"))
    benchmarks_df = pd.read_parquet(os.path.join(snap, "benchmarks.parquet"))

    subjects_by_id   = {r["subject_id"]: r for r in subjects_df.to_dict("records")}
    items_by_id      = {r["item_id"]:    r for r in items_df.to_dict("records")}
    benchmarks_by_id = {r["benchmark_id"]: r for r in benchmarks_df.to_dict("records")}

    SKIP = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
    trial_files = [
        f for f in glob.glob(os.path.join(snap, "*.parquet"))
        if not os.path.basename(f).endswith("_traces.parquet")
        and os.path.basename(f) not in SKIP
    ]

    trials = pd.concat(
        [pd.read_parquet(f, columns=["subject_id", "item_id", "benchmark_id",
                                      "trial", "test_condition", "response"])
         for f in trial_files],
        ignore_index=True,
    ).dropna(subset=["response"])

    trials = (trials
              .sort_values("trial")
              .groupby(["subject_id", "item_id", "test_condition"], as_index=False)
              .first())
    trials = trials[trials["response"].isin([0.0, 1.0])].copy()
    print(f"Total binary rows: {len(trials):,}")

    # 2. Load cached embeddings
    emb_path = "competition/ncf_embeddings.pt"
    if not os.path.exists(emb_path):
        raise FileNotFoundError(
            f"{emb_path} not found. Run competition/train_ncf.py first."
        )
    print("Loading cached embeddings ...")
    data = torch.load(emb_path, map_location="cpu", weights_only=True)
    U_all = data["subject_embeddings"]   # (N, 384) — subject embeddings WITH prefix
    V_all = data["item_embeddings"]      # (N, 384) — item embeddings WITH prefix

    labels_all = torch.tensor(trials["response"].values, dtype=torch.float32)

    # 3. Build item texts WITHOUT prefix for ablation 2
    print("Building no-prefix item texts ...")
    item_texts_noprefix = [
        str(items_by_id.get(row["item_id"], {}).get("content") or "")
        for _, row in trials.iterrows()
    ]

    # We need to encode no-prefix items. Check if we have a cached version.
    noprefix_cache = "competition/ncf_embeddings_noprefix.pt"
    if os.path.exists(noprefix_cache):
        print("Loading cached no-prefix item embeddings ...")
        V_noprefix = torch.load(noprefix_cache, map_location="cpu",
                                weights_only=True)["item_embeddings"]
    else:
        print("Encoding no-prefix item texts (this may take a while) ...")
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download as hf_dl
        enc_path = hf_dl("sentence-transformers/all-MiniLM-L6-v2")
        encoder  = SentenceTransformer(enc_path)
        V_noprefix = encoder.encode(
            item_texts_noprefix, convert_to_tensor=True,
            batch_size=256, show_progress_bar=True
        )
        V_noprefix = V_noprefix.cpu()
        torch.save({"item_embeddings": V_noprefix}, noprefix_cache)
        print(f"Saved no-prefix embeddings -> {noprefix_cache}")

    # 4. Train/validation split (item-level: hold out 20% of unique items)
    print("Splitting data ...")
    unique_items = trials["item_id"].unique()
    train_items, val_items = train_test_split(
        unique_items, test_size=VAL_FRAC, random_state=RANDOM_SEED
    )
    train_mask = trials["item_id"].isin(train_items).values
    val_mask   = trials["item_id"].isin(val_items).values

    X_train_full = torch.cat([U_all[train_mask], V_all[train_mask]], dim=-1)
    X_val_full   = torch.cat([U_all[val_mask],   V_all[val_mask]],   dim=-1)
    y_train      = labels_all[train_mask]
    y_val        = labels_all[val_mask].numpy()

    X_train_noprefix = torch.cat([U_all[train_mask], V_noprefix[train_mask]], dim=-1)
    X_val_noprefix   = torch.cat([U_all[val_mask],   V_noprefix[val_mask]],   dim=-1)

    print(f"Train rows: {train_mask.sum():,}  |  Val rows: {val_mask.sum():,}")

    # 5. Ablation 1: Full model (with benchmark+condition prefix)
    print("\n[Ablation 1] Training full model (with prefix) ...")
    net_full = train_head(X_train_full, y_train)
    res_full_nocal = evaluate(net_full, X_val_full, y_val)
    print(f"  No calibration:  neg_log_loss={res_full_nocal['neg_log_loss']:.4f}"
          f"  AUC={res_full_nocal['auc_roc']:.4f}")

    # Simulate Platt calibration using K=5 random labeled examples per category
    # (use 25 random val examples as the labeled budget)
    rng = np.random.default_rng(RANDOM_SEED)
    cal_idx = rng.choice(len(y_val), size=min(25, len(y_val)), replace=False)
    a, b = fit_platt(net_full, X_val_full[cal_idx],
                     y_val[cal_idx].astype(float))
    res_full_cal = evaluate(net_full, X_val_full, y_val, platt_a=a, platt_b=b)
    print(f"  With calibration: neg_log_loss={res_full_cal['neg_log_loss']:.4f}"
          f"  AUC={res_full_cal['auc_roc']:.4f}")

    # 6. Ablation 2: No benchmark/condition prefix in item text
    print("\n[Ablation 2] Training model without benchmark/condition prefix ...")
    net_noprefix = train_head(X_train_noprefix, y_train)
    res_noprefix = evaluate(net_noprefix, X_val_noprefix, y_val)
    print(f"  No prefix:  neg_log_loss={res_noprefix['neg_log_loss']:.4f}"
          f"  AUC={res_noprefix['auc_roc']:.4f}")

    # 7. Ablation 3: Subject cache hit rate
    print("\n[Ablation 3] Subject cache hit rate ...")
    with open("competition/subject_cache.pkl", "rb") as f:
        subject_cache = pickle.load(f)

    def render_subject(row):
        s = subjects_by_id.get(row["subject_id"], {})
        return render_subject_content(s, row["subject_id"])

    val_subjects = trials[val_mask].apply(render_subject, axis=1)
    hit_rate = val_subjects.isin(subject_cache.keys()).mean()
    print(f"  Cache hit rate on validation subjects: {hit_rate:.1%}")

    # 8. Print and save results table
    lines = [
        "=" * 62,
        f"{'Ablation':<35} {'Neg LL':>8} {'AUC-ROC':>8}",
        "=" * 62,
        f"{'Full model, no calibration':<35} "
        f"{res_full_nocal['neg_log_loss']:>8.4f} "
        f"{res_full_nocal['auc_roc']:>8.4f}",
        f"{'Full model, with Platt calibration':<35} "
        f"{res_full_cal['neg_log_loss']:>8.4f} "
        f"{res_full_cal['auc_roc']:>8.4f}",
        f"{'No benchmark/condition prefix':<35} "
        f"{res_noprefix['neg_log_loss']:>8.4f} "
        f"{res_noprefix['auc_roc']:>8.4f}",
        "=" * 62,
        f"Subject cache hit rate: {hit_rate:.1%}",
        "=" * 62,
    ]
    table = "\n".join(lines)
    print("\n" + table)

    out_path = "competition/ablation_results.txt"
    with open(out_path, "w") as f:
        f.write(table + "\n")
    print(f"\nSaved results -> {out_path}")


if __name__ == "__main__":
    main()