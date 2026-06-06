# Predictive Evaluation Competition — NCF Submission

Predicts the probability that an AI subject correctly answers a benchmark item,
using a Neural Collaborative Filter (NCF) trained on the
`aims-foundations/measurement-db` dataset.

## Approach

Encodes subject and item text with the `all-MiniLM-L6-v2` sentence transformer,
concatenates the embeddings, and passes them through a small MLP head trained
offline on 1,542,120 binary response records. At test time, applies Platt scaling
calibrated on the adaptive labels provided by the competition platform, and uses a
k-means diversity acquisition function to select the most informative labels.

## Key Files

Note that only relevant files are included for size constraint reasons

```
competition/
  model.py               # Codabench submission entry point (predict())
  labeling.py            # Acquisition function for adaptive labeling
  models.txt             # HuggingFace repos pre-fetched by the platform
  train_ncf.py           # Offline training script — run once to produce weights
  fit_centroids.py       # Offline k-means fitting for the acquisition function
  validate.py            # Validation and ablation study script
  train_modal.py         # Modal GPU runner for train_ncf.py
  validate_modal.py      # Modal GPU runner for validate.py
  ncf_head.pt            # Trained MLP head weights
  subject_cache.pkl      # Subject content -> embedding lookup table
  centroids.npy          # k-means centroids for acquisition function

tests/
  test_competition/
    test_model.py        # Unit tests for the submission interface
```

## Requirements

```bash
conda create -n torch_measure python=3.11 -y
conda activate torch_measure
pip install -e ".[dev]"
```

## Reproducing the Submission

### Step 1 — Train (requires GPU; use Modal or a local GPU machine)

```bash
# On Modal:
modal run competition/train_modal.py

# Or locally if you have a GPU:
python -m competition.train_ncf
python -m competition.fit_centroids
```

This produces `competition/ncf_head.pt`, `competition/subject_cache.pkl`,
and `competition/centroids.npy`.

### Step 2 — Run unit tests

```bash
pytest tests/test_competition/ -v
```

### Step 3 — Package the submission ZIP

### Step 4 — Validate locally

```bash
python path/to/starting_kit/tools/check_submission_zip.py my_submission.zip
python path/to/starting_kit/tools/run_smoke_test.py submission/
```

## Running Ablations

```bash
# On Modal:
modal run competition/validate_modal.py

# Results are saved to competition/ablation_results.txt
```

## Results

| Configuration | Neg. Log-Loss | AUC-ROC |
|---|---|---|
| Full model, no calibration | -0.3694 | 0.8723 |
| Full model, with Platt calibration | -0.4570 | 0.8723 |
| No benchmark/condition prefix | -0.3929 | 0.8566 |

Leaderboard: **-0.67** (baseline: -0.79)