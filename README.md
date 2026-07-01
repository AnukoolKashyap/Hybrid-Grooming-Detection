# Hybrid Grooming Detection System
## Clean Rebuild — Research Grade

### Project Structure
```
grooming_detection/
├── data/
│   └── pipeline.py          # Data loading, splitting, windowing, datasets
├── models/
│   └── model.py             # HybridGroomingModel + FocalLoss
├── training/
│   └── trainer.py           # GroomingTrainer + inference utilities
├── evaluation/
│   └── metrics.py           # All metrics + early detection curve + ablation
├── scripts/
│   └── run_experiment.py    # Main experiment runner (all modes)
└── requirements.txt
```

### Key Design Decisions (vs old codebase)

| Property | Old Code | This Code |
|---|---|---|
| Data split | Window-level (LEAKAGE) | Conversation-level (CORRECT) |
| Window size | 20 | 15 (matches paper) |
| Stride | 1 | 5 (matches paper) |
| Focal Loss α | 0.25 | 0.75 (matches paper) |
| Architecture | DistilBERT + 6 beh feats | DistilBERT + 25 ling + 6 beh = TRUE HYBRID |
| Early stopping | No | Yes (patience=3 on F2) |
| Metric tracked | F1 | F2 (recall-weighted) |
| Test split | None | 20% held-out |
| Cross-validation | Never run | Built in (5-fold) |
| Early detection curve | Not implemented | Built in |
| Ablation study | Not implemented | Built in (4 configs) |

### How to Run

```bash
# Setup
conda activate main_nlpenv
cd <your_project_root>
pip install -r grooming_detection/requirements.txt

# Copy your CSV
cp messages_clean.csv grooming_detection/

# Full pipeline (train + CV + ablation):
python grooming_detection/scripts/run_experiment.py \
    --csv grooming_detection/messages_clean.csv \
    --mode full \
    --epochs 10

# Train only:
python grooming_detection/scripts/run_experiment.py \
    --csv grooming_detection/messages_clean.csv \
    --mode train \
    --epochs 10

# Cross-validation only:
python grooming_detection/scripts/run_experiment.py \
    --csv grooming_detection/messages_clean.csv \
    --mode cv \
    --epochs 5

# Ablation study only:
python grooming_detection/scripts/run_experiment.py \
    --csv grooming_detection/messages_clean.csv \
    --mode ablation \
    --epochs 5
```

### Expected Outputs (in outputs/ folder)
- `best_model.pt`             — trained model checkpoint
- `main_results.json`         — full test metrics + early detection curve
- `cv_results.json`           — 5-fold CV results with mean ± std
- `ablation_results.json`     — ablation table
- `training_history.json`     — loss/F2 curves per epoch

### What Each Experiment Gives You (for the paper)

| Experiment | Paper Section | New Contribution |
|---|---|---|
| Main train+test | Table IV | Corrected results, larger test set (403 grooming vs 6) |
| Cross-validation | New table | Statistical significance, mean ± std |
| Early detection curve | New figure | Directly justifies paper title |
| Ablation study | New table | Proves hybrid > individual components |
| Threshold sensitivity | New figure | Validates threshold choice |
