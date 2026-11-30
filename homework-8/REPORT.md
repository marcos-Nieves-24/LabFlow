# Homework 8 — Neural Networks and Deep Learning

## Goal

Reproduce the 2026 reference run for the curly/straight hair image classifier and derive the six graded answers. The assignment defines the pinned CPU run as the grading baseline, so no GPU was used at any point.

## Environment

- Python 3.11.15 (uv-managed) in `.venv-hw8`
- `torch 2.9.0+cpu`, `torchvision 0.24.0+cpu`, `numpy 2.3.3`, `Pillow 11.3.0`
- Pins come from the official `requirements-cpu.txt` in `DataTalksClub/machine-learning-zoomcamp`, path `cohorts/2026/homework/08-deep-learning/`
- Installation note: `uv pip install --index-strategy unsafe-best-match ...` is required because uv otherwise only considers versions published on the first index, and the `+cpu` wheels live on `download.pytorch.org/whl/cpu`

## Dataset

- Downloaded `data.zip` from the `SVizor42/ML_Zoomcamp` release
- SHA256 verified: `9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67`
- The archive extracts into a nested `data/data/` directory; `--data-dir data/data` was used
- `ImageFolder` consumes 800 training and 201 evaluation images; one GIF in the archive is ignored
- Class mapping confirmed: `curly=0`, `straight=1`. The split is fixed; no new split and no augmentation of the evaluation set

## Method

The official `reference_train.py` was run verbatim:

```bash
.venv-hw8/bin/python reference_train.py --data-dir data/data --output-dir runs/reference
```

Reproducibility controls kept exactly as specified: seed 42, `torch.use_deterministic_algorithms(True)`, `num_workers=0`, batch size 20, `torch.set_num_threads(2)`, and a dedicated generator for the shuffled loaders.

- Phase 1: 10 epochs with the baseline transform, producing `runs/reference/history_baseline.json`
- Phase 2: 10 additional epochs on the same model and optimizer, with only the training transform replaced by the augmented one, producing `runs/reference/history_augmented.json`

## Results — graded answers

| # | Question | Answer | Derived from |
| --- | --- | --- | --- |
| 1 | Loss matching one-logit output | `nn.BCEWithLogitsLoss()` | Stable sigmoid + binary cross-entropy; no sigmoid module in the model |
| 2 | Trainable parameters | `20073473` | `sum(p.numel() for p in model.parameters())` as printed by the reference script |
| 3 | Baseline median training accuracy | `0.81` | `statistics.median(history_baseline["train_accuracy"])` = 0.808125, rounded to 2 decimals |
| 4 | Baseline training loss standard deviation | `0.139` | `np.std(history_baseline["train_loss"], ddof=0)` = 0.139340774, rounded to 3 decimals |
| 5 | Augmented mean evaluation loss | `0.575` | `statistics.mean(history_augmented["evaluation_loss"])` = 0.574940722, rounded to 3 decimals |
| 6 | Augmented mean evaluation accuracy, last five epochs | `0.72` | `statistics.mean(history_augmented["evaluation_accuracy"][-5:])` = 0.719402985, rounded to 2 decimals |

Answers were recomputed independently from the two JSON files with the exact formulas in `homework.md`; the values matched the summary printed by the reference script.

## Files

- `reference_train.py`, `homework.md`, `homework.yaml`, `dataset_manifest.json`, `requirements-cpu.txt` — fetched from the official repo
- `runs/reference/history_baseline.json`, `runs/reference/history_augmented.json` — generated artifacts to attach to the submission
- `NOTES.md` — study notes on the module topic

## Scope and limitations

- These numbers describe the deterministic CPU reference run; they are grader targets, not a claim about accuracy on other data or hardware.
- Submission still requires an authenticated session on `courses.datatalks.club`. Login was not available during this run, so the form has not been submitted.
