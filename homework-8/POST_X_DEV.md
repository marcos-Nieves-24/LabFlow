# Final post copy — X and DEV

Ready-to-publish text. Assets are in `assets/` and already pushed to the public branch.

## X (use `assets/hw8_summary.png`)

```text
Trained a deterministic PyTorch image classifier in Module 8 of #mlzoomcamp.

- One logit + BCEWithLogitsLoss (no double sigmoid)
- Seed 42, seeded loader, num_workers=0, CPU-only reference run
- 10 epochs baseline, then 10 augmented on the same model

The baseline overfit: train accuracy 0.94 vs eval ~0.65. Augmentation closed the gap (curves settle near 0.72). Eval stayed frozen, so this is a protocol comparison, not a performance claim.

Code + history JSON: https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8

#mlzoomcamp @AlexeyGrigorev @DataTalksClub
```

## DEV article (use `assets/training_curves.png` as cover)

Title: `HW8 of #mlzoomcamp: What a Deterministic PyTorch Run Taught Me About Overfitting`

Tags: `mlzoomcamp`, `machinelearning`, `pytorch`, `python`

```markdown
For Module 8 of ML Zoomcamp I trained a small PyTorch binary classifier on
curly vs straight hair images. The 2026 homework freezes almost everything:
dataset, split, seed, architecture, transforms and evaluation procedure. The
point is not to win a benchmark. It is to see why augmentation changes a
model's behavior.

![Loss and accuracy curves across 20 epochs](https://raw.githubusercontent.com/marcos-Nieves-24/machine-learning-zoomcamp/feat/hw8-deep-learning/homework-8/assets/training_curves.png)

### The setup

- CPU-only reference wheels: torch 2.9.0+cpu, torchvision 0.24.0+cpu
- Seed 42, deterministic algorithms, num_workers=0, 2 threads
- 800 train / 201 held-out images, fixed split, evaluation transform frozen
- Model: Conv2d(3,32,k3) -> MaxPool2d(2) -> Linear(32*99*99,64) -> Linear(64,1)
- One logit out, so `BCEWithLogitsLoss` (fused sigmoid + BCE, stable)
- SGD lr=0.002, momentum=0.8, 10 epochs baseline then 10 augmented

### The part that clicked

The model returns a logit, not a probability. `BCEWithLogitsLoss` combines
sigmoid and cross-entropy in one numerically stable op, and you apply sigmoid
only when computing predictions. Applying it inside the model as well would
silently break training.

Reproducibility turned out to be more than `seed = 42`. The shuffled loader
needs its own generator, workers must be zero, and the thread count has to be
fixed. Otherwise the augmented epochs reorder samples and the numbers move.

### What the curves show

During the baseline the model overfit: training accuracy climbed to ~0.94
while evaluation accuracy stayed around ~0.65. The evaluation loss rose too,
which is what overconfidence on unseen data looks like.

After epoch 10 I replaced only the training transform with rotation, crop and
horizontal flip. Same model, same optimizer, frozen evaluation. Training
accuracy dropped to ~0.72 — not because the model got worse, but because the
inputs got harder. The important thing is that the train and eval curves
converged. Augmentation acted as a regularizer.

The baseline median training accuracy was 0.81, and the mean evaluation
accuracy over the last five augmented epochs was 0.72. Those two numbers come
from different splits, so I will not present them as a before/after.

### Reference

Code, both history JSON files and the asset generator:
https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8

#mlzoomcamp @AlexeyGrigorev @DataTalksClub
```
