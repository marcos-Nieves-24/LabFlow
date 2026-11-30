# Notes — Neural Networks and Deep Learning (Module 8)

Study notes tied to the reference model in this homework. Concepts are explained through the exact code used in the run.

## 1. The output contract: logits, not probabilities

`HairModel.forward` ends with `self.output(x)` and returns a **single raw logit** per image. There is no sigmoid inside the model.

```python
self.output = nn.Linear(64, 1)
logits = model(images)
prob = torch.sigmoid(logits)          # only here, for predictions
loss = nn.BCEWithLogitsLoss()(logits, labels)
```

Why this matters:

- `BCEWithLogitsLoss` fuses sigmoid and binary cross-entropy into one numerically stable operation (log-sum-exp trick). Applying sigmoid first and then `BCELoss` can saturate and produce `inf`/`nan` for large-magnitude logits.
- Applying sigmoid **twice** — once in the model, once in the loss — silently breaks training. The reference avoids this by keeping the model logit-only.
- `CrossEntropyLoss` would be the choice for multi-class softmax outputs; this task is binary, one logit, so BCE-with-logits is the match.

## 2. Counting parameters

The model has three trainable blocks:

| Block | Formula | Count |
| --- | --- | ---: |
| `Conv2d(3, 32, kernel_size=3)` | `3*32*3*3 + 32` biases | 896 |
| `Linear(32*99*99, 64)` | `313632*64 + 64` biases | 20,072,512 |
| `Linear(64, 1)` | `64*1 + 1` bias | 65 |
| **Total** | `sum(p.numel() for p in model.parameters())` | **20,073,473** |

The large number comes from the flattened `32 x 99 x 99` feature map going straight into a dense layer. That is a useful reminder: convolutions are parameter-efficient, but a dense head on a large spatial map is not.

Where `99` comes from: input 200 px, conv kernel 3 with stride 1 and padding 0 gives `200 - 3 + 1 = 198`; `MaxPool2d(2)` halves it to `99`.

## 3. Why reproducibility needs more than `seed = 42`

The assignment pins every source of variation:

- `random.seed`, `np.random.seed`, `torch.manual_seed` — global RNGs
- `torch.use_deterministic_algorithms(True)` — forces deterministic implementations of CUDA/CPU kernels
- `num_workers=0` — avoids worker processes reordering augmented samples
- `torch.Generator().manual_seed(SEED)` on the shuffled train loader — the shuffle order itself is seeded
- `torch.set_num_threads(2)` — fixes the CPU thread count in the reference script
- device fixed to `cpu`, evaluation loader `shuffle=False`

Lesson: with augmentation, a "seed" is not a single number. The data-loading path is part of the experiment. The 2025 version of this exercise moved between runs because these controls were missing.

## 4. Augmentation is a training-only operation

The augmented transform adds `RandomRotation(50)`, `RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1))` and `RandomHorizontalFlip()` before `ToTensor` and `Normalize`.

Rules that matter:

- The **evaluation dataset and loader are never rebuilt** for phase 2. The same deterministic held-out split is used in both phases, so the comparison isolates the effect of augmentation.
- The model and optimizer are **not recreated** between phases. Phase 2 continues from the baseline weights.
- Randomness is applied per sample per epoch; with `num_workers=0` and a seeded generator, that randomness is reproducible.

Effect in this run: training accuracy baseline median `0.808`, while the last-five-epoch evaluation accuracy after augmentation is `0.719`. These are different quantities on different splits — do not read them as "augmentation reduced accuracy from 0.81 to 0.72". The honest comparison is evaluation-to-evaluation; the exercise asks for specific epoch statistics, not a causal claim.

## 5. Reading the metrics correctly

- **Median** of `train_accuracy` (Q3) is robust to a single bad epoch; the mean would be dragged by outliers.
- **Population standard deviation** (`np.std(..., ddof=0)`, Q4) treats the ten recorded epochs as the whole population, not a sample.
- **Mean of `evaluation_loss`** over all augmented epochs (Q5) summarizes the whole phase.
- **Mean of the last five** `evaluation_accuracy` values (Q6) looks at the stabilized tail of training, ignoring early epochs where the model is still adapting to the new transform.

Averages are taken over **examples**, not batches: the script multiplies each batch loss by `images.size(0)` and divides by the total.

## 6. Takeaways for future work

- Keep the evaluation pipeline frozen while changing the training pipeline; otherwise the comparison is meaningless.
- A fixed split plus fixed transforms yields comparable numbers, but it still says little about new cameras, lighting, or individuals. Field validation is a separate step.
- SGD with momentum 0.8 and a small learning rate (0.002) is enough for this small binary task; tuning is not the point of this module.
- When a grader specifies tolerances (0.02 / 0.05), report values with the requested precision rather than more digits — extra precision implies false certainty.
