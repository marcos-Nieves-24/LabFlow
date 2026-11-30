# Learning in Public — draft (do not publish without authorization)

LinkedIn / X draft for Homework 8. Replace `<LINK>` with the public repository or gist containing `reference_train.py` and the two history JSON files.

## LinkedIn

Completed Module 8 of #mlzoomcamp.

I trained a small PyTorch binary classifier on curly vs straight hair images using the fixed 2026 reference setup: CPU wheels, seed 42, deterministic algorithms, a frozen 800/201 split, and 10 epochs before and after augmentation.

What clicked for me: the output contract. The model returns one logit, and `BCEWithLogitsLoss` fuses sigmoid and cross-entropy into one stable operation. The rest of the reproducibility story — seeded loader generator, `num_workers=0`, fixed thread count — is what makes the same numbers come back on a second run.

Baseline median training accuracy 0.81. Augmented evaluation accuracy over the last five epochs 0.72. Those are different splits, so the comparison is about the protocol, not a performance claim.

Repo and history files: <LINK>

#mlzoomcamp @Alexey Grigorev @DataTalksClub

## X

Trained a deterministic PyTorch image classifier in Module 8 of #mlzoomcamp.

- One logit + `BCEWithLogitsLoss`
- Seed 42, seeded loader, CPU-only reference run
- 10 epochs baseline, 10 epochs with augmentation
- Baseline median train accuracy 0.81; augmented eval accuracy (last 5) 0.72

Repo: <LINK>

#mlzoomcamp @Alexey Grigorev
