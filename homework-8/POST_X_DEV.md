# Learning in Public - drafts (DO NOT PUBLISH without explicit approval)

Human-sounding English. No report-speak, no "protocol comparison", no
"performance claim". Just what happened.

---

## X - short version (goes with `assets/hw8_summary.png`)

> Finished HW8 of #mlzoomcamp. Trained a small PyTorch model to tell curly from
> straight hair by their buzz, with everything pinned: seed 42, CPU only, 10
> normal epochs and then 10 with augmentation.
>
> What clicked for me: the model outputs one logit, and BCEWithLogitsLoss does
> the sigmoid inside. The first run overfit badly - 0.94 on train, about 0.65
> on eval. After augmentation the curves came together. The eval set never
> changed, so I am not claiming a score improvement. I just watched how the
> model behaved.
>
> Code and the history JSONs:
> https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8
>
> #mlzoomcamp @AlexeyGrigorev @DataTalksClub

---

## X - tighter version (fits X's 280-character limit; 271 weighted)

> HW8 #mlzoomcamp done. PyTorch classifier for hair buzzes, seed 42, CPU, 10 epochs + 10 augmented.
>
> One logit, BCEWithLogitsLoss does the sigmoid. Overfit first (0.94 train vs 0.65 eval), augmentation closed the gap.
>
> https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8
> @AlexeyGrigorev @DataTalksClub

---

## DEV - article (cover: `assets/training_curves.png`)

Title: `HW8 of #mlzoomcamp: my model overfit, and augmentation fixed the gap`

Tags: `mlzoomcamp`, `machinelearning`, `pytorch`, `python`

```markdown
I finished module 8 of ML Zoomcamp and there was something I wanted to write
down. I trained a small binary classifier in PyTorch to tell curly from
straight hair by the sound of the buzz, using the setup the homework pins for
you: dataset, split, architecture, seed, transforms. Nothing to tune.

![Loss and accuracy curves](https://raw.githubusercontent.com/marcos-Nieves-24/machine-learning-zoomcamp/feat/hw8-deep-learning/homework-8/assets/training_curves.png)

First I ran 10 normal epochs. The model picked it up fast: training accuracy
climbed to 0.94. But on the 201 images it had never seen it stayed around 0.65.
It had memorized the training set. Evaluation loss went up instead of down.
You can see all of it in the chart.

Then, without touching the model or the optimizer, I changed only the training
transform: rotations, crops, horizontal flip. Evaluation stayed frozen.
Training accuracy dropped to about 0.72 - not because the model got worse, but
because the images now came in rotated and cropped - and the two curves moved
toward each other.

What stuck with me:

- The model returns one logit, not a probability. BCEWithLogitsLoss fuses the
  sigmoid and the cross-entropy into one stable operation. Put a sigmoid inside
  the model too and you break it without noticing.
- "Set seed 42" is not the whole story. The shuffled loader needs its own
  generator, num_workers has to be zero, and the thread count has to be fixed.
  Otherwise the augmented images change order and the numbers move.
- I would not compare 0.81 on train against 0.72 on eval as a before/after.
  They are different sets. What the chart shows is behavior, not a score.

The code, both JSON files with all 20 epochs, and the script that draws the
charts are here:
https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8

#mlzoomcamp @AlexeyGrigorev @DataTalksClub
```
