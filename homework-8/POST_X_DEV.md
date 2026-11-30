# Learning in Public - drafts (DO NOT PUBLISH without explicit approval)

English, human voice. The X draft tells what happened to me, not a list of metrics.

---

## X - final draft (275 weighted characters, fits X)

> HW8 #mlzoomcamp: 0.94 train accuracy and I was feeling good. Then 0.65 on the held-out set. It had memorized the images.
>
> The fix was harder inputs, not a bigger model. Rotations, crops, flips. The curves came together.
>
> https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8
> @AlexeyGrigorev @DataTalksClub

Asset: `assets/hw8_summary.png`, with alt text.

---

## DEV - article (cover: `assets/training_curves.png`)

Title: `HW8 of #mlzoomcamp: my model memorized the answers`

Tags: `mlzoomcamp`, `machinelearning`, `pytorch`, `python`

```markdown
I finished module 8 of ML Zoomcamp and I want to write down what actually
happened, because it changed how I look at training accuracy.

![Loss and accuracy curves](https://raw.githubusercontent.com/marcos-Nieves-24/machine-learning-zoomcamp/feat/hw8-deep-learning/homework-8/assets/training_curves.png)

I trained a small PyTorch classifier to tell curly from straight hair by the
sound of the buzz. The homework pins the dataset, the split, the architecture
and the seed, so there is not much to tune. You just watch what happens.

At first I thought I was doing great. Training accuracy went up to 0.94. Then I
looked at the held-out set: 0.65. The model had memorized the training images
instead of learning anything useful. Evaluation loss was going up, not down.

I did not change the model. I did not change the optimizer. I changed the
training images: rotations, random crops, horizontal flips. Training accuracy
dropped to about 0.72, and at first that felt like a step backwards. But the
model was seeing harder pictures now. The important part is that the train and
eval curves came together.

Two things I will keep:

- A high training number is not the finish line. It can be the moment your
  model stopped learning and started memorizing.
- Reproducibility is more than `seed = 42`. The shuffled loader needs its own
  generator, `num_workers=0`, and fixed threads, or the augmented images change
  order and the numbers move around.

The code, both history JSON files with all 20 epochs, and the script that draws
the charts are here:
https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8

#mlzoomcamp @AlexeyGrigorev @DataTalksClub
```
