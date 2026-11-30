# LinkedIn draft — HW8 (DO NOT PUBLISH without explicit approval)

Account: uni.biotech.24@gmail.com (Marcos). Asset: `assets/training_curves.png`
(the chart you already approved).

---

I finished module 8 of ML Zoomcamp and I want to write down what actually
happened, because it changed how I look at training accuracy.

I trained a small PyTorch classifier that tells curly from straight hair by the
sound of the buzz. The homework pins the dataset, the split, the architecture
and the seed, so there is not much to tune. You just watch what happens.

At first I thought I was doing great. Training accuracy went up to 0.94. Then I
looked at the held-out set: 0.65. The model had memorized the training images
instead of learning anything useful.

I did not change the model. I did not change the optimizer. I changed the
training images: rotations, random crops, horizontal flips. Training accuracy
dropped to about 0.72, which felt like a step backwards at first. But the model
was seeing harder pictures now, and the train and eval curves came together.

Two things I will keep:

- A high training number is not the finish line. Sometimes it is the moment
  your model stopped learning and started memorizing.
- Reproducibility is more than `seed = 42`. The shuffled loader needs its own
  generator, num_workers = 0, and fixed threads, or the numbers move around.

Code and the full 20-epoch history:
https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8

#mlzoomcamp @Alexey Grigorev @DataTalksClub
