---
revised: false
tag: Deep Learning Basics
aliases:
publish: true
slug: training-hyperparameters
title: "Training a Neural Network: The Choices You Have to Make"
description: "Optimizer, learning rate and schedule, loss, batch size, epochs, precision, multi-GPU, gradient clipping and checkpoint selection: the popular options for each, and when you'd pick which."
topic: dl-foundations
subtopics:
  - optimization
  - mixed precision
  - DDP
  - PyTorch Lightning
type: cheatsheet
priority: core
date: 2026-12-06
image: /thumbnails/training-hyperparameters.png
---

Once the model and the data exist, a training run still needs about a dozen decisions before
the first step. Most have a sensible default, and knowing *why* the default is what it is
tells you when to leave it.

Each section below gives the popular options and when you'd pick each. As a running
example, I use the setup of my
[document image denoising](/blog/document-image-denoising) project: a small U-Net trained
with PyTorch Lightning on two T4 GPUs.

## Quick reference

| Choice | Safe default | Denoising project |
|---|---|---|
| Optimizer | AdamW | Adam |
| Learning rate | 1e-3 (Adam, from scratch), 1e-5 to 5e-5 (fine-tuning transformers) | 1e-3 |
| Schedule | linear warmup + cosine decay | none (constant) |
| Weight decay | 0.01 to 0.1 with AdamW, not on biases and norm layers | none |
| Loss | follows the task: cross-entropy, MSE / L1, Dice, … | MSE |
| Batch size | the largest that fits and keeps the GPU busy | 8 per GPU × 2 = 16 |
| Epochs | enough for the validation metric to plateau, with early stopping | 10 |
| Precision | `bf16-mixed` if the GPU supports it, else `16-mixed` | `16-mixed` |
| Multi-GPU | DDP | DDP + SyncBatchNorm |
| Gradient clipping | by global norm, max 1.0 | by value, ±1.0 |
| Checkpoint selection | best value of the metric you actually care about, on validation | best validation PSNR |

## 1. Optimizer

The optimizer decides how gradients turn into weight updates.

- **Adam:** keeps a running average of each parameter's gradient (momentum) and of its
  squared gradient, and divides one by the square root of the other. Every parameter
  gets its own effective step size, so it trains well with little tuning. The default
  choice for most problems.
- **AdamW:** Adam with *decoupled* weight decay. Plain Adam applies L2 regularisation
  through the gradient, where the adaptive scaling weakens it for parameters with large
  gradients; AdamW shrinks the weights directly. Standard for transformers, and the
  better default whenever you use weight decay (typical values 0.01 to 0.1).
- **SGD with momentum (0.9):** fewer moving parts, and for CNN image classification it
  often generalises slightly better than Adam when well tuned. It needs a higher
  learning rate and a schedule, and is more sensitive to both. The classic ResNet recipe.
- **Newer options** (Lion, Muon, Adafactor) save memory or speed up large-scale
  training. Worth knowing they exist; rarely the first thing to try.

**Pick:** AdamW unless you're reproducing a recipe that says otherwise. For the denoising
U-Net, plain Adam at its default settings was enough.

## 2. Learning rate

The single most important number. Too high and the loss oscillates or diverges to NaN;
too low and training crawls and can stall in a poor solution.

- **1e-3 for Adam from scratch:** the default from the Adam paper, and it works
  surprisingly often. 3e-4 is the other common pick, slightly safer.
- **1e-5 to 5e-5 when fine-tuning a pretrained transformer:** the weights are already
  good; a large step would destroy what pretraining learned.
- **0.1 for SGD** on ImageNet-style training at batch size 256, scaled linearly with the
  batch size (see §6).

**How to find it without guessing:** the *learning-rate range test*. Train for a few
hundred steps while increasing the learning rate exponentially, plot loss against
learning rate, and pick a value a bit below where the loss falls fastest. Lightning has
this built in (`Tuner.lr_find`).

## 3. Learning-rate schedule

How the learning rate changes during training. A large rate early makes fast progress;
a small rate late lets the weights settle into a minimum instead of bouncing around it.

![[learning-rate-schedules.png]]

- **Constant:** simplest, and fine for short runs or when comparing architectures,
  because it removes one variable. The denoising ablation used it for that reason.
- **Step decay:** divide by 10 at fixed epochs (e.g. 30, 60 and 80 of 90). The classic
  ResNet schedule; requires choosing the milestones.
- **Linear warmup + cosine decay:** ramp up from near zero over the first few percent
  of steps, then follow a half cosine down to near zero. **Today's most common default.**
  Warmup matters because early on Adam's running averages are based on few steps and the
  weights are random, so full-size steps can push the model somewhere it never recovers
  from. Essential for transformers and for large batches.
- **One-cycle:** warm up to a high peak, then anneal well below the start. Often reaches
  a given accuracy in fewer epochs.
- **Warmup-stable-decay:** warm up, hold constant for most of the run, decay quickly at
  the end. Popular in LLM pretraining because you can extend a run, or branch off a
  decayed checkpoint, without committing to the total length in advance.
- **Reduce on plateau:** cut the rate when the validation metric stops improving.
  Adapts to the run but makes results depend on noisy validation curves.

**Pick:** warmup + cosine when you know the training length; constant when you're
comparing models and want fewer moving parts.

## 4. Weight decay

Weight decay pulls every weight a little towards zero at each step, in addition to the
gradient update. Networks with smaller weights tend to compute smoother functions, which
overfit less. It is the most common regulariser, and one of the few hyperparameters that
is worth tuning after the learning rate.

> 💡 Each step you shrink the weights by a factor that depends on the learning rate and λ: `w ← w · (1 − lr·λ)`.

- **L2 penalty vs decoupled decay.** Adding `λ·‖w‖²` to the loss (L2 regularisation) and
  shrinking the weights directly (`w ← w − lr·λ·w`) are the same thing for SGD. For Adam
  they are not: the L2 gradient goes through Adam's per-parameter scaling, which weakens
  it exactly where gradients are large. That is why AdamW exists (§1). In PyTorch,
  `Adam(weight_decay=…)` is the L2 version and `AdamW(weight_decay=…)` the decoupled one.
- **Typical values:** 0.01 to 0.1 with AdamW (0.1 is common for transformer
  pretraining, 0.05 for vision transformers); 1e-4 to 5e-4 with SGD (1e-4 in the classic
  ImageNet ResNet recipe, 5e-4 on CIFAR). The values differ because decoupled decay is
  multiplied by the learning rate, and AdamW's learning rates are much smaller.
- **Defaults to know:** PyTorch's `Adam` has `weight_decay=0`, `AdamW` has `0.01`. So
  switching from one to the other silently turns weight decay on.
- **Exclude biases and normalisation parameters** (BatchNorm / LayerNorm scale and
  shift). They are few, they don't cause overfitting, and shrinking them only gets in the
  way. Most transformer recipes do this with two parameter groups:

```python
# conv / linear weights get decay; biases and norm-layer parameters don't
decay = [p for p in model.parameters() if p.ndim >= 2]
no_decay = [p for p in model.parameters() if p.ndim < 2]
optimizer = torch.optim.AdamW(
    [
        {"params": decay, "weight_decay": 0.05},
        {"params": no_decay, "weight_decay": 0.0},
    ],
    lr=1e-3,
)
```

- **Other regularisers it combines with:** data augmentation (usually the strongest),
  dropout, label smoothing (§5) and early stopping (§7).

**Pick:** AdamW with 0.05 as a first guess, biases and norm layers excluded; search
roughly 0.01 to 0.1 if the model overfits. The denoising project used plain Adam with
PyTorch's default, i.e. no weight decay at all.

## 5. Loss

The loss follows from the task, with a few real choices inside each family.

| Task | Usual loss | Formula (one example) | Why, and alternatives |
|---|---|---|---|
| Classification | cross-entropy | $-\sum_c y_c \log p_c$ | add label smoothing (~0.1) to stop overconfident predictions |
| Imbalanced classification / detection | focal loss | $-(1-p_t)^{\gamma} \log p_t$ | down-weights the many easy examples (e.g. background); $p_t$ is the probability of the true class |
| Regression, image restoration | MSE (L2) | $(y-\hat{y})^2$ | PSNR is computed from MSE, so lower MSE means higher PSNR |
| | L1 | $\lvert y-\hat{y} \rvert$ | less sensitive to outliers; in image restoration it tends to give sharper results than MSE |
| | Huber | $\tfrac{1}{2}e^2$ if $\lvert e \rvert \le \delta$, else $\delta(\lvert e \rvert - \tfrac{1}{2}\delta)$, with $e = y-\hat{y}$ | MSE for small errors, L1 for large ones |
| Segmentation | cross-entropy + Dice | Dice: $1-\frac{2\sum_i p_i g_i}{\sum_i p_i + \sum_i g_i}$ | Dice optimises region overlap directly and copes with small objects; $g_i$ is the ground-truth mask |
| Perceptual quality | SSIM, perceptual (VGG feature) loss | $1-\mathrm{SSIM}(\hat{y}, y)$; $\lVert \phi(\hat{y})-\phi(y) \rVert^2$ | closer to what a human judges as similar; $\phi$ is a pretrained network's features |

**Why not MSE for everything?** Every loss assumes something about the errors. Minimising
MSE is the best fit when errors are Gaussian noise, and it makes the model predict the
*mean* of the plausible answers. That breaks in common cases:

![[mse-vs-cross-entropy.png]]
*Target 1, prediction $1 - \text{error}$ through a sigmoid. Left: cross-entropy punishes a confident mistake far more than MSE. Right: more importantly, MSE's gradient collapses towards zero exactly when the model is most wrong, while cross-entropy keeps pushing hard.*

- **Classification:** through a sigmoid or softmax, MSE's gradient is multiplied by the
  output's slope $p(1-p)$, which is near zero exactly when the model is confidently
  wrong. With the true class at $p = 0.01$, both losses are clearly high
  (MSE $= 0.98$, cross-entropy $= 4.6$), but the *gradient* with respect to the logit is
  $p - y = -0.99$ for cross-entropy and $2(p - y)\,p(1-p) \approx -0.02$ for MSE: about fifty
  times weaker. MSE is high but flat there: nudging the logit up by 1 (to $p = 0.027$)
  improves cross-entropy by $0.98$ and MSE by only $0.03$, so the model barely learns from
  its worst mistakes.
- **Outliers:** squaring lets one large error outweigh many small ones; L1 and Huber
  grow linearly instead.
- **Several plausible answers:** the mean of two possible edges is half an edge in each
  place, i.e. a blurry image; L1 predicts the median and stays sharper.
- **Imbalance:** a loss averaged over pixels is satisfied by getting the background
  right; Dice and focal loss focus on the rare class.
- **Metric mismatch:** MSE matches PSNR, but not accuracy, IoU or human perception.

**So why would anyone prefer MSE?** Because the weak gradient above is a problem of MSE
*behind a sigmoid*, not of MSE itself.

- **Cross-entropy needs probabilities.** It compares a predicted distribution with a true
  one ("is this a cat?"). It has no meaning for a temperature of 23.4 °C, a price or a
  depth of 2.7 m. Those are regression problems, and MSE or L1 is the natural loss.
- **With a linear output, MSE already corrects gross mistakes harshly:** its gradient is
  $2 \times$ the error, so an error of 10 gets ten times the push of an error of 1.
- **Harsh isn't always good.** Cross-entropy's loss is unbounded, so a *mislabelled*
  example gets pushed harder and harder; that is why label smoothing exists. MSE has the
  same problem with outliers, which is where L1 and Huber come in.
- **It matches the noise and the metric:** MSE is the statistically right loss for
  Gaussian noise, and it optimises exactly what PSNR measures.
- **Targets between 0 and 1** (pixels, like the denoiser's) are the middle case: binary
  cross-entropy accepts soft targets and would correct confidently wrong pixels harder,
  but its optimum isn't PSNR's. The denoiser does pair MSE with a sigmoid output; it
  trains fine in practice, helped by outputs starting near 0.5, where the sigmoid is
  steep.

| Kind of answer | Output layer | Loss |
|---|---|---|
| a category | softmax / sigmoid | cross-entropy |
| a number | linear | MSE / L1 / Huber |

**Sigmoid or softmax?** Both turn raw scores (logits) into probabilities; they answer
different questions.

- **Sigmoid**, $\sigma(z) = \dfrac{1}{1 + e^{-z}}$: one independent yes/no per output, so
  the outputs don't have to sum to 1. Pick it for **binary** problems (spam or not) and
  **multi-label** ones, where several labels can be true at once: a photo can be "beach"
  0.9, "dog" 0.8 and "sunset" 0.1. Loss: binary cross-entropy (`nn.BCEWithLogitsLoss`).
- **Softmax**, $\mathrm{softmax}(z)_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$: a distribution
  over $K$ classes that sums to 1, so the classes compete. Pick it when **exactly one
  class is true**: ImageNet's 1,000 classes, digits, or the class of each pixel in
  semantic segmentation. Loss: cross-entropy (`nn.CrossEntropyLoss`).

For two classes they coincide, $\mathrm{softmax}([z_1, z_2])_1 = \sigma(z_1 - z_2)$, so
binary classification can use either. Both PyTorch losses take the raw logits and apply
the sigmoid or softmax internally (more stably), so don't add your own before them.

**Pick:** the loss whose minimum *is* your evaluation metric when one exists. The
denoising project reports PSNR, which is a direct function of MSE, so MSE was the natural
choice.

## 6. Batch size

How many examples go into each gradient estimate.

- **Bigger batches** give smoother gradients and better GPU utilisation, up to the point
  where the GPU is saturated or memory runs out.
- **Smaller batches** add gradient noise, which acts as a mild regulariser and sometimes
  generalises better.
- **Linear scaling rule:** if you multiply the batch size by k, multiply the learning rate
  by k too (with warmup). It holds well up to a few thousand examples per batch.
- **Gradient accumulation:** sum gradients over several small batches before each update,
  to simulate a batch that doesn't fit in memory.
- **BatchNorm needs enough examples per batch** to estimate means and variances, roughly
  16 or more. Below that, use SyncBatchNorm across GPUs (§9) or switch to
  GroupNorm / LayerNorm.

**Pick:** the largest power of two that fits with headroom, then tune the learning rate
for it. The denoising project ran 8 crops per GPU on two GPUs; SyncBatchNorm makes
BatchNorm see the full 16.

## 7. Number of epochs

How long to train.

- **Think in steps, not epochs**, when comparing setups: an epoch's length changes with
  dataset and batch size, the number of updates is what matters.
- **Train until the validation metric plateaus**, and use **early stopping** (stop after N
  evaluations without improvement) to avoid wasting compute.
- **Typical ranges:** about 90 epochs for classic ImageNet training, 2 to 5 for
  fine-tuning a pretrained model, about 1 pass over the data for LLM pretraining.
- With a decaying schedule (§3), the length is part of the schedule: cosine needs to know
  the total number of steps up front.

**Pick:** a fixed budget when comparing models (every denoising variant got exactly 10
epochs, about 28k steps), early stopping when you just want the best model.

## 8. Numerical precision

What number format the GPU computes in. Lower precision is faster and uses less memory.

- **`32` (fp32):** full precision. Safe, slowest.
- **`16-mixed` (fp16 + loss scaling):** most operations run in 16-bit floats, while
  weights and numerically sensitive operations stay in fp32. fp16 can't represent very
  small numbers, so small gradients would round to zero. *Loss scaling* multiplies the
  loss by a large factor before the backward pass, so gradients stay representable, then
  divides them back before the update. PyTorch's `GradScaler` does this, adjusting the
  factor whenever it detects overflow. On the denoising project's T4s, `16-mixed` gave
  about 2.7× the throughput of fp32.
- **`bf16-mixed`:** bfloat16 has the same exponent range as fp32, just less precision,
  so gradients don't underflow and **no loss scaling is needed**. The best default on
  GPUs that support it (NVIDIA Ampere / A100 and newer, TPUs). The T4 doesn't, which is
  why the denoising project used fp16.
- **fp8:** on H100-class GPUs, mainly for training large transformers.

**Pick:** `bf16-mixed` if your hardware has it, `16-mixed` otherwise, fp32 only to rule
precision out while debugging.

## 9. Multi-GPU training

- **DDP (Distributed Data Parallel):** the default. Each GPU holds a full copy of the
  model and processes a different slice of the batch; after the backward pass the
  gradients are averaged across GPUs (all-reduce), so every copy takes the same step.
  Effective batch = per-GPU batch × number of GPUs × accumulation steps.
- **SyncBatchNorm:** with DDP, BatchNorm normally computes statistics on each GPU's slice
  only. SyncBatchNorm computes them over the global batch, which matters when the
  per-GPU batch is small.
- **FSDP / DeepSpeed ZeRO:** shard the weights, gradients and optimizer state across
  GPUs instead of copying them. For models too big for one GPU's memory.
- **Tensor and pipeline parallelism:** split individual layers, or groups of layers,
  across GPUs. Only for very large models.
- **Avoid `nn.DataParallel`:** the old single-process version; slower than DDP.

**Pick:** DDP (in Lightning, `strategy="ddp"`), and move to FSDP only when the model
doesn't fit.

## 10. Gradient clipping

**A training-loop setting, not part of the architecture.** It runs between the backward
pass and the optimizer step and limits how large the gradients can be, so a single bad
batch can't throw the weights far away. In Lightning it's two `Trainer` arguments,
`gradient_clip_val` and `gradient_clip_algorithm`; in plain PyTorch, one call before
`optimizer.step()`:

```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

- **By norm** (the usual default, typically max 1.0): computes one norm over *all*
  gradients and, if it exceeds the limit, scales them all down by the same factor. The
  direction of the update is preserved. Standard for transformers and RNNs.
- **By value:** clips each gradient element to a range such as ±1.0, independently.
  Changes the update's direction, but keeps a problem local. In the denoising project,
  one non-finite gradient made the global norm NaN, and norm clipping then wrote NaN into
  every weight in one step. Clipping by value kept the fault contained
  ([details](/blog/document-image-denoising)).

**The architectural side:** what makes gradients well-behaved in the first place is in
the model: normalisation layers, residual connections, careful initialisation, bounded
output heads. Clipping is the safety net on top, not a fix for an unstable architecture.

## 11. Checkpoint selection

Which saved weights you keep and report.

- **Monitor the metric you actually care about, on the validation set:** PSNR for
  restoration, mAP for detection, mIoU for segmentation, accuracy or F1 for
  classification. Validation loss is a fallback when no task metric exists. The
  denoising project kept the checkpoint with the best validation PSNR.
- **Keep the last checkpoint too,** for resuming an interrupted run: it holds the
  optimizer state and the schedule position, which the best one may not.
- **Never select on the test set.** Picking the best of many checkpoints is itself a
  form of fitting; the test set stays untouched until the final report.
- **Optional: EMA weights.** Keep an exponential moving average of the weights during
  training and evaluate that; it is often slightly better and less noisy than any single
  checkpoint.

In Lightning:

```python
ModelCheckpoint(monitor="val_psnr", mode="max", save_top_k=1, save_last=True)
```
