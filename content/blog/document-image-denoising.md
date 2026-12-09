---
revised: false
tag: Computer Vision, Deep Learning Basics
aliases:
publish: true
slug: document-image-denoising
title: "Document Image Denoising: Architecture Ablations, int8 Quantization, and CPU Deployment"
description: "Six CNN variants for restoring degraded document scans, compared under a controlled protocol: skip connections vs. residual learning vs. width, int8 static quantization with bootstrap confidence intervals, and a 104MB torch-free CPU inference image."
topic: computer-vision
subtopics:
  - PyTorch Lightning
  - quantization
  - ONNX
  - DDP
  - Weights & Biases
  - Docker
type: project
priority: core
date: 2026-10-11
image: /thumbnails/document-denoising-card.png
---

## Summary

I trained six convolutional models to restore degraded document images (JPEG
compression artifacts, blur, sensor noise), all under one fixed protocol: same data,
same degradation distribution, same seed, same evaluation set. The models differ in one
design choice at a time. The main findings:

- **Skip connections dominate.** Removing them costs 2.05 dB. Cutting width to 25% of
  the parameters costs 0.22 dB.
- **Residual learning speeds up early convergence but doesn't raise the final PSNR**
  at a 10-epoch budget.
- **Static int8 quantization is close to free:** −0.002 to −0.14 dB (bootstrap 95%
  CIs), ~4× smaller files, ~15–20% lower CPU latency for most variants.

The deployable artifact is a 104MB Docker image with no PyTorch in it. It denoises a
full 1100×1575 page on CPU in about 2 seconds.

Code: [github.com/jere1882/DocDenoising](https://github.com/jere1882/DocDenoising) ·
Weights: [Hugging Face](https://huggingface.co/jere1882/document-image-denoising) ·
Data: [50k crops](https://www.kaggle.com/datasets/jeremiasrodriguez/document-crops-50k)

![[doc-denoising-crop-comparison.png]]
*Degraded input / model output / clean target for the held-out crop with the largest
measured gain (+18.2 dB). The page is real (from the held-out split); the degradation is
the synthetic pipeline described below.*

## 1. Task

Input: a degraded image of a document page. Output: the clean page. This is
pixel-to-pixel regression, trained with MSE loss and evaluated with PSNR. Degraded scans
are a common pre-processing problem in document pipelines: compression artifacts and
blur hurt both readability and downstream OCR.

## 2. Data and degradation model

**Clean targets.** 50,000 crops of 512×512 px, rendered from a public PDF corpus with
PyMuPDF at 4× scale (~288 DPI). Mostly-blank crops are rejected at extraction time with
thresholds on grayscale mean and standard deviation. Split 90/10 at the file level with a
fixed seed: 45,000 train, 5,000 validation.

**Degraded inputs are synthesized, not stored.** Each clean crop goes through a
three-step stochastic pipeline, applied in order:

| Step | Probability | Parameter range |
|---|---|---|
| Gaussian blur | 0.5 | radius ∈ [0.5, 2.5] px |
| JPEG round-trip | 1.0 | quality ∈ [5, 25] |
| Gaussian noise | 0.7 | σ ∈ [0.01, 0.06] (pixels in [0, 1]) |

- **Training:** fresh random degradation every time a crop is loaded, so the model never
  sees the same input twice. That's free augmentation with no disk cost.
- **Validation:** the degradation is seeded per file (an md5 hash of the filename, which
  is stable across processes, unlike Python's `hash()`). Every model, every epoch and every
  export sees *identical* validation inputs, which makes cross-model comparisons paired.

**Is the task non-trivial?** Before trusting learned numbers, I compared against
classical filters on the same validation set:

| Method | PSNR |
|---|---|
| Identity (no processing) | 24.0 dB |
| Median filter | 23.8 dB |
| Bilateral filter | 25.2 dB |
| Adaptive threshold | 15.8 dB |
| **Best learned model** | **30.3 dB** |

The best classical method improves on the identity baseline by 1.2 dB; the learned
model improves on it by 6.3 dB. Adaptive thresholding is the worst of all, because it
binarizes, while the clean targets are grayscale with anti-aliased text.

## 3. Models

All models are written from scratch in PyTorch, fully convolutional, and share one
building block: `DoubleConv` = (3×3 conv → BatchNorm → ReLU) × 2.

![[doc-denoising-architectures.png]]
*The three architectures. Each box is a `DoubleConv` block; box width grows with the
channel count (c → 8c), box height with spatial resolution, which each 2×2 max-pool halves
and each 2×2 transposed convolution doubles.*

| Model | Design | Params (c=64) |
|---|---|---|
| `unet` | 3-level encoder/decoder with skip connections (concatenation), sigmoid output | 7.70M |
| `plain_encoder_decoder` | identical depth and widths, **no skip connections** | 6.93M |
| `residual_unet` | `unet` body predicting the *noise*; output = clamp(x − tanh(head(·)), 0, 1) | 7.70M |

Design notes:
- **Width** (the number of channels, not the spatial size of the feature maps) is a single
  parameter, `base_channels` (c), and channels double per level (c → 2c → 4c → 8c).
  Params scale ≈ c², so sweeping c over 64, 32, 16 and 8 covers 7.70M → 0.12M parameters.
- **Residual head bounded with tanh.** Input and target pixels are both in [0, 1], so
  the true residual lies in [−1, 1], exactly tanh's range. DnCNN uses an unbounded
  residual output. The bound reduces how often x − n̂ falls into the zero-gradient region
  of the final clamp.
- **Receptive field: 92×92 px**, measured by back-propagating from a single output
  pixel. That's about 1–2 lines of text at this resolution, which is enough to see JPEG
  block structure (8×8) and the shapes of individual glyphs.
- **Input size must be a multiple of 8** (three 2× poolings). Arbitrary page sizes are
  handled by tiling (§6.3).

## 4. Training protocol

| | |
|---|---|
| Optimizer | Adam, lr 1e-3, no schedule |
| Loss | MSE |
| Batch | 8 per GPU × 2 GPUs (NVIDIA T4) = 16 |
| Budget | 10 epochs (~28k steps), single run per configuration, seed 42 |
| Precision | `16-mixed` (fp16 autocast + loss scaling): measured ~2.7× throughput over fp32 |
| Multi-GPU | DDP with SyncBatchNorm: batch statistics are computed over the global batch of 16, not 8 per GPU |
| Stabilization | gradient clipping by **value** (±1.0), not by global norm (see §7) |
| Checkpoint selection | best validation PSNR |

Stack: PyTorch Lightning for the training loop, Hydra for configuration (every
hyperparameter overridable from the CLI, with the resolved config saved per run), and
Weights & Biases for tracking.

## 5. Evaluation protocol

**Global PSNR.** All reported numbers use one PSNR per model, computed from the summed
squared error over all pixels of all 5,000 validation crops:

$$\text{PSNR} = 10 \log_{10} \frac{1}{\frac{1}{N}\sum_{i}(\hat{y}_i - y_i)^2}$$

This is *not* the mean of per-image PSNRs, and the difference is large here. For `unet`
the mean of per-image PSNRs is 33.07 dB against a global PSNR of 30.33 dB. Averaging in
the log domain overweights easy, mostly-white crops, whose individual PSNRs are very
high. The validation PSNR logged during training (the mean of per-batch PSNRs) sits in
between, at 30.9 dB. These three are different quantities, and mixing them across tables is a
common source of inflated claims, so everything below comes from one evaluation script
using the global definition.

**Uncertainty.** For fp32-vs-int8 comparisons I report a paired bootstrap 95% CI
(2,000 resamples of validation images) on the PSNR difference. This captures
evaluation-set sampling noise for a fixed pair of models. It does **not** capture
training-run variance; see §8.

## 6. Results

### 6.1 Architecture and width ablation

| Model | Params | PSNR | Δ vs `unet` |
|---|---|---|---|
| `unet` (c=64) | 7.70M | **30.33 dB** | – |
| `residual_unet` (c=64) | 7.70M | 30.25 dB | −0.08 |
| `residual_unet` (c=32) | 1.93M (25%) | 30.03 dB | −0.30 |
| `residual_unet` (c=16) | 0.48M (6.3%) | 29.22 dB | −1.11 |
| `residual_unet` (c=8) | 0.12M (1.6%) | 27.36 dB | −2.97 |
| `plain_encoder_decoder` (c=64) | 6.93M | 28.28 dB | −2.05 |

**Skip connections matter more than capacity.** With the same depth and nearly the same
parameter count, removing skip connections costs 2.05 dB. That's more than shrinking
`residual_unet` 16× (c=16, −1.03 dB relative to its own c=64). This is consistent with
the nature of the task: the output is nearly the input, and skip connections give the
decoder a direct path to the high-resolution detail that a bottleneck would otherwise
have to carry.

**Residual learning: faster start, same ceiling.** `residual_unet` leads `unet` by
~0.9 dB after epoch 0 (a bounded residual is an easier early target than the whole
image), but finishes 0.08 dB behind. With a single seed per configuration I don't treat
that 0.08 dB as a ranking. The supported conclusion is that residual learning bought no
final-quality advantage here, contrary to the usual expectation.

**Width has a knee.** Going from c=64 to c=32 is nearly free (−0.22 dB for 4× fewer
parameters); c=16 costs ~1 dB; and at c=8 quality breaks (−2.9 dB). For deployment,
c=32 is the practical operating point.

**Budget caveat.** Every model except c=8 reached its best validation PSNR at the last
epoch, so none had converged at 10 epochs. These are comparisons *at a fixed compute
budget*, which is a fair protocol but not a statement about asymptotic quality.

### 6.2 Static int8 quantization

**What quantization does.** A trained network stores its weights, and computes its
activations, as 32-bit floats. Quantization stores them as 8-bit integers instead, using
a linear map per tensor (or per channel): $q = \mathrm{round}(x / s) + z$, so that
$x \approx s\,(q - z)$, with a *scale* $s$ and a *zero point* $z$. The model gets about
4× smaller, and CPUs can run int8 matrix arithmetic faster than fp32. The price is
rounding error, which is what the table below measures.

*Static* quantization fixes the activation ranges ahead of time, from a calibration set;
*dynamic* quantization measures them on every input at run time. Static is faster at
inference, and for convolutional networks it is the usual choice.

> 💡 **Training in 16-mixed and quantizing to int8 are two different steps.** Training ran
> in `16-mixed` (§4): fp16 arithmetic for speed, but the weights themselves are kept in
> fp32, so the checkpoint is fp32. Quantization happens afterwards, for serving on a
> **CPU**, where int8 is the better target than fp16: most CPUs have fast int8 instructions
> but no fast fp16 arithmetic, and int8 is 4× smaller than fp32 instead of 2×. On a GPU,
> fp16 or bf16 inference would be the natural choice instead.

Here is how it's done in this project, step by step (`src/denoising/export/`):

**1. Get a plain PyTorch model out of the training checkpoint.** The Lightning checkpoint
also holds the optimizer state and training logic; inference only needs the backbone,
in eval mode (BatchNorm uses its stored statistics instead of the batch's):

```python
lit = DenoisingLitModule.load_from_checkpoint(ckpt, map_location="cpu")
backbone = lit.model.eval()
```

**2. Export it to ONNX.** ONNX is a framework-neutral file format for the network graph,
which ONNX Runtime can execute without PyTorch. Height and width are declared *dynamic*,
so one file accepts any tile size:

```python
torch.onnx.export(
    backbone, torch.randn(1, 3, 512, 512), "model_fp32.onnx",
    input_names=["noisy"], output_names=["denoised"],
    dynamic_axes={"noisy": {0: "batch", 2: "height", 3: "width"},
                  "denoised": {0: "batch", 2: "height", 3: "width"}},
    opset_version=17,
)
```

Then a parity check: run the same input through PyTorch and through ONNX Runtime and
compare. The largest difference was ~7e-7, i.e. float rounding, so the export is exact.

**3. Prepare calibration data.** To pick each activation's scale and zero point, the
quantizer runs the fp32 model on representative inputs and records the range of every
intermediate tensor. Here that is 500 degraded *training* crops (never the evaluation
crops, which would leak test data into the model), fed through a small reader class:

```python
class CropReader(CalibrationDataReader):
    def __init__(self, arrays):
        self._batches = iter([{"noisy": a} for a in arrays])

    def get_next(self):
        return next(self._batches, None)   # None = no more calibration data
```

**4. Quantize.** One call to ONNX Runtime:

```python
quantize_static(
    "model_fp32.onnx", "model_int8.onnx", CropReader(calib_arrays),
    quant_format=QuantFormat.QDQ,         # insert Quantize/DeQuantize pairs around ops
    per_channel=True,                     # one scale per output channel of each conv
    weight_type=QuantType.QInt8,          # weights: signed, roughly symmetric around 0
    activation_type=QuantType.QUInt8,     # activations after ReLU are ≥ 0: unsigned
)
```

The choices, in short: *QDQ* (ONNX Runtime's default) keeps the original operators and
marks where values are quantized and dequantized, and the runtime fuses those into int8
kernels;
*per-channel* weight scales matter because different conv filters have very different
weight ranges, and one shared scale would waste precision on the small ones; *signed
weights, unsigned activations* matches the data (weights are centred on zero, and
most activations come out of a ReLU, so they are never negative).

**5. Measure what it cost.** Run fp32 and int8 side by side on the evaluation crops and
compare PSNR, with a bootstrap confidence interval over images, plus file size and CPU
latency. The whole pipeline is one command:

```bash
denoising-export --checkpoint outputs/my_run/checkpoints/last.ckpt \
    --clean-dir data/crops/clean --out-dir outputs/my_run/export
```

| Model | Size fp32 → int8 | PSNR fp32 → int8 | Δ int8 (95% CI) | CPU latency fp32 → int8 |
|---|---|---|---|---|
| `unet` c64 | 30.8 → 7.8 MB | 30.33 → 30.24 | −0.091 [−0.098, −0.083] | 288 → 243 ms |
| `residual_unet` c64 | 30.8 → 7.8 MB | 30.25 → 30.18 | −0.070 [−0.075, −0.065] | 286 → 239 ms |
| `residual_unet` c32 | 7.7 → 2.0 MB | 30.03 → 30.00 | −0.032 [−0.035, −0.029] | 90 → 76 ms |
| `residual_unet` c16 | 1.9 → 0.5 MB | 29.22 → 29.22 | −0.002 [−0.009, +0.006] | 44 → 34 ms |
| `residual_unet` c8 | 0.5 → 0.16 MB | 27.36 → 27.23 | −0.137 [−0.142, −0.131] | 18 → 18 ms |
| `plain_enc_dec` c64 | 27.7 → 7.0 MB | 28.28 → 28.20 | −0.080 [−0.084, −0.076] | 239 → 194 ms |

The quantization loss is statistically detectable for every model except c=16, where the
CI includes zero, but it is ≤0.14 dB everywhere. The smallest model has the largest relative
loss and no latency gain: at 18 ms per tile, fixed per-inference overhead dominates the
arithmetic that int8 accelerates.

**Latency methodology.** One 512×512 tile, batch 1, 4 intra-op threads, on an idle
Apple Silicon machine, reported as the median of 30 timed runs after a warm-up call. I
cross-checked three tools: `torch.utils.benchmark` and a `perf_counter` loop agreed
within 2%; ONNX Runtime's own `onnxruntime_perf_test` read ~15% higher than timing the
same session from Python, and I didn't fully resolve why. These are relative numbers
from one machine, not a hardware claim.

### 6.3 Full-page inference

Pages are reflect-padded, cut into overlapping 512×512 tiles (32 px overlap), denoised,
and blended back with a 2D Hann window, so tile seams don't show. Two details:

- **Border correctness.** A Hann window is exactly zero at its endpoints, and at the
  outer page border only one tile covers each pixel, so the blend weight there is
  zero and those pixels come out black. Flooring the window at 1e-3 fixes this. A
  regression test checks that an identity predictor reconstructs a random image
  **pixel-exactly** for single-tile, multi-tile, and smaller-than-one-tile pages.
- **Batching tiles does not help on CPU.** The GPU intuition (amortize launch
  overhead) doesn't carry over. Batch 8 was 38% *slower* than batch 1 for the PyTorch
  backend, and no faster for ONNX Runtime: a single 512×512 tile already saturates the
  cores, and larger batches only add memory traffic. Inference defaults to batch 1.

![[doc-denoising-page46.png]]
*Full-resolution region of a real held-out page (a municipal budget document), degraded
with the synthetic pipeline and restored with tiled inference.*

### 6.4 Serving: a 104 MB Docker image without PyTorch

The inference path depends on the model artifact, not on the training framework.
Tiling is pure numpy, the core package dependencies are numpy, Pillow, ONNX Runtime
and Hydra, and PyTorch is only imported if you ask for the checkpoint backend. The
result is a multi-stage Docker image with the int8 model baked in at build time:

```bash
docker build -t docdenoising .              # --build-arg MODEL=unet_bc64 for another variant
docker run --rm -v "$PWD:/data" docdenoising infer.input=/data/page.png
```

How the Dockerfile keeps it small:

- **Multi-stage build.** A first stage builds the project into a Python wheel; the final
  stage installs only that wheel on `python:3.12-slim`. The wheels are bind-mounted
  rather than copied, so they never become a layer of the final image.
- **No PyTorch.** Inference needs numpy, Pillow, ONNX Runtime and Hydra; PyTorch would
  add about a gigabyte for nothing.
- **Model baked in.** The int8 ONNX file is downloaded from Hugging Face at build time
  (`--build-arg MODEL=...` picks the variant, `residual_unet_bc32` by default), so the
  container runs offline.
- **Non-root user**, and the entrypoint is the inference CLI, so the container behaves
  like a command: mount a folder, pass the page.

The image is 104MB compressed, against ~1GB+ for any image that includes PyTorch. An
1100×1575 page takes ~2 s end to end, including container start-up.

## 7. Case study: diagnosing training divergence

Moving from local fp32 runs with milder degradation to 2-GPU mixed-precision training on
the harder pipeline, runs started diverging to NaN within the first epoch. I ruled out
hypotheses with direct evidence rather than plausibility:

1. **Mixed precision: ruled out.** Lightning's `16-mixed` already instantiates a
   `GradScaler`, and PyTorch's autocast runs `mse_loss` in fp32. (The classic trap is
   `BCELoss`, which doesn't apply here.)
2. **Data: ruled out.** All 50,000 crops went through the actual degradation
   pipeline: zero non-finite values, no degenerate images.
3. **Gradient clipping: a real failure mode, found.** A failed checkpoint had **64 of 71
   tensors NaN simultaneously**, including plain conv weights. That pattern points to
   Lightning's default clipping by *global norm*: ‖g‖ = √Σg², so one non-finite
   gradient anywhere makes the norm NaN, and the shared rescale factor writes NaN into
   every parameter in a single step. Clipping by *value* treats each parameter
   independently, which keeps a fault local and diagnosable.

Two architecture details were corrected during the same review: BatchNorm moved
to the canonical per-conv Conv → BN → ReLU position (it had been a single BN after
two Conv → ReLU pairs), and the residual head was given the tanh bound. SyncBatchNorm
was enabled for the 2-GPU setup.

**Honest attribution:** stable training came with the *combination* of these changes,
and I didn't run the ablation that would isolate a single root cause. What the evidence
does establish is the norm-clipping propagation mechanism, which is worth knowing on its
own: under global-norm clipping, one bad gradient corrupts the entire model at once.

## 8. Limitations and threats to validity

- **One seed per configuration.** Differences below ~0.1 dB (`unet` vs `residual_unet`)
  are not resolved. The bootstrap CIs cover evaluation sampling, not training variance.
- **Synthetic degradation.** The model is trained and evaluated on one parametric
  degradation family. Real scans add bleed-through, skew, uneven illumination and
  scanner-specific noise; performance under that distribution shift is untested.
- **PSNR only.** No SSIM/LPIPS, and, more relevant for documents, no downstream OCR
  accuracy. PSNR rewards the dominant white background; a metric weighted toward text
  pixels, or a character error rate, would track usefulness better.
- **Fixed, short budget.** Models were still improving at 10 epochs, and rankings could
  change with longer training or a learning-rate schedule.
- **Selected examples.** The figures show the crops with the *largest* measured gain,
  chosen to illustrate the method, not to represent typical performance. The typical
  case is in the tables.
- **Latency on one machine,** CPU only.

## 9. Reproducing

```bash
pip install -e ".[train]"
denoising-extract-crops --pdf-dir pdfs/ --output-dir data/crops --scale 4.0
denoising-train model=residual_unet model.backbone_cfg.base_channels=32 \
    trainer.devices=2 +trainer.strategy=ddp +trainer.sync_batchnorm=true \
    +trainer.precision=16-mixed trainer.max_epochs=10
denoising-export --checkpoint <run>/checkpoints/last.ckpt \
    --clean-dir data/crops/clean --out-dir <run>/export     # ONNX fp32 + int8 + report.json
```

The export step writes the global PSNR, bootstrap CIs and file sizes for each model to
`report.json`; the quality and size numbers in §6 come from those reports. The latency
column comes from the dedicated, cross-checked benchmark runs described in §6.2 (idle
machine), not from the export's built-in timing.
