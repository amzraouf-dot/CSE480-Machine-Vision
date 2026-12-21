# Milestone 2 — final classifier random search protocol

## Architecture selection

The best initial VAL accuracies (same 736 images) were ResNet-50
94.7011%, Swin-Tiny 95.3804%, ConvNeXt-Tiny 96.6033% (711/736).
ConvNeXt-Tiny trial 06 is the initial reference: LR 5e-5, WD 1e-4,
best epoch 8, macro-F1 96.6194%. Its verified checkpoint SHA-256 is
7a8bacb08086951426377b9c841419d3cdf187381bca04877e2e0e3554617a4a.
The initial experiments used different hardware; timings are not directly comparable.

## Search design (predeclared, no outcomes yet)

Thirty independent random draws (seed 20261222), with training seed 42.
The following six dimensions are jointly sampled:

- Initial LR: log-uniform 2e-5 to 1e-4.
- Weight decay: log-uniform 1e-5 to 1e-2.
- Physical training batch size: 8, 16, 32.
- Head dropout: 0, 0.1, 0.2, after flatten and before the final linear layer.
- Label smoothing: 0, 0.05, 0.1 (TRAIN only; VAL CE remains unsmoothed).
- Augmentation strength: 0.5, 1, 1.5 times rotation and color-jitter amplitudes;
  horizontal flip remains 0.5.

AdamW is held fixed to preserve the initial optimization approach; augmentation
strength is explored instead of switching optimizers. Other constants:
20 epochs maximum, patience 5 (strict VAL accuracy improvement), cosine
annealing T_max=20 eta_min=1e-6, 224x224, ImageNet normalization, full
fine-tuning, ImageNet-1K V1 starting weights for every trial, strict FP32
(TF32 disabled), TRAIN 2944, VAL 736. TEST index file is hashed solely for
integrity. The trainer never instantiates the TEST dataset.

Select earliest epoch at a trial's highest VAL accuracy. Across completed
trials and initial reference, select highest correct count then macro-F1;
exact ties retain the initial reference or earlier trial. No comparison of
inference latency across hardware as a tie-breaker. The winner is provisional
until all planned attempts have terminal statuses. No TEST evaluation here.

## Operation / cost / recovery

Run notebooks/convnext_final_random_search.ipynb on a GPU. Start with one
trial; rerun training cell to continue. Progress and all selected trial
weights are saved under the Drive project results/convnext_random_search.
Each epoch's recovery checkpoint is atomic and contains optimizer, scheduler,
seed states and best weights. It is removed only after all per-trial output
artifacts and summary are saved. Retains each completed trial's best
weights (approximately 3.2 GiB total for 30; plus roughly 0.5 GiB of active
recovery state). Resume needs matching GPU/software/code identity. A recorded
CUDA OOM is a failed trial, not a silently altered batch size; inspect before
continuing. Other exceptions stop immediately. Never run simultaneous sessions
against one output directory. Estimate 30 trials may require roughly 10–15+
GPU hours on a T4, depending on early stopping and batch size; not a guarantee.

Output includes trial-by-trial results, fixed validation inference batch
size 16, forward-only synchronized timings, all per-trial histories,
validation labels/predictions/confusion matrices, curves, parameter counts,
weight sizes, artifact hashes, and aggregate accuracy-vs-hyperparameter and
cost plots. Epoch timing excludes checkpoint writes, setup and final VAL
evaluation. Export evidence ZIP (without weights) to the repository; share
original checkpoint separately and freeze configuration before final TEST.

Local tests cover manifest stability, search space coverage, selection and
saved-output audit. GPU execution must be validated in Colab.
