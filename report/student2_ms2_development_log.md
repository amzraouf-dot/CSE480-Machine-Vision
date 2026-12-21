# CSE480 Machine Vision - Milestone 2
## Student 2 Development Log

**Project:** Oxford-IIIT Pet Breed Classification  
**Student:** Student 2  
**Development branch:** m2-student2-swin-tiny  
**Last updated:** 21 December 2026  
**Status:** Swin-Tiny initial experiments completed.

## 1. Responsibilities

Student 2 is responsible for:

- Implementing and fine-tuning the Swin-Tiny classifier.
- Following the shared classification training protocol.
- Conducting eight initial hyperparameter trials.
- Selecting the best Swin-Tiny configuration using validation performance.
- Recording classification performance and computational costs.
- Preparing architecture documentation and experimental figures.
- Comparing Swin-Tiny, ResNet-50 and ConvNeXt-Tiny.
- Performing additional random-search tuning on the winning architecture.

The cross-architecture comparison and additional tuning remain pending.

## 2. Environment setup

Training was performed locally using VS Code, Windows PowerShell,
Python and a virtual environment (.venv).

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | Approximately 8 GiB |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| CUDA build | 12.6 |
| Training precision | FP32 |
| Random seed | 42 |

The initial PyTorch installation was CPU-only. It was replaced
with a CUDA-enabled installation.

CUDA availability and GPU computation were verified before training.

A smoke test confirmed:

- Input batch shape: (16, 3, 224, 224).
- Label shape: (16,).
- Output logits shape: (16, 37).
- Successful forward and backward passes.
- Peak allocated GPU memory: approximately 1822.84 MiB
  during the smoke test.

The smoke test memory measurement does not represent the full
training process, including optimizer states.

Exact Python version, additional dependency versions and the
training Git commit remain pending documentation.

## 3. Dataset and split preservation

The original Milestone 1 dataset splits were reused without
regenerating or modifying the split indices.

| Split | Images |
|---|---:|
| TRAIN | 2944 |
| VAL | 736 |
| TEST | 3669 |
| Total | 7349 |

Number of breed classes: 37.

Saved split files:

- splits/train_indices.npy
- splits/val_indices.npy
- splits/test_indices.npy

TRAIN and VAL are disjoint subsets of the official trainval
partition. The official TEST partition remains unchanged.

All eight experiments reported identical split SHA256 hashes.

TEST was not evaluated during the initial hyperparameter trials.

## 4. Shared implementation

The existing team classification pipeline was reused rather
than introducing an independent training implementation.

Relevant source files:

- src/milestone2/classification/ms2_shared.py
- src/milestone2/classification/train_ms2_classifier_trials.py
- src/milestone2/classification/train_ms2_classifier_resume.py
- src/milestone2/classification/evaluate_ms2_classifier.py

The shared module provides dataset loading, transformations,
seed initialization and model construction.

The trial training script supports configurable learning rate,
weight decay, validation-based checkpoint selection and
recoverable epoch checkpoints.

All eight trials reported matching training and shared source
code hashes.

## 5. Swin-Tiny architecture

The model uses torchvision Swin-Tiny with ImageNet-1K V1
pretrained weights.

The original ImageNet classification head is replaced by a
new linear layer with 768 input features and 37 output logits.

All model parameters are trainable.

| Component | Output dimensions | Blocks | Heads |
|---|---|---:|---:|
| Input | 3 x 224 x 224 | - | - |
| Patch embedding | 56 x 56 x 96 | - | - |
| Stage 1 | 56 x 56 x 96 | 2 | 3 |
| Patch merging 1 | 28 x 28 x 192 | - | - |
| Stage 2 | 28 x 28 x 192 | 2 | 6 |
| Patch merging 2 | 14 x 14 x 384 | - | - |
| Stage 3 | 14 x 14 x 384 | 6 | 12 |
| Patch merging 3 | 7 x 7 x 768 | - | - |
| Stage 4 | 7 x 7 x 768 | 2 | 24 |
| Layer normalization | 7 x 7 x 768 | - | - |
| Global average pooling | 768 x 1 x 1 | - | - |
| Flatten | 768 | - | - |
| Linear head | 37 | - | - |

Additional architecture properties:

- Patch embedding kernel: 4 x 4.
- Patch embedding stride: 4.
- Attention window: 7 x 7.
- Total transformer blocks: 12.
- Total parameters: 27,547,807.
- Trainable parameters: 27,547,807.
- Frozen parameters: 0.
- Fine-tuning strategy: full fine-tuning.
- Saved weights size: approximately 105.36 MiB.

Architecture figure:

results/ms2/classification/swin_tiny/swin_tiny_architecture.png

## 6. Shared training protocol

| Setting | Configuration |
|---|---|
| Input resolution | 224 x 224 |
| Batch size | 16 |
| Loss | CrossEntropyLoss |
| Label smoothing | 0 |
| Optimizer | AdamW |
| AdamW betas | (0.9, 0.999) |
| AdamW epsilon | 1e-8 |
| Baseline learning rate | 1e-4 |
| Baseline weight decay | 1e-4 |
| Maximum epochs | 20 |
| Scheduler | CosineAnnealingLR |
| Scheduler T_max | 20 |
| Scheduler eta_min | 1e-6 |
| Early stopping patience | 5 epochs |
| Selection metric | Validation accuracy |
| Precision | FP32 |
| Gradient accumulation | None |
| Random seed | 42 |

The scheduler is stepped once per epoch.

The best checkpoint is updated only when validation accuracy
strictly improves. The earliest checkpoint is retained on ties.

Each initial trial starts independently from ImageNet pretrained
weights with a newly initialized classification head.

### TRAIN transformations

Applied in the following order:

1. Resize to 224 x 224 using bilinear interpolation.
2. Random horizontal flip with probability 0.5.
3. Random rotation of +/-10 degrees using bilinear interpolation
   and fill value 0.
4. Color jitter: brightness 0.1, contrast 0.1,
   saturation 0.1 and hue 0.02.
5. Convert to tensor.
6. ImageNet normalization.

Normalization mean: [0.485, 0.456, 0.406].

Normalization standard deviation: [0.229, 0.224, 0.225].

VAL and TEST transformations contain only deterministic resize,
tensor conversion and ImageNet normalization.

TRAIN is shuffled. VAL and TEST are not shuffled.
Incomplete batches are retained.

## 7. Initial hyperparameter experiments

Eight independent trials were completed on the same local GPU.

Only the initial learning rate and weight decay were varied.

| Trial | LR | WD | Best VAL accuracy (%) | Macro-F1 (%) | Best epoch | Completed epochs | Training seconds |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | 1e-4 | 1e-4 | 94.7011 | 94.7725 | 12 | 17 | 882.46 |
| 2 | 3e-5 | 1e-4 | 95.2446 | 95.2929 | 13 | 18 | 915.61 |
| 3 | 3e-4 | 1e-4 | 93.8859 | 93.9238 | 13 | 18 | 869.62 |
| 4 | 1e-4 | 1e-3 | 94.2935 | 94.3326 | 17 | 20 | 967.88 |
| 5 | 1e-5 | 1e-4 | 94.4293 | 94.5009 | 10 | 15 | 726.44 |
| 6 | 5e-5 | 1e-4 | 95.3804 | 95.4170 | 15 | 20 | 1045.36 |
| 7 | 3e-5 | 1e-3 | 95.2446 | 95.2929 | 13 | 18 | 878.72 |
| 8 | 3e-5 | 1e-5 | 95.2446 | 95.2929 | 13 | 18 | 878.05 |

Total completed epochs: 144.

Total recorded training time: approximately 1 hour 59 minutes
and 24 seconds.

The consolidated CSV was generated directly from the saved
JSON summaries and includes full-precision metrics and
checkpoint SHA256 hashes.

results/ms2/classification/swin_tiny/trials_summary.csv

## 8. Experimental analysis

### Learning rate

The highest validation accuracy was achieved with a learning
rate of 5e-5.

The high learning rate of 3e-4 produced the lowest validation
accuracy and more variable early validation performance.

The very low learning rate of 1e-5 produced slower initial
learning and did not outperform the baseline.

The results suggest that moderate learning rates provide
a better balance for this particular fine-tuning protocol.

### Weight decay

Increasing weight decay from 1e-4 to 1e-3 at the baseline
learning rate reduced validation accuracy.

At a learning rate of 3e-5, Trials 2, 7 and 8 achieved the
same validation accuracy.

### Generalization

Training accuracy approached 100% in several trials while
validation accuracy remained lower.

This indicates a generalization gap. Validation-based
checkpoint selection and early stopping were used to limit
the impact of continued training.

These observations are limited to the tested configurations
and a single random seed. Statistical superiority across
multiple seeds has not been established.

## 9. Selected Swin-Tiny configuration

Trial 6 was selected using the highest validation accuracy.

| Metric | Selected result |
|---|---|
| Learning rate | 5e-5 |
| Weight decay | 1e-4 |
| Best epoch | 15 |
| Completed epochs | 20 |
| Validation accuracy | 95.3804% |
| Validation macro-F1 | 95.4170% |
| Correct validation predictions | 702 / 736 |
| Training time | 1045.3589 seconds |
| Validation inference time | 2.5357 ms/image |
| Total parameters | 27,547,807 |
| Trainable parameters | 27,547,807 |
| Weights size | 105.3591 MiB |

The selected configuration improves upon the baseline by
approximately 0.6793 percentage points, equivalent to five
additional correctly classified validation images.

Selected checkpoint:

results/ms2/classification/swin_tiny/trials/trial_06_moderate_lr/best_weights.pt

This is the best Swin-Tiny configuration among the eight
initial trials, not necessarily the best overall architecture.

## 10. Computational cost

Training time is the sum of completed epoch wall times,
including training, validation and best-weight copying.

It excludes checkpoint file writing, setup, downtime and
the final validation evaluation.

Inference time measures the synchronized GPU forward pass
with input data already resident on the device.

The measurement excludes model loading and data transfer.

The accuracy versus training cost figure compares all eight
Swin-Tiny trials on the same RTX 4060 Laptop GPU.

results/ms2/classification/swin_tiny/accuracy_vs_training_cost.png

Training and inference measurements obtained on different
GPU models must not be interpreted as directly comparable
architecture efficiency measurements.

## 11. Technical challenges and solutions

### CPU-only PyTorch

Issue: The original PyTorch installation did not support CUDA.

Solution: Installed the CUDA-enabled PyTorch and torchvision
packages and verified GPU execution.

### Module import error

Issue: Running the classification scripts using Python's
module invocation produced ModuleNotFoundError for ms2_shared.

Solution: Executed the existing training script directly
from the repository root.

No shared source code modifications were necessary.

### Recoverable training

Each trial saves latest_checkpoint.pt after every completed
epoch and best_weights.pt when validation accuracy improves.

Recoverable checkpoints preserve model, optimizer, scheduler,
training history and random number generator states.

### Identical checkpoints in Trials 2 and 8

Trials 2 and 8 reported identical epoch metrics and identical
best checkpoint SHA256 hashes despite different weight decay
settings.

A numerical precision experiment evaluated the FP32
representation of the AdamW decay multiplier:

    1 - learning_rate * weight_decay

Results:

- Trial 2: 1.0
- Trial 7: 0.9999999403953552
- Trial 8: 1.0

This supports the explanation that the very small decay
multipliers in Trials 2 and 8 round to 1.0 in FP32.

The learning rate decreases throughout training, so the
corresponding decay products do not increase.

The identical checkpoints are consistent with deterministic
training and effectively identical weight decay operations.

The experiment does not directly trace the optimizer's
internal numerical operations.

Decision: Retain all eight trials and document the numerical
precision limitation without changing the shared FP32 protocol.

### Checkpoint storage

Large .pt and .pth files are excluded by the existing
.gitignore configuration.

Console .log files are also ignored and remain available locally.

The selected checkpoint will be transferred separately using
Google Drive. Checkpoint delivery folder: https://drive.google.com/drive/folders/1AcE0sgMVSisIISDzuLAh1kqlgf2IpS_e?usp=sharing

## 12. Reproducibility instructions

Activate the local virtual environment and execute commands
from the repository root.

To reproduce the selected configuration in a new directory:

    python src/milestone2/classification/train_ms2_classifier_trials.py --model swin_tiny --device cuda --lr 5e-5 --weight-decay 1e-4 --output-dir results/ms2/classification/swin_tiny/reproduction/trial_06

To resume an interrupted reproduction run:

    python src/milestone2/classification/train_ms2_classifier_trials.py --model swin_tiny --device cuda --lr 5e-5 --weight-decay 1e-4 --output-dir results/ms2/classification/swin_tiny/reproduction/trial_06 --resume

Resume requires the original experiment settings and
compatible checkpoint identity information.

The existing completed trial directories should not be
overwritten.

## 13. Generated deliverables

Main results directory:

results/ms2/classification/swin_tiny/

Consolidated deliverables:

- trials_summary.csv
- accuracy_vs_training_cost.png
- swin_tiny_architecture.png

Each of the eight trial directories contains:

- summary.json
- training_history.csv
- accuracy_curve.png
- loss_curve.png
- val_confusion_matrix.npy
- val_confusion_matrix.png
- val_labels.npy
- val_predictions.npy
- best_weights.pt
- latest_checkpoint.pt
- console.log

All 88 expected per-trial files were verified to exist.

Saved summaries and checkpoint hashes were checked.
The accuracy-cost and architecture figures were visually reviewed.

## 14. Completion status

Completed:

- Local CUDA environment setup.
- Shared pipeline verification.
- Eight initial Swin-Tiny experiments.
- Validation-based Swin-Tiny configuration selection.
- Saved experiment file verification.
- Checkpoint hash verification.
- FP32 numerical precision investigation.
- Consolidated experiment CSV.
- Training and validation curves.
- Validation confusion matrices.
- Accuracy versus training cost figure.
- Architecture diagram.
- Git checkpoint exclusion verification.

Pending:

- Complete environment version documentation.
- Best checkpoint upload and download link.
- Final three-architecture comparison.
- Random-search tuning of the winning architecture.
- Final TEST evaluation after model selection and tuning.
- Git commit, push and pull request.

## 15. Evidence and limitations

This log is based on the locally reported training outputs,
saved JSON summaries, checkpoint hashes, file verification
commands and generated figure screenshots.

The experiments were executed by Student 2 on the local GPU.

No independent rerun is claimed.

No Milestone 2 TEST results are claimed in this document.

The original Milestone 1 development log and implementation
remain unchanged.

Final team-level comparison and submission status will be
documented after the remaining work is completed.

