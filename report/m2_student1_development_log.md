# Milestone 2 — ResNet-50 Classification

**Student:** Omar Medhat Hamdy  
**ID:** 23P0026  
**Responsibility:** Student 1 — CNN Classification

## 1. Dataset

- Oxford-IIIT Pet dataset
- 37 breed classes
- TRAIN: 2944 images
- VAL: 736 images
- TEST: 3669 images
- Original Milestone 1 splits reused

## 2. Model Architecture

- ResNet-50 pretrained on ImageNet-1K V1
- Input size: 224 x 224 RGB
- Original classification head replaced with a 37-class head
- Full fine-tuning of all layers
- Total parameters: 23,583,845
- Trainable parameters: 23,583,845
- Frozen parameters: 0
- Model size: 90.26 MiB

## 3. Training Protocol

- Optimizer: AdamW
- Loss: CrossEntropyLoss
- Batch size: 16
- Maximum epochs: 20
- Scheduler: CosineAnnealingLR
- T_max: 20
- Minimum learning rate: 1e-6
- Early stopping patience: 5
- Checkpoint selection: Highest validation accuracy
- Accuracy ties: Earliest checkpoint retained
- Random seed: 42
- Precision: FP32
- Hardware: NVIDIA Tesla T4

Training augmentation:
- Random horizontal flip
- Random rotation (+/-10 degrees)
- Mild color jitter
- ImageNet normalization

Validation and TEST use deterministic resizing and normalization.

## 4. Initial Hyperparameter Experiments

Eight trials were conducted by varying the initial learning
rate and weight decay while retaining the shared training protocol.

| Trial | Initial LR | Weight Decay | VAL Accuracy | Macro-F1 | Training Minutes |
|---|---|---|---|---|---|
| 1 | 1e-04 | 1e-04 | 92.39% | 92.41% | 26.35 |
| 2 | 3e-05 | 1e-04 | 94.02% | 94.07% | 17.54 |
| 3 | 3e-04 | 1e-04 | 91.17% | 91.14% | 27.18 |
| 4 | 1e-04 | 1e-03 | 92.39% | 92.41% | 17.18 |
| 5 | 1e-05 | 1e-04 | 94.70% | 94.72% | 20.69 |
| 6 | 5e-05 | 1e-04 | 93.34% | 93.33% | 16.76 |
| 7 | 3e-05 | 1e-03 | 93.75% | 93.84% | 18.11 |
| 8 | 3e-05 | 1e-05 | 94.16% | 94.23% | 19.52 |


## 5. Selected Configuration

Trial 5 achieved the highest validation accuracy.

- Initial learning rate: 1e-5
- Weight decay: 1e-4
- Validation accuracy: 94.70%
- Validation macro-F1: 94.72%
- Best epoch: 11
- Completed epochs: 16
- Training time: 20.69 minutes
- Inference time: 2.96 ms/image

The selected configuration improved validation accuracy
by 2.31 percentage points compared with the shared baseline.

## 6. Observations

Lower learning rates generally achieved better validation
accuracy than the larger learning rates tested.

At an initial learning rate of 3e-5, reducing weight decay
to 1e-5 slightly improved validation accuracy, while increasing
weight decay to 1e-3 reduced it.

These observations are based on single-seed experiments.

## 7. Implementation and Outputs

- Shared classification implementation
- Recoverable training checkpoints
- Configurable learning rate and weight decay
- Training and validation curves
- Validation confusion matrices
- Hyperparameter comparison CSV
- Accuracy comparison graph
- Accuracy-versus-training-cost graph
- ResNet-50 architecture diagram

Training time includes completed training and validation
epochs and best-weight copying, but excludes setup,
checkpoint file writing and final validation evaluation.

Inference time measures synchronized GPU forward passes
with data already resident on the GPU.

## 8. Model Checkpoint

The selected checkpoint is stored in Google Drive at:

results/resnet50/trial5_very_low_lr/best_weights.pt

## 9. TEST Evaluation

No TEST data was evaluated during these experiments.

The selected ResNet-50 configuration will be provided to
the team for comparison with Swin-Tiny and ConvNeXt-Tiny.
Final TEST evaluation is deferred until model selection
and hyperparameter tuning are completed.

## 10. Independent saved-artifact verification

All eight committed trials passed a separate validation-artifact audit.
The selected trial has 697 correct and 39 incorrect predictions.
The best Milestone 1 validation model had 678 correct and 58 incorrect.
See `report/m2_student1_resnet50_verification.md` for the detailed analysis,
`results/resnet50/verification/` for audited data, and
`notebooks/student1_ms2_demo.ipynb` for the executed saved-results demonstration.
The GPU notebook was subsequently executed with the original Drive checkpoint
on a Tesla T4. The recovered best weights matched, all 736 validation
predictions were reproduced exactly, and the confusion matrix matched.
Synchronized forward-only FP32 benchmarks measured 9.2980 ms/image (batch 1)
and 2.9355 ms/image (batch 16), with throughput of 107.55 and 340.66 images/s.
Named breed-level error analysis and example figures were also generated.
No TEST images were evaluated.
