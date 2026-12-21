# Student 3 - Milestone 2: ConvNeXt-Tiny Classification

## Objective

Fine-tune a pretrained ConvNeXt-Tiny architecture for
37-class Oxford-IIIT Pet breed classification and compare
its performance against the Milestone 1 KNN classifier.

## Completed Contributions

- Configured a CUDA-enabled Python environment.
- Verified the original Milestone 1 classification splits.
- Used the shared Milestone 2 training infrastructure.
- Completed one baseline and seven additional experiments.
- Independently verified all eight validation results.
- Selected the best configuration using validation accuracy.
- Verified the selected checkpoint using SHA-256.
- Reproduced the saved validation predictions through inference.
- Benchmarked synchronized GPU inference.
- Generated architecture diagrams and comparison figures.
- Generated correct and incorrect prediction examples.
- Analyzed classification errors.
- Compared MS1 and MS2 validation performance.
- Recorded software versions and reproducibility metadata.

## Dataset Protocol

- TRAIN: 2944 images.
- VAL: 736 images.
- TEST: 3669 images.
- Classes: 37.
- Random seed: 42.
- Original classification split files preserved.
- No MS2 TEST evaluation performed during initial experiments.

## Architecture

- Model: ConvNeXt-Tiny.
- Initialization: ImageNet-1K V1 pretrained weights.
- Input: RGB, 224 x 224.
- Output: 37 class logits.
- Total parameters: 27,848,581.
- Trainable parameters: 27,848,581.
- Frozen parameters: 0.
- Classification head: newly initialized linear layer.

## Shared Training Protocol

- Loss: CrossEntropyLoss.
- Label smoothing: 0.
- Optimizer: AdamW.
- AdamW betas: 0.9 and 0.999.
- AdamW epsilon: 1e-8.
- Batch size: 16.
- Maximum epochs: 20.
- Early stopping patience: 5.
- Scheduler: CosineAnnealingLR.
- T_max: 20.
- Minimum learning rate: 1e-6.
- Precision: FP32 without automatic mixed precision.
- Data loader workers: 0.
- Training data shuffled.
- Validation data not shuffled.
- No gradient accumulation.
- No dropped final batch.
- Best checkpoint selected by validation accuracy.
- Earliest epoch retained when validation accuracy ties.

## Data Augmentation

Training transformations:

- Bilinear resize to 224 x 224.
- Random horizontal flip with probability 0.5.
- Random rotation up to 10 degrees.
- Color jitter: brightness 0.1, contrast 0.1,
  saturation 0.1 and hue 0.02.
- Tensor conversion.
- ImageNet normalization.

Validation transformations:

- Bilinear resize to 224 x 224.
- Tensor conversion.
- ImageNet normalization.

## Experimental Results

| Trial | Learning Rate | Weight Decay | VAL Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| 01 | 1e-4 | 1e-4 | 95.9239% | 95.9542% |
| 02 | 3e-5 | 1e-4 | 96.3315% | 96.3611% |
| 03 | 3e-4 | 1e-4 | 93.3424% | 93.4185% |
| 04 | 1e-4 | 1e-3 | 95.7880% | 95.8188% |
| 05 | 1e-5 | 1e-4 | 95.7880% | 95.8344% |
| 06 | 5e-5 | 1e-4 | 96.6033% | 96.6194% |
| 07 | 3e-5 | 1e-3 | 96.3315% | 96.3611% |
| 08 | 3e-5 | 1e-5 | 96.3315% | 96.3611% |

## Selected Configuration

Trial 06 achieved the highest validation accuracy.

- Learning rate: 5e-5.
- Weight decay: 1e-4.
- Best epoch: 8.
- Validation accuracy: 96.6033%.
- Validation macro-F1: 96.6194%.
- Correct predictions: 711/736.
- Incorrect predictions: 25/736.

All eight trials were independently verified using saved
validation predictions, labels, confusion matrices and
training histories.

The selected checkpoint reproduced the exact saved
validation predictions.

## Inference Benchmark

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU.

- Warm-up iterations: 30.
- Measured iterations: 100.
- Precision: FP32.
- Input resolution: 224 x 224.
- Batch-1 latency: 5.8477 ms/image.
- Batch-16 latency: 2.2231 ms/image.
- Batch-1 throughput: 171.01 images/second.
- Batch-16 throughput: 449.83 images/second.

The benchmark uses synthetic GPU-resident tensors and
synchronized forward-pass timing. Data loading and
host-to-device transfers are excluded.

## Comparison Against Milestone 1

The best MS1 classifier used 768-dimensional Swin-Tiny
features with KNN, K=5 and cosine distance.

- MS1 validation accuracy: 92.1196%.
- MS2 validation accuracy: 96.6033%.
- Accuracy improvement: 4.4837 percentage points.
- MS1 validation errors: 58.
- MS2 validation errors: 25.
- Relative error reduction: 56.90%.

## Main Findings

- Trial 06 provided the best validation performance.
- A learning rate of 3e-4 produced the weakest result.
- Weight decay changes at LR=3e-5 produced identical
  recorded validation accuracy and macro-F1.
- Optimization improved baseline accuracy by 0.6794
  percentage points without changing model architecture.
- Ragdoll-to-Birman was the most frequent confusion pair,
  accounting for five of the 25 validation errors.

## Limitations

- The initial experiments use one random seed.
- Validation results are not final TEST results.
- MS1 and MS2 computational costs were measured using
  different hardware and timing scopes.
- Baseline and recoverable training scripts use slightly
  different training-time measurement scopes.
- GPU inference timings require equivalent benchmarking
  conditions before comparing different architectures.
- Error explanations are qualitative hypotheses rather
  than proven causes of individual predictions.

## Checkpoint Management

Model weights and recovery checkpoints are excluded
from Git through the existing *.pt ignore rule.

The selected checkpoint must be distributed separately
with its SHA-256 integrity record.

## Remaining Team Dependencies

- Compare against the completed ResNet-50 and Swin-Tiny
  experiments.
- Determine the overall winning classification architecture.
- Perform the required random search on the overall winner.
- Freeze the final configuration before TEST evaluation.
- Integrate results into the final team report.
- Complete final checkpoint distribution and submission.

