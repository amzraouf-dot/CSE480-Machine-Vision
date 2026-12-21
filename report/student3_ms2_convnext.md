# ConvNeXt-Tiny Classification

## 1. Architecture and Transfer Learning

ConvNeXt-Tiny was selected as a modern convolutional
architecture for fine-grained pet breed classification.
Its hierarchical structure combines depthwise convolution,
layer normalization, pointwise transformations, GELU
activation and residual connections.

The model was initialized using ImageNet-1K V1 pretrained
weights. Its original classification head was replaced
with a linear layer containing 37 output units.

All layers were fine-tuned. No pretrained parameters
were frozen.

| Component | Output Shape | Blocks |
|---|---|---:|
| Input | 3 x 224 x 224 | - |
| Stem | 96 x 56 x 56 | - |
| Stage 1 | 96 x 56 x 56 | 3 |
| Downsampling | 192 x 28 x 28 | - |
| Stage 2 | 192 x 28 x 28 | 3 |
| Downsampling | 384 x 14 x 14 | - |
| Stage 3 | 384 x 14 x 14 | 9 |
| Downsampling | 768 x 7 x 7 | - |
| Stage 4 | 768 x 7 x 7 | 3 |
| Global Average Pooling | 768 x 1 x 1 | - |
| Normalization and Flatten | 768 | - |
| Classification Head | 37 | - |

The network contains 27,848,581 trainable parameters.
The saved model weights occupy approximately 106.3 MiB.

![Architecture](../results/ms2/classification/convnext_tiny/comparison_figures/06_convnext_architecture.png)

## 2. Experimental Methodology

The original Milestone 1 classification splits were
preserved to support a consistent validation comparison.
Training used 2944 images and validation used 736 images.

The shared training protocol employed AdamW optimization,
cross-entropy loss, a batch size of 16, cosine learning
rate scheduling and early stopping with patience five.

All eight experiments used seed 42 and a maximum budget
of 20 epochs. Learning rate and weight decay were varied,
while the remaining training settings were held constant.

Training augmentation included horizontal flipping,
rotation and color jitter. Validation used deterministic
resizing and ImageNet normalization.

The MS2 TEST set was not evaluated during these experiments.

## 3. Hyperparameter Experiments

| Trial | LR | WD | VAL Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| 01 | 1e-4 | 1e-4 | 95.92% | 95.95% |
| 02 | 3e-5 | 1e-4 | 96.33% | 96.36% |
| 03 | 3e-4 | 1e-4 | 93.34% | 93.42% |
| 04 | 1e-4 | 1e-3 | 95.79% | 95.82% |
| 05 | 1e-5 | 1e-4 | 95.79% | 95.83% |
| 06 | 5e-5 | 1e-4 | 96.60% | 96.62% |
| 07 | 3e-5 | 1e-3 | 96.33% | 96.36% |
| 08 | 3e-5 | 1e-5 | 96.33% | 96.36% |

![Eight experiments](../results/ms2/classification/convnext_tiny/comparison_figures/01_all_trials_accuracy.png)

Trial 06 achieved the highest validation accuracy and
macro-F1. It improved baseline accuracy by 0.6794
percentage points.

![Learning rate](../results/ms2/classification/convnext_tiny/comparison_figures/02_accuracy_vs_learning_rate.png)

The learning-rate comparison at fixed weight decay
indicates that moderate learning rates were more
effective under the evaluated protocol. The largest
learning rate, 3e-4, produced the weakest result.

![Weight decay](../results/ms2/classification/convnext_tiny/comparison_figures/03_accuracy_vs_weight_decay.png)

At a fixed learning rate of 3e-5, the evaluated weight
decay values produced identical recorded validation
accuracy and macro-F1. This finding is restricted to
the tested configurations and random seed.

## 4. Training Behavior

![Training loss](../results/ms2/classification/convnext_tiny/trials/trial_06/loss_curve.png)

![Training accuracy](../results/ms2/classification/convnext_tiny/trials/trial_06/accuracy_curve.png)

The selected configuration reached its highest
validation accuracy at epoch eight. The checkpoint
from this epoch was retained rather than automatically
using the final training epoch.

The training and validation curves document the
optimization trajectory and generalization behavior.

## 5. Validation Performance and Error Analysis

The selected model achieved 96.6033% validation accuracy
and 96.6194% macro-F1, correctly classifying 711 of
736 validation images.

![Confusion matrix](../results/ms2/classification/convnext_tiny/trials/trial_06/val_confusion_matrix.png)

The most frequent confusion was Ragdoll predicted as
Birman, with five errors. Boxer predicted as American
Bulldog occurred three times, while Abyssinian predicted
as Maine Coon occurred twice.

These three confusion pairs represent 40% of all errors.

![Correct predictions](../results/ms2/classification/convnext_tiny/comparison_figures/07_correct_predictions.png)

![Incorrect predictions](../results/ms2/classification/convnext_tiny/comparison_figures/08_incorrect_predictions.png)

Prediction examples were sampled reproducibly from the
correct and incorrect validation prediction groups.
Visual similarities between some breeds may contribute
to classification difficulty, although the precise
causes of individual errors are not established.

## 6. Comparison with Milestone 1

| Model | VAL Accuracy | Macro-F1 | Errors |
|---|---:|---:|---:|
| MS1 Best Swin-Tiny + KNN | 92.1196% | 92.0940% | 58 |
| MS2 Baseline ConvNeXt | 95.9239% | 95.9542% | 30 |
| MS2 Optimized ConvNeXt | 96.6033% | 96.6194% | 25 |

![Milestone comparison](../results/ms2/classification/convnext_tiny/comparison_figures/10_ms1_ms2_best_models.png)

The optimized ConvNeXt-Tiny improved validation accuracy
by 4.4837 percentage points over the best MS1 classifier.
Classification errors decreased from 58 to 25,
corresponding to a relative error reduction of 56.90%.

The comparison demonstrates the benefit of the evaluated
end-to-end fine-tuning approach over the best previously
evaluated frozen-feature KNN pipeline. It does not
isolate architecture and fine-tuning effects separately.

## 7. Computational Cost

| Measurement | Result |
|---|---:|
| Total parameters | 27,848,581 |
| Trainable parameters | 27,848,581 |
| Model size | Approximately 106.3 MiB |
| Selected trial training time | Approximately 13.70 min |
| Batch-1 inference | 5.8477 ms/image |
| Batch-16 inference | 2.2231 ms/image |
| Batch-1 throughput | 171.01 images/s |
| Batch-16 throughput | 449.83 images/s |

![Accuracy versus training cost](../results/ms2/classification/convnext_tiny/comparison_figures/04_accuracy_vs_training_cost.png)

The selected model achieved the highest validation
accuracy without requiring the longest training time.

The baseline and additional trial scripts use slightly
different training-time measurement scopes.

Inference was benchmarked on an RTX 5060 Laptop GPU
using 30 warm-up iterations and 100 synchronized
forward-pass measurements.

The benchmark excludes preprocessing, data loading
and host-to-device transfers.

MS1 and MS2 computational timings were recorded using
different hardware and measurement scopes. Consequently,
they must not be interpreted as a controlled speedup.

## 8. Reproducibility and Verification

All eight trials were independently checked using
saved predictions, labels, confusion matrices and
training histories.

The selected checkpoint was verified using SHA-256
and reproduced the exact saved validation predictions.

Software versions, hardware information, split hashes
and training-script hashes were recorded.

## 9. Conclusion

ConvNeXt-Tiny achieved 96.6033% validation accuracy
after eight initial experiments. The selected
configuration used a learning rate of 5e-5 and
weight decay of 1e-4.

The results establish ConvNeXt-Tiny as a strong
classification candidate for the subsequent team-wide
architecture comparison.

Final architecture selection, random search and TEST
evaluation remain subject to the agreed team protocol.

