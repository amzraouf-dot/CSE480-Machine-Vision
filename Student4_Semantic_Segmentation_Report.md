# Semantic Segmentation Using U-Net with ResNet-34

**CSE480 - Machine Vision**
**Milestone 2 - Student 4**

## 1. Introduction

Semantic segmentation assigns a semantic category to every pixel in an input image. This work implements a U-Net encoder-decoder architecture with an ImageNet-pretrained ResNet-34 encoder on the Oxford-IIIT Pet dataset.

The objective is to classify pixels into three categories: pet, background, and border. Four hyperparameter experiments were conducted, with the final model selected exclusively using validation mean Intersection over Union (mIoU).

A supplementary comparison with the Mask R-CNN instance segmentation model developed by Student 5 was conducted to investigate segmentation accuracy and computational efficiency.

## 2. Dataset and Preprocessing

The original Milestone 1 dataset partitions were preserved.

| Split | Images |
|---|---:|
| TRAIN | 2944 |
| VAL | 736 |
| TEST | 3669 |
| Total | 7349 |

TRAIN was used for optimization, VAL for hyperparameter tuning and checkpoint selection, and TEST for final evaluation.

### 2.1 Semantic Classes

| Category | Original trimap label | Training label |
|---|---:|---:|
| Pet | 1 | 0 |
| Background | 2 | 1 |
| Border | 3 | 2 |

All three semantic classes were retained during training and native evaluation.

### 2.2 Preprocessing

Images were converted to RGB and resized to 256 x 256 using bilinear interpolation. Ground-truth masks were resized using nearest-neighbor interpolation to preserve discrete labels.

ImageNet normalization was applied using mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225].

Synchronized random horizontal flipping was applied to TRAIN images and masks. No random augmentation was applied to VAL or TEST.

## 3. Model Architecture

The model was implemented using Segmentation Models PyTorch.

The ResNet-34 encoder extracts hierarchical features, while the U-Net decoder progressively restores spatial resolution using upsampling and skip connections.

### Encoder

| Stage | Output dimensions (C x H x W) |
|---|---|
| RGB input | 3 x 256 x 256 |
| ResNet-34 stem | 64 x 128 x 128 |
| Residual layer 1 | 64 x 64 x 64 |
| Residual layer 2 | 128 x 32 x 32 |
| Residual layer 3 | 256 x 16 x 16 |
| Residual layer 4 | 512 x 8 x 8 |

### Decoder

| Block | Concatenated channels | Output channels | Resolution |
|---|---:|---:|---|
| D1 | 768 | 256 | 16 x 16 |
| D2 | 384 | 128 | 32 x 32 |
| D3 | 192 | 64 | 64 x 64 |
| D4 | 128 | 32 | 128 x 128 |
| D5 | 32 | 16 | 256 x 256 |

The decoder contains five blocks and four skip connections. Each block contains two 3 x 3 convolutions with batch normalization and ReLU activation.

The segmentation head produces three-channel logits through a 3 x 3 convolution. Pixel-wise argmax generates the final predicted mask.

No final softmax activation is applied inside the model.

Total parameters: 24,436,659.

Trainable parameters: 24,436,659.

![U-Net architecture](results/semantic_segmentation/figures/22_unet_resnet34_architecture.png)

*Figure 22. Architecture of the implemented U-Net with ResNet-34 encoder.*

## 4. Training Methodology

Pixel-wise categorical cross-entropy was used without explicit class weighting.

The AdamW optimizer was employed with weight decay of 0.0001.

A custom PyTorch training loop implemented forward propagation, loss computation, backpropagation, optimizer updates, validation, metric accumulation, and checkpoint saving.

CUDA automatic mixed precision and gradient scaling were enabled.

Each experiment had a maximum of 30 epochs and early stopping patience of five epochs. Checkpoints were saved whenever validation mIoU improved.

The random seed was fixed at 42 for Python, NumPy, and PyTorch.

### Experimental Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop GPU |
| GPU memory | Approximately 6 GB |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| CUDA build | 12.8 |
| DataLoader workers | 2 |
| Training precision | Automatic mixed precision |

## 5. Hyperparameter Tuning

Four experiments investigated learning rate and batch size.

| Experiment | Learning rate | Batch size | Best epoch | VAL mIoU (%) | Training time (min) |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.0001 | 8 | 12 | 80.79 | 14.22 |
| Low learning rate | 0.00005 | 8 | 20 | 81.46 | 21.15 |
| High learning rate | 0.0003 | 8 | 7 | 78.43 | 9.44 |
| Larger batch | 0.0001 | 16 | 14 | 81.33 | 13.79 |

### Validation Metrics

| Experiment | Pet IoU (%) | Background IoU (%) | Border IoU (%) | mIoU (%) | Pixel accuracy (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 89.21 | 94.58 | 58.57 | 80.79 | 93.77 |
| Low learning rate | 89.75 | 94.74 | 59.87 | 81.46 | 93.98 |
| High learning rate | 87.14 | 93.48 | 54.67 | 78.43 | 92.83 |
| Larger batch | 89.60 | 94.79 | 59.60 | 81.33 | 94.01 |

The low-learning-rate configuration achieved the highest validation mIoU of 81.4563%, improving upon the baseline by approximately 0.67 percentage points.

Although the larger batch configuration achieved slightly higher pixel accuracy, mIoU was the predetermined selection criterion.

The selected checkpoint was obtained at epoch 20, with training terminating at epoch 25.

The selected experiment required 21.15 minutes. All four experiments collectively required 58.60 minutes, excluding the preliminary smoke test.

![Hyperparameter tuning](results/semantic_segmentation/figures/05_tuning_comparison.png)

*Figure 5. Hyperparameter tuning comparison.*

## 6. Training Dynamics

At epoch 20, TRAIN loss was 0.0982 and VAL loss was 0.1661.

TRAIN mIoU reached 86.32%, compared with VAL mIoU of 81.46%.

This difference indicates a generalization gap. Early stopping and validation-based checkpoint selection were used to avoid unnecessary optimization beyond the best observed validation performance.

![Loss curves](results/semantic_segmentation/figures/01_loss_curves.png)

*Figure 1. Training and validation loss.*

![Mean IoU curves](results/semantic_segmentation/figures/02_miou_curves.png)

*Figure 2. Training and validation mean IoU.*

![Per-class IoU](results/semantic_segmentation/figures/03_per_class_iou.png)

*Figure 3. Per-class IoU during training.*

## 7. Evaluation Metrics

Intersection over Union is calculated as:

IoU = TP / (TP + FP + FN)

Mean IoU is the arithmetic mean of the three semantic class IoU values.

Pixel accuracy is the proportion of correctly classified pixels across the evaluated dataset.

The metrics were accumulated across the evaluated dataset. Mean IoU was the primary model-selection criterion because it gives equal importance to each semantic class.

## 8. Final Semantic Segmentation Results

The selected epoch-20 checkpoint was evaluated on all 3669 original TEST images.

### Table 2.2 - Semantic Segmentation Performance

| Metric | VAL | TEST |
|---|---:|---:|
| Images | 736 | 3669 |
| Pet IoU (%) | 89.75 | 88.57 |
| Background IoU (%) | 94.74 | 94.08 |
| Border IoU (%) | 59.87 | 61.11 |
| Mean IoU (%) | 81.46 | 81.25 |
| Pixel accuracy (%) | 93.98 | 93.52 |
| Cross-entropy loss | 0.1661 | 0.1944 |

### Table 2.2 - Computational Cost

| Metric | Result |
|---|---:|
| Selected experiment training time | 21.15 min |
| Full TEST evaluation time | 42.38 s |
| Individual inference latency | 6.388 ms/image |
| Same-GPU inference latency | 7.1606 ms/image |
| Same-GPU estimated FPS | 139.65 |
| Total parameters | 24,436,659 |

The VAL-to-TEST mIoU decrease was approximately 0.20 percentage points, indicating consistent aggregate performance across the evaluation partitions.

Background achieved the highest IoU, while border segmentation remained the most challenging class.

![VAL and TEST comparison](results/semantic_segmentation/test_evaluation/figures/11_val_test_comparison.png)

*Figure 11. Final validation and test performance.*

## 9. Confusion Matrix Analysis

| Ground truth / Prediction | Pet | Background | Border |
|---|---:|---:|---:|
| Pet | 68258946 | 553009 | 3301009 |
| Background | 1156736 | 134820548 | 2809618 |
| Border | 3800461 | 3958759 | 21792498 |

The model demonstrated strong recognition of pet and background pixels.

The border class exhibited greater confusion with both neighboring categories, reflecting the difficulty of accurately predicting narrow transition regions.

Potential improvements include boundary-aware loss functions and higher input resolutions.

![Confusion matrix](results/semantic_segmentation/test_evaluation/figures/10_confusion_matrix.png)

*Figure 10. TEST confusion matrix.*

## 10. Qualitative Evaluation

Random, high-performing, and low-performing TEST predictions were examined.

Successful examples demonstrate accurate foreground identification and reconstruction of pet shapes. Challenging examples include ambiguous boundaries and annotation discrepancies.

![Random predictions](results/semantic_segmentation/test_evaluation/figures/07_random_predictions.png)

*Figure 7. Random TEST predictions.*

![Best predictions](results/semantic_segmentation/test_evaluation/figures/08_best_predictions.png)

*Figure 8. High-performing TEST predictions.*

![Worst predictions](results/semantic_segmentation/test_evaluation/figures/09_worst_predictions.png)

*Figure 9. Low-performing TEST predictions.*

## 11. Annotation Integrity

An annotation integrity audit identified seven background-only TEST masks.

Affected original TEST indices:

1093, 1690, 1858, 2292, 2837, 2856, and 3473.

These annotations can penalize visually reasonable foreground predictions.

All 3669 TEST images were retained in the primary evaluation to preserve the original experimental protocol.

A supplementary shared binary Pet IoU evaluation excluded these seven annotations, producing a subset of 3662 images.

This supplementary subset is not assumed to be free from all annotation errors.

No retraining or checkpoint modification was performed following the audit.

## 12. Individual Inference Benchmark

The selected U-Net was benchmarked on the RTX 4050 Laptop GPU using a synthetic input tensor of dimensions 1 x 3 x 256 x 256.

The protocol used batch size one, FP16 autocast, 50 warm-up iterations, and 300 synchronized timed iterations.

Timing included the forward pass and pixel-wise argmax, excluding image loading, external preprocessing, and CPU-to-GPU transfers.

| Metric | Result |
|---|---:|
| Mean latency | 6.388 ms |
| Median latency | 6.202 ms |
| Standard deviation | 0.687 ms |
| P95 latency | 7.402 ms |
| Estimated FPS | 156.54 |
| Peak allocated GPU memory | 120.85 MiB |

These measurements represent model-level inference rather than complete application latency.

The model state occupies approximately 93.29 MiB. The training checkpoint occupies approximately 279.94 MiB because it also contains optimizer state and metadata.

![Inference latency](results/semantic_segmentation/benchmark/figures/12_inference_latency.png)

*Figure 12. Individual U-Net inference benchmark.*

## 13. Comparison with Mask R-CNN

### 13.1 Shared Accuracy Protocol

Both models produced binary foreground masks at a common resolution of 256 x 256.

Ground-truth border pixels were ignored. Global binary Pet IoU was calculated by accumulating foreground intersection and union across the evaluated dataset.

Both systems used FP32 inference for the shared accuracy evaluation.

### 13.2 Shared Binary Pet IoU

| Model | Full TEST (3669) | Non-empty annotations (3662) |
|---|---:|---:|
| U-Net | 93.1620% | 93.4484% |
| Mask R-CNN | 96.0909% | 96.4229% |

Mask R-CNN achieved approximately 2.93 percentage points higher shared Pet IoU on the full TEST split.

The shared binary metric differs from native three-class Pet IoU because ground-truth border pixels are excluded.

![Shared Pet IoU](results/segmentation_comparison/figures/15_shared_pet_iou_comparison.png)

*Figure 15. Shared binary Pet IoU comparison.*

### 13.3 Qualitative Comparison

Students 4 and 5 jointly prepared a side-by-side comparison using original TEST indices 0, 100, 500, and 2000.

The comparison contains original images, ground-truth masks, U-Net predictions, Mask R-CNN predictions, and per-image Pet IoU with ground-truth border pixels ignored.

The shared qualitative figure is maintained in Student 5's deliverables.

### 13.4 Same-Hardware Benchmark

Both models were benchmarked on the same RTX 4050 Laptop GPU using:

- 32 fixed real TEST images.
- Batch size one.
- FP16 autocast.
- 50 warm-up iterations.
- 300 synchronized timed iterations per model.
- Forward inference and model-specific binary-mask construction.

External preprocessing, image loading, and CPU-to-GPU transfers were excluded.

Model-specific preprocessing and internal resolutions were preserved.

| Metric | U-Net | Mask R-CNN |
|---|---:|---:|
| Parameters | 24436659 | 43922395 |
| Mean latency (ms) | 7.1606 | 27.9146 |
| Median latency (ms) | 7.1739 | 27.0474 |
| Standard deviation (ms) | 0.8481 | 2.9318 |
| P95 latency (ms) | 8.6071 | 31.9317 |
| Estimated FPS | 139.65 | 35.82 |
| Peak allocated GPU memory (MiB) | 143.22 | 344.97 |

U-Net achieved approximately 3.90 times the estimated inference throughput, used approximately 58.48% less peak allocated GPU memory, and contained approximately 44.36% fewer parameters.

![Latency comparison](results/segmentation_comparison/figures/16_same_gpu_latency_comparison.png)

*Figure 16. Same-hardware inference latency.*

![Latency distributions](results/segmentation_comparison/figures/17_latency_distributions.png)

*Figure 17. Latency distributions.*

![GPU memory](results/segmentation_comparison/figures/18_gpu_memory_comparison.png)

*Figure 18. GPU memory comparison.*

![Model parameters](results/segmentation_comparison/figures/19_model_parameter_comparison.png)

*Figure 19. Model parameter comparison.*

### 13.5 Accuracy-Efficiency Trade-off

Mask R-CNN achieved higher shared foreground IoU, whereas U-Net demonstrated lower measured latency, lower GPU memory consumption, and fewer parameters.

These findings characterize the evaluated trained systems under the specified experimental conditions rather than establishing universal architectural superiority.

![Accuracy latency trade-off](results/segmentation_comparison/figures/20_accuracy_latency_tradeoff.png)

*Figure 20. Accuracy-latency trade-off.*

![Accuracy memory trade-off](results/segmentation_comparison/figures/21_accuracy_memory_tradeoff.png)

*Figure 21. Accuracy-memory trade-off.*

## 14. Limitations

- Seven background-only TEST annotations were retained in the primary evaluation.
- U-Net used all 2944 TRAIN images, while Mask R-CNN used 2937 after excluding seven annotations without foreground regions.
- The different effective TRAIN dataset sizes must be considered when assessing compliance with the original split requirements.
- The models differ in architecture, pretraining, optimization, and internal input resolution.
- Shared accuracy was evaluated using FP32, while computational benchmarking used FP16 autocast.
- The same-hardware benchmark represents one full measurement run with a fixed model execution order.
- Hardware temperature, clock frequency, and background activity may influence latency.
- Peak allocated memory includes model parameters and preloaded inputs.
- External preprocessing and CPU-to-GPU transfers were excluded from benchmark timing.
- Hyperparameter experiments used one random seed, limiting conclusions about statistical variability.

## 15. Conclusion

A U-Net semantic segmentation model with an ImageNet-pretrained ResNet-34 encoder was implemented, trained, and evaluated on the Oxford-IIIT Pet dataset.

The selected model achieved VAL mIoU of 81.46%, TEST mIoU of 81.25%, and TEST pixel accuracy of 93.52%.

Shared binary Pet IoU reached 93.1620% on the full TEST split.

Although Mask R-CNN achieved higher shared foreground IoU, U-Net demonstrated substantially lower latency and GPU memory consumption in the supplementary same-hardware benchmark.

The results demonstrate an accuracy-efficiency trade-off between the evaluated segmentation systems and identify object boundaries and annotation quality as important areas for future improvement.

## References

[1] Ronneberger, Fischer, and Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015.

[2] He, Zhang, Ren, and Sun. Deep Residual Learning for Image Recognition. CVPR, 2016.

[3] Parkhi, Vedaldi, Zisserman, and Jawahar. Cats and Dogs. CVPR, 2012.

[4] He, Gkioxari, Dollar, and Girshick. Mask R-CNN. ICCV, 2017.

[5] Loshchilov and Hutter. Decoupled Weight Decay Regularization. ICLR, 2019.

[6] Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.

[7] Segmentation Models PyTorch. U-Net implementation and pretrained encoder library.
