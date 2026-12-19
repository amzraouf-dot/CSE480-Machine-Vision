# Milestone 2 — Semantic Segmentation

**Course:** CSE480 — Machine Vision  
**Contributor:** Student 4 — Ahmed

## 1. Overview

This contribution implements, trains, tunes and evaluates a semantic segmentation model on the Oxford-IIIT Pet dataset using U-Net with an ImageNet-pretrained ResNet-34 encoder.

The objective is to classify every image pixel into one of three semantic classes: pet, background or border.

## 2. Dataset and Preprocessing

The original Milestone 1 dataset splits are reused without modification.

| Split | Images |
|---|---:|
| TRAIN | 2,944 |
| VAL | 736 |
| TEST | 3,669 |

Preprocessing:

- RGB image conversion.
- Image resolution: 256 × 256.
- Bilinear image interpolation.
- Nearest-neighbor mask interpolation.
- ImageNet normalization.
- Random horizontal flipping during training only.
- Original trimap labels remapped from {1, 2, 3} to {0, 1, 2}.

## 3. Model Architecture

| Property | Configuration |
|---|---|
| Architecture | U-Net |
| Encoder | ResNet-34 |
| Pretrained weights | ImageNet |
| Input channels | 3 |
| Output classes | 3 |
| Total parameters | 24,436,659 |
| Trainable parameters | 24,436,659 |
| Loss function | Cross-entropy |
| Optimizer | AdamW |
| Maximum epochs | 30 |
| Early stopping patience | 5 |
| Training precision | Automatic mixed precision |

## 4. Hyperparameter Experiments

Four experiments were conducted. Model selection was based exclusively on validation mean IoU.

| Experiment | Best epoch | VAL mIoU | VAL pixel accuracy | Training time |
|---|---:|---:|---:|---:|
| Baseline | 12 | 80.7853% | 93.7679% | 14.22 min |
| Lower learning rate | 20 | 81.4563% | 93.9773% | 21.15 min |
| Higher learning rate | 7 | 78.4268% | 92.8306% | 9.44 min |
| Batch size 16 | 14 | 81.3288% | 94.0147% | 13.79 min |

The lower-learning-rate experiment was selected because it achieved the highest validation mean IoU.

Exact experiment configurations and training histories are available in the corresponding experiment directories.

## 5. Final TEST Results

The selected checkpoint from epoch 20 was evaluated on all 3,669 TEST images.

| Metric | Result |
|---|---:|
| TEST loss | 0.1944 |
| Mean IoU | 81.25% |
| Pet IoU | 88.57% |
| Background IoU | 94.08% |
| Border IoU | 61.11% |
| Pixel accuracy | 93.52% |

Border segmentation was the most challenging class, reflecting the difficulty of accurately identifying object boundaries.

## 6. Dataset Integrity Audit

The original TEST annotations were audited to identify missing foreground labels and invalid trimap values.

- Total TEST annotations: 3,669.
- Background-only annotations: 7.
- Invalid trimap labels: 0.
- Background-only annotation percentage: approximately 0.19%.

The affected TEST subset indices are:

`[1093, 1690, 1858, 2292, 2837, 2856, 3473]`

All original TEST samples were retained in the primary evaluation. No dataset splits or annotations were modified.

## 7. Computational Efficiency

Benchmark hardware: NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM.

Benchmark configuration:

- Batch size: 1.
- Input resolution: 256 × 256.
- FP16 automatic mixed precision.
- Warm-up iterations: 50.
- Measured iterations: 300.
- CUDA synchronization before and after timed inference.
- Synthetic input tensor already allocated on the GPU.

| Metric | Result |
|---|---:|
| Mean inference latency | 6.388 ms |
| Median inference latency | 6.202 ms |
| Standard deviation | 0.687 ms |
| P95 inference latency | 7.402 ms |
| Estimated throughput | 156.54 FPS |
| Peak allocated GPU memory | 120.85 MiB |
| Model state size | 93.29 MiB |

The benchmark includes model inference and argmax mask generation. Image loading, preprocessing and CPU-to-GPU transfers are excluded.

These measurements represent model-level performance rather than end-to-end application latency.

## 8. Shared Semantic and Instance Segmentation Evaluation

A common binary Pet IoU metric was implemented for comparison with Student 5's Mask R-CNN model.

The shared protocol uses:

- Identical TEST images.
- A common evaluation resolution of 256 × 256.
- Binary pet foreground predictions.
- Ignored ground-truth border pixels.
- Global intersection and union accumulation.

| Evaluation | Images | Global Pet IoU |
|---|---:|---:|
| Full TEST set | 3,669 | 93.1620% |
| Non-empty foreground subset | 3,662 | 93.4484% |

The full TEST result remains the primary comparison metric. The supplementary evaluation measures sensitivity to background-only annotations.

The shared evaluation was performed using CPU FP32 inference, while the computational benchmark used GPU FP16 inference.

The final comparison with Mask R-CNN will be completed after Student 5 finishes model selection and TEST evaluation.

## 9. Source Files

| File | Purpose |
|---|---|
| `src/semantic_dataset.py` | Dataset loading and preprocessing |
| `src/semantic_model.py` | U-Net architecture |
| `src/semantic_metrics.py` | Semantic segmentation metrics |
| `src/train_semantic.py` | Model training and early stopping |
| `src/evaluate_semantic.py` | Native TEST evaluation |
| `src/visualize_semantic_dataset.py` | Dataset visualization |
| `src/visualize_semantic_predictions.py` | Qualitative prediction analysis |
| `src/plot_semantic_results.py` | Training and tuning visualizations |
| `src/audit_semantic_masks.py` | Annotation integrity audit |
| `src/benchmark_semantic.py` | Computational efficiency benchmarking |
| `src/plot_semantic_benchmark.py` | Benchmark visualizations |
| `src/shared_segmentation_metrics.py` | Common binary Pet IoU implementation |
| `src/evaluate_shared_semantic.py` | Shared TEST evaluation |

## 10. Installation

Create and activate a Python virtual environment.

For the original CUDA 12.8 training environment, install PyTorch and torchvision using:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Install the recorded semantic segmentation dependencies:

```bash
pip install -r requirements_semantic.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Download the Oxford-IIIT Pet dataset:

```bash
python -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet(root='data', split='trainval', target_types='segmentation', download=True)"
```

The existing Milestone 1 split files must be preserved.

## 11. Reproduction Commands

Run commands from the repository root.

```bash
python -m src.semantic_dataset
python -m src.semantic_model
python -m src.semantic_metrics
python -m src.visualize_semantic_dataset
python -m src.shared_segmentation_metrics
python -m src.audit_semantic_masks
python -m src.plot_semantic_results
```

With the required trained checkpoints available:

```bash
python -m src.evaluate_semantic
python -m src.visualize_semantic_predictions
python -m src.benchmark_semantic
python -m src.plot_semantic_benchmark
python -m src.evaluate_shared_semantic
```

## 12. Results and Checkpoints

Experiment configurations, training histories, evaluation metrics, annotation audits and visualization figures are stored under:

`results/semantic_segmentation/`

The selected checkpoint is located at:

`results/semantic_segmentation/tune_lr_low/best_model.pth`

Large model checkpoints are excluded from regular Git tracking. Checkpoints must be obtained separately to reproduce model-dependent evaluation and benchmarking.

## 13. Conclusion

The selected U-Net model achieved 81.25% TEST mean IoU and 93.52% pixel accuracy. Under the common binary segmentation protocol, it achieved 93.1620% global Pet IoU while ignoring ground-truth border pixels.

The model demonstrated strong foreground and background segmentation performance, with boundary prediction remaining its principal limitation.