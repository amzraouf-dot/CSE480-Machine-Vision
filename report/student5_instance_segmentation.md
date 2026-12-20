
# Student 5 — Instance Segmentation Using Mask R-CNN

## 1. Objective

The objective of this component was to fine-tune a COCO-pretrained Mask R-CNN to detect and segment pets in the Oxford-IIIT Pet dataset. Unlike semantic segmentation, which assigns a class to every pixel, instance segmentation produces an individual bounding box, class label, confidence score, and segmentation mask for each detected object.

The model was evaluated using bounding-box Average Precision (AP), instance-mask AP, and a shared binary Pet Intersection over Union (IoU) metric for comparison with the semantic segmentation model developed by Student 4.

## 2. Model Architecture

We used torchvision's COCO-pretrained Mask R-CNN with a ResNet-50 Feature Pyramid Network (FPN) backbone.

The architecture consists of the following stages:

1. **ResNet-50 backbone:** Extracts hierarchical image features.
2. **Feature Pyramid Network:** Combines features at multiple spatial scales.
3. **Region Proposal Network (RPN):** Generates candidate object regions.
4. **RoI Align:** Extracts fixed-size features from candidate regions.
5. **Bounding-box branch:** Predicts pet/background classification scores and refines bounding boxes.
6. **Mask branch:** Predicts a pixel-level mask for each detected pet instance.

The original COCO prediction layers were replaced to support two classes: background and pet. The early ResNet-50 layers were frozen, while the later backbone layers, FPN, RPN, and RoI feature heads were fine-tuned.

| Architecture property | Value |
|---|---|
| Backbone | ResNet-50 FPN |
| Initialization | COCO-pretrained |
| Number of classes | 2: background and pet |
| Total parameters | 43,922,395 |
| Trainable parameters | 42,487,579 |
| Frozen parameters | 1,434,816 |
| Input format | RGB tensor, 3 × H × W |
| Internal resizing | Minimum size 320, maximum size 512 |
| Output | Bounding boxes, labels, confidence scores, instance masks |

The network accepts RGB images with varying spatial dimensions. Its image transform resizes and normalizes the inputs internally. The final box branch predicts classification scores and bounding-box coordinates, while the mask branch produces class-specific mask logits that are transformed into full-resolution instance masks during inference.

**Architecture figure:**

`results/figures/instance_segmentation/mask_rcnn_architecture.png`

## 3. Dataset Preparation and Instance Targets

The original Milestone 1 data splits were preserved:

| Split | Original images |
|---|---:|
| TRAIN | 2,944 |
| VAL | 736 |
| TEST | 3,669 |

Instance segmentation targets were constructed using the Oxford-IIIT Pet trimaps.

- Trimap value 1 represents pet foreground.
- Trimap value 2 represents background.
- Trimap value 3 represents the pet boundary.

For Mask R-CNN training, only pixels labeled as pet foreground were included in the instance mask. Border pixels were not merged into the pet mask.

A tight axis-aligned bounding box was generated from the minimum and maximum foreground-pixel coordinates. Each valid image provided one pet instance with class label 1.

### 3.1 Annotation Quality Issue

A dataset audit identified 14 images with background-only annotations despite visibly containing pets: seven in TRAIN and seven in TEST.

The seven invalid TRAIN annotations were excluded from Mask R-CNN training, leaving 2,937 valid training samples. No validation images were excluded.

The original split-index files were preserved. The seven affected TEST images were retained for primary evaluation and represented as empty ground-truth targets for the full-split AP calculation. A supplementary valid-annotation evaluation was also reported to quantify the effect of these annotation defects.

The excluded original TRAIN indices were:

`[1404, 2407, 2410, 2437, 2833, 2889, 3246]`

The affected original TEST indices were:

`[1093, 1690, 1858, 2292, 2837, 2856, 3473]`

### 3.2 Training Dataset Difference Between U-Net and Mask R-CNN

Student 4 confirmed that the U-Net was trained on all 2,944 original TRAIN images, including the seven background-only annotations.

In contrast, Mask R-CNN was trained on 2,937 images after excluding those seven invalid annotations.

| Training dataset property | Student 4: U-Net | Student 5: Mask R-CNN |
|---|---:|---:|
| Original TRAIN images | 2,944 | 2,944 |
| Images used for training | 2,944 | 2,937 |
| Invalid TRAIN annotations included | 7 | 0 |
| Original VAL images | 736 | 736 |
| Primary TEST images | 3,669 | 3,669 |

This difference was documented to maintain transparency in the comparison.

Both models were evaluated using the same TEST images and the same binary Pet IoU protocol. However, because their training populations were not identical, the observed accuracy difference cannot be attributed exclusively to their architectures.

No retraining was performed after identifying this difference.

## 4. Training Procedure

Mask R-CNN was optimized using its built-in multi-task loss:

\[
L =
L_{\mathrm{classifier}} +
L_{\mathrm{box}} +
L_{\mathrm{mask}} +
L_{\mathrm{objectness}} +
L_{\mathrm{RPN\,box}}
\]

The five components jointly optimize region classification, bounding-box refinement, instance-mask prediction, and region proposal quality.

| Hyperparameter | Setting |
|---|---|
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Batch size | 1 |
| Maximum epochs | 10 |
| Random seed | 42 |
| Training precision | Mixed precision (FP16 autocast) |
| Initial gradient scale | 128 |
| GPU | NVIDIA RTX 3050 Laptop GPU, 4 GB |

Three learning rates were evaluated independently, with identical initialization and training settings apart from the learning rate.

Each experiment started from the COCO-pretrained Mask R-CNN architecture with newly initialized task-specific prediction layers.

The checkpoint for each run was selected using the highest validation Mask AP averaged across IoU thresholds from 0.50 to 0.95. TEST data was not used for hyperparameter selection.

## 5. Hyperparameter Tuning

**Table 2.3 — Instance Segmentation Validation Comparison**

| Learning rate | Selected epoch | Box AP50 | Box AP50:95 | Mask AP50 | Mask AP50:95 | Latency (ms/image) |
|---|---:|---:|---:|---:|---:|---:|
| 0.0001 | 10 | 98.9977% | 82.4097% | 99.9801% | 74.6793% | 46.80 |
| 0.0005 | 8 | 99.9199% | 83.6872% | 98.9865% | 76.0457% | 41.31 |
| **0.001** | **7** | 98.9935% | 83.6269% | 98.9894% | **76.6503%** | 41.55 |

The learning rate of 0.001 achieved the highest validation Mask AP50:95 and was selected as the final configuration. Its improvement over learning rate 0.0005 was approximately 0.60 percentage points.

The training curves showed decreasing training loss across all three configurations. Validation performance fluctuated, and the highest Mask AP did not always coincide with the minimum validation loss. This demonstrates the importance of selecting checkpoints using the task-specific validation metric.

The selected final checkpoint was from **epoch 7 with learning rate 0.001**.

The latency values in Table 2.3 were recorded during the original validation experiments. They are distinct from the later standardized FP16 benchmark.

**Figure references:**

- `results/figures/instance_segmentation/training_validation_loss.png`
- `results/figures/instance_segmentation/validation_mask_ap_curves.png`
- `results/figures/instance_segmentation/val_ap_vs_learning_rate.png`
- `results/figures/instance_segmentation/accuracy_vs_inference_cost.png`
- `results/figures/instance_segmentation/val_box_mask_ap_comparison.png`

## 6. Final Instance Segmentation Results

The selected model was evaluated on all 3,669 original TEST images.

Bounding-box and instance-mask AP were evaluated using confidence-ranked detections and a mask probability threshold of 0.5. The external image resizing limited the longest input side to 512 pixels.

| Metric | VAL | Full TEST |
|---|---:|---:|
| Box AP50 | 98.9935% | 98.7119% |
| Box AP50:95 | 83.6269% | 83.8870% |
| Mask AP50 | 98.9894% | 98.8266% |
| Mask AP50:95 | 76.6503% | 75.5041% |

The final Mask AP50:95 decreased by approximately 1.15 percentage points from validation to TEST, indicating relatively stable performance on unseen images under the selected evaluation protocol.

The supplementary evaluation excluding the seven invalid TEST annotations yielded:

| Metric | Valid-annotation TEST |
|---|---:|
| Box AP50 | 98.9101% |
| Box AP50:95 | 84.0655% |
| Mask AP50 | 98.8266% |
| Mask AP50:95 | 75.5041% |

The full TEST split was retained as the primary evaluation because it preserves the official TEST image population. The valid-annotation subset provides additional context on the dataset's annotation defects.

## 7. Comparison With Semantic Segmentation

To compare Mask R-CNN with Student 4's U-Net, both models were evaluated using the same original TEST images and binary pet-region metric.

The comparison protocol used 256 × 256 prediction and annotation masks, excluded ground-truth border pixels from scoring, and accumulated intersection and union globally across images.

For Mask R-CNN, the detection score threshold and mask probability threshold were tuned using validation images only. The selected thresholds were 0.90 and 0.30, respectively. The masks from all retained pet detections were combined into one binary pet-region mask.

The shared Mask R-CNN Pet IoU evaluation used FP32 inference.

### 7.1 Quantitative Comparison

| Shared Pet IoU evaluation | Student 4: U-Net | Student 5: Mask R-CNN |
|---|---:|---:|
| Full TEST, 3,669 images | 93.1620% | **96.0909%** |
| Valid-annotation subset, 3,662 images | 93.4484% | **96.4229%** |

Mask R-CNN improved full TEST binary Pet IoU by approximately **2.9289 percentage points** over U-Net.

The shared comparison demonstrates that the selected instance segmentation model achieved better overall pet-region overlap under the agreed evaluation protocol.

However, this result alone does not establish superiority for every application, as model complexity, training-data filtering, and inference latency are also relevant.

### 7.2 Qualitative Comparison With U-Net

A direct qualitative comparison was performed using four identical Oxford-IIIT Pet TEST images, with original TEST indices:

- 0
- 100
- 500
- 2000

Student 4 exported binary U-Net predictions using the final epoch-20 checkpoint with normal preprocessing. Each mask was saved as a 256 × 256 PNG, with 0 representing background and 255 representing pet foreground.

The corresponding Mask R-CNN predictions were generated using the selected epoch-7 checkpoint.

For every selected image, the comparison figure shows four columns:

1. Original RGB image
2. Ground-truth pet mask
3. Student 4's U-Net prediction
4. Student 5's Mask R-CNN prediction

Ground-truth border pixels are shown in gold and excluded from the Pet IoU calculation.

The Mask R-CNN predictions used FP32 inference, detection score threshold 0.90, and mask probability threshold 0.30.

**Per-image qualitative comparison results:**

| Original TEST index | U-Net Pet IoU | Mask R-CNN Pet IoU | Difference |
|---|---:|---:|---:|
| 0 | 89.4902% | **96.4664%** | +6.9762 pp |
| 100 | 81.7018% | **84.5212%** | +2.8194 pp |
| 500 | 90.0245% | **96.8915%** | +6.8670 pp |
| 2000 | 96.0480% | **99.3578%** | +3.3098 pp |

Mask R-CNN achieved higher Pet IoU on all four selected TEST examples.

For TEST image 0, Mask R-CNN improved the cat segmentation IoU from 89.49% to 96.47%.

For TEST image 100, both models experienced greater difficulty segmenting the dog, but Mask R-CNN retained a smaller advantage of approximately 2.82 percentage points.

For TEST image 500, Mask R-CNN produced stronger overlap with the kitten foreground, improving Pet IoU by approximately 6.87 percentage points.

For TEST image 2000, both models performed well on the kitten, while Mask R-CNN achieved approximately 99.36% Pet IoU.

These examples illustrate differences in pet-region prediction quality between semantic and instance segmentation. They are illustrative selected examples rather than a substitute for the full TEST evaluation.

**Figure reference:**

`results/figures/instance_segmentation/unet_vs_maskrcnn_comparison.png`

**Per-image results CSV:**

`results/figures/instance_segmentation/unet_vs_maskrcnn_comparison.csv`

### 7.3 Comparison Limitations

Although both models were evaluated on identical TEST images, the training datasets were not completely identical.

Student 4 trained U-Net on all 2,944 original TRAIN images, including seven images whose annotations did not contain pet foreground.

Student 5 trained Mask R-CNN on 2,937 TRAIN images after excluding the same seven invalid annotations.

Consequently, the observed accuracy difference reflects the combined effects of model architecture, pretraining, training configuration, and dataset filtering.

The comparison is valid as a same-TEST-image performance evaluation, but it is not a perfectly controlled architecture-only ablation experiment.

## 8. Inference Cost

### 8.1 Original Mask R-CNN Inference Benchmark

The selected Mask R-CNN was originally benchmarked using FP16 autocast, batch size 1, 50 warm-up iterations, and 300 synchronized timed iterations on an NVIDIA RTX 3050 Laptop GPU.

The benchmark included model forward inference, detection filtering, mask combination, binarization, and resizing to the common output resolution. Image loading, external preprocessing, and CPU-to-GPU transfer were excluded.

| Measurement | Mask R-CNN |
|---|---:|
| GPU | RTX 3050 Laptop, 4 GB |
| Mean latency | 36.509 ms/image |
| Median latency | 35.067 ms/image |
| P95 latency | 45.665 ms/image |
| Estimated throughput | 27.39 FPS |
| Peak allocated GPU memory | 430.28 MiB |
| Total parameters | 43.92 million |

Student 4's original U-Net benchmark reported a mean latency of 6.388 ms/image and an estimated throughput of 156.54 FPS using an RTX 4050 Laptop GPU.

The original measurements were conducted on different GPUs and used different model-specific postprocessing operations. Therefore, the original timing difference could not be attributed solely to model architecture.

For a more controlled computational comparison, a supplementary benchmark was subsequently performed on the same GPU.

### 8.2 Supplementary Same-Hardware Benchmark

Student 4 benchmarked the final U-Net (epoch 20) and Mask R-CNN (epoch 7) models on the same NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM.

Both checkpoints were loaded successfully, and the Mask R-CNN checkpoint was verified using its SHA-256 checksum.

The benchmark used the following common protocol:

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU
- PyTorch: 2.11.0+cu128
- Torchvision: 0.26.0+cu128
- Batch size: 1
- Precision: FP16 autocast
- Dataset: Identical 32 deterministic original TEST images
- Warm-up iterations: 50 per model
- Timed iterations: 300 per model
- Timing method: `time.perf_counter()`
- CUDA synchronization before and after each timed inference
- Only one model loaded onto the GPU at a time
- Output: 256 × 256 binary pet mask

The exact original TEST indices were:

`[0, 118, 236, 354, 473, 591, 709, 828, 946, 1064, 1183, 1301, 1419, 1538, 1656, 1774, 1893, 2011, 2129, 2248, 2366, 2484, 2603, 2721, 2839, 2958, 3076, 3194, 3313, 3431, 3549, 3668]`

The benchmark included the full model forward pass, internal model processing, and binary pet-mask construction.

For U-Net, the timed operations included model inference, argmax, and binary pet-mask construction.

For Mask R-CNN, the timed operations included model inference, detection filtering, instance-mask union, binarization, and resizing to 256 × 256.

The following operations were excluded:

- Image loading
- External preprocessing
- CPU-to-GPU transfers
- Model loading
- File saving

Each model retained its normal preprocessing and internal input resolution. The measurements therefore compare complete inference-and-mask-construction pipelines rather than identical neural network operations.

**Table — Same-Hardware Inference Benchmark**

| Metric | U-Net | Mask R-CNN |
|---|---:|---:|
| Selected checkpoint epoch | 20 | 7 |
| Total parameters | 24,436,659 | 43,922,395 |
| Mean latency (ms) | 7.1606 | 27.9146 |
| Median latency (ms) | 7.1739 | 27.0474 |
| P95 latency (ms) | 8.6071 | 31.9317 |
| Latency standard deviation (ms) | 0.8481 | 2.9318 |
| Estimated FPS | 139.65 | 35.82 |
| Baseline allocated GPU memory (MiB) | 118.52 | 246.07 |
| Peak allocated GPU memory (MiB) | 143.22 | 344.97 |
| Additional peak GPU memory (MiB) | 24.71 | 98.90 |

Under this same-hardware benchmark, U-Net achieved approximately **3.90 times the inference throughput** of Mask R-CNN.

Relative to Mask R-CNN, U-Net had approximately:

- 74.35% lower mean inference latency
- 73.05% lower P95 latency
- 58.48% lower peak allocated GPU memory
- 44.36% fewer model parameters

These findings demonstrate the lower computational requirements of U-Net under the measured conditions.

### 8.3 Accuracy Versus Computational Cost

The two models exhibited a clear trade-off between segmentation accuracy and inference efficiency.

| Metric | U-Net | Mask R-CNN |
|---|---:|---:|
| Full TEST Pet IoU | 93.1620% | **96.0909%** |
| Valid-subset TEST Pet IoU | 93.4484% | **96.4229%** |
| Same-GPU mean latency (ms) | **7.1606** | 27.9146 |
| Same-GPU P95 latency (ms) | **8.6071** | 31.9317 |
| Same-GPU estimated FPS | **139.65** | 35.82 |
| Same-GPU peak GPU memory (MiB) | **143.22** | 344.97 |
| Total parameters | **24.44M** | 43.92M |

Mask R-CNN improved full TEST Pet IoU by **2.9289 percentage points** compared with U-Net.

However, Mask R-CNN required approximately **3.90 times the mean inference time** on the same GPU and had substantially higher peak GPU memory usage.

These findings suggest that U-Net is more suitable when inference speed and memory efficiency are priorities, whereas Mask R-CNN offers higher pet-region overlap under the evaluated conditions and additionally provides instance-level detections and bounding boxes.

The two systems differ in architecture, pretraining, training-data filtering, and model-specific input resolutions. Therefore, the measured results compare the two complete trained systems rather than isolating the effects of architecture alone.

The same-hardware benchmark was performed in one full run with a fixed model order. Peak GPU memory measurements include model weights and preloaded input tensors.

The benchmark measures model inference and binary-mask construction rather than complete end-to-end application latency.

The original individual benchmarks were retained as hardware-specific measurements. The same-hardware RTX 4050 measurements are used for the direct computational comparison.

**Unified benchmark script:**

`src/benchmark_segmentation_comparison.py`

**Raw benchmark results:**

`results/segmentation_comparison/same_gpu_benchmark/`

These benchmark files were prepared by Student 4 for integration into the shared repository.

## 9. Qualitative Evaluation

Representative TEST examples were generated to compare original RGB images, ground-truth foreground masks, and final Mask R-CNN predictions with predicted bounding boxes.

Additional examples were generated for the background-only annotation problem to illustrate how incomplete ground truth can affect evaluation.

A direct comparison between Student 4's U-Net and Student 5's Mask R-CNN was also generated for four identical TEST images.

The comparison figure shows original images, ground-truth masks, semantic segmentation predictions, and instance segmentation predictions side by side, with corresponding per-image Pet IoU.

**Figure references:**

- `results/figures/instance_segmentation/final_test_predictions.png`
- `results/figures/instance_segmentation/invalid_annotation_examples.png`
- `results/figures/instance_segmentation/unet_vs_maskrcnn_comparison.png`

## 10. Limitations

The main limitations of this study were:

- Fourteen incomplete foreground annotations were identified across TRAIN and TEST, potentially affecting training and evaluation.
- U-Net used all 2,944 original TRAIN images, while Mask R-CNN excluded seven invalid annotations and trained on 2,937 images.
- Because the models did not use identical training populations or architectures, the measured IoU improvement cannot be attributed exclusively to architecture.
- The models also differed in pretraining and model-specific input resolution.
- Mask R-CNN training was conducted using a single random seed.
- GPU memory limitations required batch size 1 and constrained image processing resolution.
- The COCO-pretrained Mask R-CNN was evaluated as a single pet-instance class, so it did not distinguish between different pet breeds.
- The Oxford-IIIT Pet trimaps do not provide separate identities for multiple pets within the same image.
- The original individual inference benchmarks were conducted on different GPUs.
- The supplementary benchmark addressed the GPU difference but retained model-specific internal processing and input resolutions.
- The same-GPU benchmark was conducted in one full run with a fixed model order.
- Peak GPU memory included model weights and preloaded input tensors.
- Inference benchmarks excluded image loading and CPU-to-GPU transfer overhead.
- The direct qualitative comparison included four selected examples; full TEST global IoU remains the primary accuracy measure.

## 11. Individual Contribution — Student 5

Student 5 was responsible for implementing and evaluating the Mask R-CNN instance segmentation pipeline.

The work included:

- Auditing the dataset and identifying incomplete trimap annotations.
- Converting trimap masks into instance segmentation targets.
- Generating foreground bounding boxes and pet labels.
- Adapting a COCO-pretrained Mask R-CNN architecture.
- Replacing the final box and mask prediction layers.
- Implementing training and validation loops.
- Tuning the learning rate and selecting the best checkpoint using VAL.
- Calculating bounding-box and instance-mask AP.
- Selecting shared binary Pet IoU thresholds using VAL.
- Evaluating the final checkpoint on the full TEST split.
- Performing standardized GPU inference benchmarking.
- Generating training, validation, and accuracy-versus-cost plots.
- Preparing the Mask R-CNN architecture diagram.
- Generating qualitative predictions and annotation-limitation examples.
- Coordinating the shared Pet IoU comparison with Student 4.

Following the quantitative evaluation, Student 5 incorporated Student 4's exported U-Net prediction masks and implemented the direct four-image qualitative comparison.

The resulting comparison figure and per-image IoU results documented the differences between semantic and instance segmentation on identical TEST images.

Student 5 also documented the difference in training dataset sizes and provided the final Mask R-CNN checkpoint, model implementation, and inference benchmark script to Student 4.

Student 4 independently performed the supplementary same-GPU RTX 4050 benchmark using both final checkpoints. Student 5 incorporated those shared measurements into the instance segmentation report to document the accuracy-versus-computational-cost trade-off.

All Mask R-CNN model-selection decisions were performed using validation data, with final TEST evaluation reported separately.
