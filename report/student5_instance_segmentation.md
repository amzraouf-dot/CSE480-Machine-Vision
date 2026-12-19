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

**Figure reference:** `mask_rcnn_architecture.png`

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

### Annotation quality issue

A dataset audit identified 14 images with background-only annotations despite visibly containing pets: seven in TRAIN and seven in TEST.

The seven invalid TRAIN annotations were excluded from Mask R-CNN training, leaving 2,937 valid training samples. No validation images were excluded.

The original split-index files were preserved. The seven affected TEST images were retained for primary evaluation and represented as empty ground-truth targets for the full-split AP calculation. A supplementary valid-annotation evaluation was also reported to quantify the effect of these annotation defects.

## 4. Training Procedure

The Mask R-CNN was optimized using its built-in multi-task loss:

\[
L=L_{\mathrm{classifier}}+
L_{\mathrm{box}}+
L_{\mathrm{mask}}+
L_{\mathrm{objectness}}+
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

**Figure references:** `training_validation_loss.png`, `validation_mask_ap_curves.png`, `val_ap_vs_learning_rate.png`, `accuracy_vs_inference_cost.png`, `val_box_mask_ap_comparison.png`.

## 6. Final Instance Segmentation Results

The selected model was evaluated on all 3,669 original TEST images. Predictions were evaluated using confidence-ranked detections, an instance-mask binarization threshold of 0.5, and a maximum external input side length of 512 pixels.

| Metric | VAL | Full TEST |
|---|---:|---:|
| Box AP50 | 98.9935% | 98.7119% |
| Box AP50:95 | 83.6269% | 83.8870% |
| Mask AP50 | 98.9894% | 98.8266% |
| Mask AP50:95 | 76.6503% | 75.5041% |

The final Mask AP50:95 decreased by approximately 1.15 percentage points from validation to TEST, indicating relatively stable performance on unseen images under the selected evaluation protocol.

The supplementary evaluation excluding the seven invalid TEST annotations yielded a Box AP50 of 98.9101%, Box AP50:95 of 84.0655%, Mask AP50 of 98.8266%, and Mask AP50:95 of 75.5041%.

## 7. Comparison With Semantic Segmentation

To compare Mask R-CNN with Student 4's U-Net fairly, both models were evaluated using the same original TEST images and binary pet-region metric.

The comparison protocol used 256 × 256 prediction and annotation masks, excluded ground-truth border pixels from scoring, and accumulated intersection and union globally across images.

For Mask R-CNN, the detection score threshold and mask probability threshold were tuned using validation images only. The selected thresholds were 0.90 and 0.30, respectively. The masks from all retained detections were combined into one binary pet-region mask.

| Shared Pet IoU evaluation | U-Net | Mask R-CNN |
|---|---:|---:|
| Full TEST, 3,669 images | 93.1620% | **96.0909%** |
| Valid-annotation subset, 3,662 images | 93.4484% | **96.4229%** |

Mask R-CNN improved full TEST binary Pet IoU by approximately **2.93 percentage points** over U-Net.

The shared comparison demonstrates that the selected instance segmentation model achieved better overall pet-region overlap under the agreed evaluation protocol. However, this result alone does not establish superiority for every application, as model complexity and inference latency are also relevant.

## 8. Inference Cost

The selected Mask R-CNN was benchmarked using FP16 autocast, batch size 1, 50 warm-up iterations, and 300 synchronized timed iterations on an RTX 3050 Laptop GPU.

The benchmark included model forward inference, detection filtering, mask combination, binarization, and resizing to the common output resolution. Image loading, external preprocessing, and CPU-to-GPU transfer were excluded.

| Measurement | Mask R-CNN |
|---|---:|
| Mean latency | 36.509 ms/image |
| Median latency | 35.067 ms/image |
| P95 latency | 45.665 ms/image |
| Estimated throughput | 27.39 FPS |
| Peak allocated GPU memory | 430.28 MiB |
| Total parameters | 43.92 million |

Student 4's U-Net reported a mean latency of 6.388 ms/image and an estimated throughput of 156.54 FPS using an RTX 4050 Laptop GPU.

Although U-Net had substantially lower measured latency, this comparison was conducted on different GPUs. Therefore, the timing difference cannot be attributed solely to the model architectures.

The results illustrate an accuracy-versus-computational-cost tradeoff: Mask R-CNN achieved higher binary Pet IoU but required a larger model and greater measured inference time.

## 9. Qualitative Evaluation

Representative TEST examples were generated to compare original RGB images, ground-truth foreground masks, and the final Mask R-CNN predictions with predicted bounding boxes.

Additional examples were generated for the background-only annotation problem to illustrate how incomplete ground truth can affect evaluation.

**Figure references:** `final_test_predictions.png`, `invalid_annotation_examples.png`.

## 10. Limitations

The main limitations of this study were:

- Fourteen incomplete foreground annotations were identified across TRAIN and TEST, potentially affecting model training and evaluation.
- The model was trained and evaluated using a single random seed.
- GPU memory limitations required batch size 1 and constrained image processing resolution.
- The COCO-pretrained Mask R-CNN was evaluated as a single pet-instance class, so it did not distinguish between different pet breeds.
- The Oxford-IIIT Pet trimaps do not provide separate identities for multiple pets within the same image.
- The semantic and instance models were benchmarked on different GPUs, limiting the strength of direct inference-speed conclusions.
- Inference benchmarks excluded image-loading and host-to-device transfer overhead.

## 11. Individual Contribution — Student 5

Student 5 was responsible for implementing and evaluating the Mask R-CNN instance segmentation pipeline.

The work included dataset auditing, converting trimap masks into instance segmentation targets, generating bounding boxes, adapting the COCO-pretrained architecture, replacing the final predictors, implementing training and validation loops, tuning the learning rate and checkpoint epoch, calculating box and mask AP, selecting shared Pet IoU thresholds on VAL, and performing full TEST evaluation.

Student 5 also implemented standardized GPU inference benchmarking, generated prediction visualizations and experimental figures, prepared the Mask R-CNN architecture diagram, and coordinated the shared binary Pet IoU comparison with Student 4.

All model-selection decisions were performed using validation data, with final TEST evaluation reported separately.