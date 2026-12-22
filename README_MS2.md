# CSE480 Machine Vision — Milestone 2

Ain Shams University, Faculty of Engineering, Mechatronics Engineering, Fall 2026.

Oxford-IIIT Pet: fine-grained classification, semantic segmentation and instance segmentation. Milestone 1 remains documented in README.md and the m1-final tag.

## Final results

| Model | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| MS1 Swin-Tiny + KNN | 92.1196% | 92.0940% |
| ResNet-50 | 94.7011% | 94.7197% |
| Swin-Tiny | 95.3804% | 95.4170% |
| Initial ConvNeXt-Tiny | 96.6033% | 96.6194% |
| Final tuned ConvNeXt-Tiny | 96.7391% | 96.7731% |

The 30/30 random-search trials completed. ConvNeXt-Tiny Trial 15 was selected on validation only, with LR 3.662023804e-5, weight decay 2.266710536e-4, batch 8, dropout 0, label smoothing 0.1, augmentation multiplier 0.5, AdamW, seed 42, best epoch 5. The frozen model reproduced 736/736 saved validation predictions; the completed held-out TEST accuracy is **93.8675%** (3,444/3,669), macro-F1 **93.7146%**. No classifier TEST data was used in tuning.

| Segmentation model | Native full TEST results | Shared TEST Pet IoU | Same-GPU mean inference |
|---|---|---:|---:|
| U-Net | mIoU 81.2529%; pixel accuracy 93.5207% | 93.1620% | 8.2339 ms/image |
| Mask R-CNN | Mask AP50:95 75.5041%; Box AP50:95 83.8870% | 96.0909% | 31.5612 ms/image |

The committed same-GPU benchmark CSV is authoritative; earlier student reports give 7.1606 and 27.9146 ms/image. U-Net has a 3.83x throughput advantage in the accepted same-GPU run. Native semantic mIoU and instance AP measure different tasks. Classification compute timings across different GPU devices are not controlled architecture comparisons.

## Getting started

Use the existing Python environment and original saved splits. The combined demonstration requires numpy, pandas, IPython and a Jupyter notebook kernel. If Jupyter tooling is absent, install it in the existing virtual environment:

```powershell
python -m pip install jupyter nbconvert ipykernel
python -m ipykernel install --user --name cse480-machine-vision --display-name "CSE480 Machine Vision"
```

Run from the repository root:

```powershell
python src/milestone2/audit_final_submission.py
python -m unittest discover -s tests -p "test_convnext_search_plan.py" -v
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 --ExecutePreprocessor.kernel_name=cse480-machine-vision notebooks/m2_final_team_demo.ipynb
```

The audit reads the recorded evidence, recomputes validation metrics for all 30 random-search trials and the final TEST metrics, checks split digests, compares segmentation records, and checks the frozen checkpoint's verification metadata. It does not start training or invoke new model inference. The notebook displays the saved figures, tables and predictions. A standalone HTML export is provided at notebooks/m2_final_team_demo.html. The combined notebook was executed with IPython against the saved source evidence; it can be re-executed with Jupyter using the command above.

## Individual reproducibility materials

- ResNet-50: notebooks/student1_ms2_demo.ipynb and notebooks/student1_ms2_gpu_verification.ipynb; report/m2_student1_resnet50_verification.md.
- Swin-Tiny: report/student2_ms2_development_log.md, results/ms2/classification/swin_tiny/.
- Initial ConvNeXt-Tiny: notebooks/student3_ms2_demo.ipynb; report/student3_ms2_convnext.md.
- U-Net: notebooks/student4_semantic_segmentation_demo.ipynb; README_semantic.md; Student4_Semantic_Segmentation_Report.md.
- Mask R-CNN: notebooks/student5_mask_rcnn_demo.ipynb; report/student5_instance_segmentation.md.
- Final tuning and inference: notebooks/convnext_final_random_search.ipynb and notebooks/final_convnext_test.ipynb; report/m2_final_convnext_evaluation.md. The original run completed before this submission guide.

## Checkpoints and submission

The repository contains code and evidence, not trained model weights. Keep separately distributed checkpoints accessible to the team and the instructor. The selected weights for the final model are inside trial_15.zip at trial_15/best_weights.pt, SHA-256 c286571a7e21c2348b8afa1d43daf56db276d94ef20ecdc29aca9e35fe5ccffb.

To validate that the separate original ZIP is present and correct, without performing inference:

```powershell
python src/milestone2/audit_final_submission.py --checkpoint "$HOME\Downloads\trial_15.zip"
```

The ZIP can alternatively be extracted and the path to the .pt file passed with --checkpoint. Before submitting, ensure all five original selected model checkpoints and the final random-search winner are available via the team-approved storage. Checkpoint availability for the other five models is not verified by the combined demonstration.

The report is report/CSE480_Milestone2_Report.pdf (editable .docx also included). Use the final merged main commit, tagged m2-final only after verification and report approval. Do not rerun the held-out TEST to select or change parameters, delete the test-start guard, commit raw images, or commit model weights/recovery files.
