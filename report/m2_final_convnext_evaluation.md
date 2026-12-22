# Final ConvNeXt-Tiny classification results

## Selection and verification
The planned random search jointly sampled six hyperparameters over 30 independent trials; all completed, with no failures. Trials 1–7 ran on Tesla T4 (133.34 min recorded epoch time), and Trials 8–30 on RTX 4060 Laptop GPU (258.84 min). Total recorded epoch time was 392.18 min. The submitted code-hash differences correspond to Windows CRLF versus Linux LF line endings. Timings across hardware are descriptive, not controlled benchmarks.

Selection used validation accuracy, then macro-F1, with the initial best ConvNeXt included as a reference. Trial 15 was frozen before TEST. LR=3.662023804e-5, WD=0.0002266710536, batch=8, head dropout=0, smoothing=0.1, augmentation multiplier=0.5, AdamW with cosine schedule, seed 42, max 20 epochs and patience 5. Best epoch 5 (10 completed). Training time 9.78 min, RTX 4060 Laptop GPU. The checkpoint SHA-256 is:

`c286571a7e21c2348b8afa1d43daf56db276d94ef20ecdc29aca9e35fe5ccffb`

The original weights are 111,449,171 bytes (106.2862 MiB), distributed separately. Strict checkpoint loading in Colab reproduced all 736 validation predictions, the saved confusion matrix, accuracy and macro-F1 exactly. No further training occurred.

## Final performance
| Model | VAL accuracy (%) | VAL macro-F1 (%) |
|---|---:|---:|
| MS1 Swin-Tiny + KNN | 92.1196 | 92.0940 |
| ResNet-50 best | 94.7011 | 94.7197 |
| Swin-Tiny best | 95.3804 | 95.4170 |
| Initial ConvNeXt-Tiny best | 96.6033 | 96.6194 |
| Final ConvNeXt-Tiny Trial 15 | 96.7391 | 96.7731 |

The final configuration improved by 0.1359 percentage points (one image) over the original best ConvNeXt and 4.6196 pp over MS1 on VAL. These are descriptive gains, not evidence of statistical significance.

| Metric | VAL | TEST |
|---|---:|---:|
| Images | 736 | 3669 |
| Correct | 712 | 3444 |
| Incorrect | 24 | 225 |
| Accuracy (%) | 96.7391 | 93.8675 |
| Macro-F1 (%) | 96.7731 | 93.7146 |
| Cross-entropy (unsmoothed) | 0.2501 | 0.3118 |

The TEST accuracy is 2.8716 pp below VAL. Repeated validation selection, a single seed and differences between trainval and official TEST populations limit generalization estimates. TEST was not used to select the model. The most frequent TEST confusion was American Pit Bull Terrier → Staffordshire Bull Terrier (33), followed by Ragdoll → Birman (17). The final model has 27,848,581 trainable parameters and 106.2862 MiB saved weights.

TEST evaluation: Tesla T4, FP32, TF32 disabled, 224 × 224, batch 16, 30.6338 s measured evaluation wall time (excluding setup, warm-up and figure generation), 2.9892 ms/image synchronized forward-only latency. This is not comparable to pure KNN prediction latency or timings from a different GPU.

## Evidence and reproduction
All 30 trial summaries, validation arrays, matrices, histories and plots are in `results/ms2/classification/convnext_random_search/`, without weights. Final checkpoint reproduction, TEST predictions, summary, per-class metrics, confusion matrix and deterministic first six correct/incorrect examples are in `results/ms2/classification/convnext_final_test/`. The exported TEST evidence was independently recalculated from the label and prediction arrays; all metrics, named rows and confusion matrix matched.

Use the existing CUDA-enabled environment and the original winning checkpoint. The Colab notebook is `notebooks/final_convnext_test.ipynb` (requires the evaluation package and original trial ZIP in Drive). The local verification command is:

```powershell
python -u src/milestone2/classification/evaluate_final_convnext.py --results results/ms2/classification/convnext_random_search --splits splits --checkpoint "path/to/trial_15/best_weights.pt" --output results/ms2/classification/convnext_final_test --data-root data --download --mode verify
```

TEST has already been completed. Do not rerun for model selection or delete the test-start guard. For the original controlled run, TEST used `--mode test --confirm-frozen-test` after a successful VAL verification in the same environment. The submitted notebook is the procedure; exported output artifacts document execution.
