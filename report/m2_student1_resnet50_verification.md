# ResNet-50 — Student 1 verification and analysis

**Omar Medhat Hamdy (23P0026)** | Validation only

## Saved experiment audit (completed)

All eight committed sets of predictions, ground-truth labels, confusion matrices,
training histories and summaries were independently checked with
`audit_resnet50_val.py`. The audit recalculates accuracy and macro-F1, verifies
the earliest best epoch, stopping condition and recorded cosine schedule,
and compares split file SHA-256 hashes. All eight passed. No TEST images were
loaded or evaluated; the TEST index file was hashed solely for integrity.

| Model/configuration | Correct / 736 | VAL accuracy | VAL macro-F1 | Errors |
|---|---:|---:|---:|---:|
| MS1 backbone KNN (k=5, cosine, uniform) | 678 | 92.1196% | 92.0940% | 58 |
| MS2 ResNet-50 baseline | 680 | 92.3913% | 92.4080% | 56 |
| MS2 ResNet-50 trial 5 | 697 | 94.7011% | 94.7197% | 39 |

The selected run (LR 1e-5, weight decay 1e-4) improved by 2.3098 percentage
points over the baseline and 2.5815 points over the best MS1 validation model.
The latter corresponds to 19 fewer errors, a relative reduction of 32.76%.
These are descriptive results from the same validation split and a single seed,
not estimates of independent test performance or statistical significance.

The most frequent errors were Bengal → Egyptian Mau (4), Boxer → American
Bulldog (3), American Pit Bull Terrier → Miniature Pinscher (2),
Ragdoll → Birman (2), Russian Blue → British Shorthair (2), and
Shiba Inu → Abyssinian (2). The 30 directed error pairs account for all 39
errors. Breed names were resolved using the original dataset. The named
predictions, full error table and six correct/six incorrect examples are
included in the verification artifacts.

## Computational cost

Trial 5: 23,583,845 trainable parameters, 90.2584 MiB saved weights,
20.687 minutes measured training/validation epoch time; 2.9591 ms/image
synchronized T4 forward-pass validation timing (batch 16). The MS1 KNN
prediction timing of 0.3407 ms/image excluded feature extraction; it is not
comparable with the neural-network forward time. No speedup is claimed.

## Checkpoint reproduction and GPU benchmark (completed)

The original Trial 5 checkpoint was strictly reloaded in Google Colab on
a Tesla T4. The recovery checkpoint's stored best weights matched exactly,
and all 736 validation predictions and the confusion matrix were reproduced
without a mismatch. Accuracy and macro-F1 were 94.7011% and 94.7197%.
The selected checkpoint is 94,642,815 bytes (90.2584 MiB); its SHA-256 is
`2c12df9845872f39d52234a5270d83c60499fb63270ab4de71f02d509e856fa6`.

Benchmark environment: Tesla T4, PyTorch 2.14.1+cu130, torchvision
0.29.1+cu130, CUDA 13.0, Python 3.13.18, FP32, 224×224 input. Each batch
size used 30 warm-up iterations and 100 measured iterations. Timings are
synchronized GPU forward-pass measurements with synthetic inputs and exclude
data loading and host-to-device transfer.

| Batch size | Mean batch latency (ms) | Mean ms/image | Throughput (images/s) | P95 batch latency (ms) |
|---:|---:|---:|---:|---:|
| 1 | 9.2980 | 9.2980 | 107.55 | 11.4971 |
| 16 | 46.9682 | 2.9355 | 340.66 | 47.2105 |

Batch 16 improves measured throughput by approximately 3.17× compared with
batch 1, while increasing total batch latency. These synthetic-input timings
are separate from the earlier validation forward-pass timing. Direct
cross-architecture speed comparisons require a common GPU and timing protocol.

Evidence: `results/resnet50/verification/checkpoint_verification.json`,
`inference_benchmark.json`, `classification_error_analysis.csv`,
`correct_predictions.png`, and `incorrect_predictions.png` in the same directory.
The separate executed saved-results demonstration remains available as
`notebooks/student1_ms2_demo.ipynb` and its HTML export; the GPU verification
notebook provides the procedure for reproducing the Colab outputs.

No TEST images were evaluated. Team-level architecture selection and final
TEST evaluation remain separate.
