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

The largest directed error pairs by zero-based label ID were 5→11 (4 cases),
8→1 (3 cases), and 2→21, 26→6, 27→9 and 31→0 (2 cases each).
The committed per-class metrics, complete confusion-pair table and prediction
index table enable reproduction. Breed names and image samples are resolved
from the original dataset in the GPU notebook rather than assumed.

## Computational cost

Trial 5: 23,583,845 trainable parameters, 90.2584 MiB saved weights,
20.687 minutes measured training/validation epoch time; 2.9591 ms/image
synchronized T4 forward-pass validation timing (batch 16). The MS1 KNN
prediction timing of 0.3407 ms/image excluded feature extraction; it is not
comparable with the neural-network forward time. No speedup is claimed.

## Remaining execution: checkpoint and GPU benchmark

The audit above does **not** reload the model; the selected weights remain
in the owner's Google Drive. Run
`notebooks/student1_ms2_gpu_verification.ipynb` on a GPU with that checkpoint.
It strictly loads the weights, fingerprints the file, checks the recovery
checkpoint when available, repeats prediction on the exact VAL indices,
compares every output with the saved predictions, and generates named error
analysis and correct/incorrect example figures. It measures synchronized
batch-1 and batch-16 forward-only latency with 30 warmups and 100 measured
iterations per batch. Report the actual GPU, software versions and timing
scope; comparisons across GPUs are not controlled.

The GPU outputs must be collected and committed before claiming exact
checkpoint reproduction or fresh benchmark completion. The separate
`notebooks/student1_ms2_demo.ipynb` and HTML export demonstrate the executed
saved-results audit without needing a GPU.
