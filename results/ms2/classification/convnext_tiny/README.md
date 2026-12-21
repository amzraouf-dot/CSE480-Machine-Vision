# ConvNeXt-Tiny - Milestone 2 Classification

## Results

- Initial experiments: 8/8 completed.
- Selected configuration: Trial 06.
- Learning rate: 5e-5.
- Weight decay: 1e-4.
- VAL accuracy: 96.6033%.
- VAL macro-F1: 96.6194%.
- Correct predictions: 711/736.
- Total trainable parameters: 27,848,581.
- MS2 TEST evaluation: Not performed.

## Dataset

Oxford-IIIT Pet, 37 breed classes.

The original Milestone 1 classification splits are reused:

- TRAIN: 2944 images.
- VAL: 736 images.
- TEST: 3669 images.

Do not regenerate or modify the split files.

## Environment

See:

- environment.json
- requirements_snapshot.txt

Training and inference were performed using CUDA on
an NVIDIA GeForce RTX 5060 Laptop GPU.

## Reproduce the Baseline

Run from the repository root using the configured
Python environment:

    python -u src/milestone2/classification/train_ms2_classifier.py --model convnext_tiny --device cuda

Use a separate working copy when reproducing the baseline
to avoid overwriting the original experimental artifacts.

## Reproduce the Selected Configuration

Use a separate output directory:

    python -u src/milestone2/classification/train_ms2_classifier_trials.py --model convnext_tiny --device cuda --lr 5e-5 --weight-decay 1e-4 --output-dir reproduction/convnext_trial_06

The shared training protocol uses seed 42, batch size 16,
AdamW, cross-entropy loss, cosine annealing, a maximum of
20 epochs and early stopping patience of five.

Exact numerical reproducibility across different hardware
and software environments is not guaranteed.

## Experiment Artifacts

The root directory contains the baseline experiment.

The trials directory contains trials 02 through 08.

Each experiment contains:

- Training history.
- Validation predictions.
- Validation labels.
- Validation confusion matrix.
- Training and validation curves.
- Experiment summary.

## Comparison Artifacts

- eight_trial_comparison.csv
- selected_model.json
- inference_benchmark.json
- classification_error_analysis.csv
- ms1_ms2_validation_comparison.csv
- ms1_ms2_computational_cost.csv
- comparison_figures/

## Selected Checkpoint

Expected checkpoint location:

    trials/trial_06/best_weights.pt

The checkpoint is distributed separately because its
size exceeds GitHub's normal individual file limit.

Verify the downloaded checkpoint using:

    Get-FileHash results/ms2/classification/convnext_tiny/trials/trial_06/best_weights.pt -Algorithm SHA256

Compare the hash with checkpoint_sha256 in
selected_model.json.

The selected checkpoint has already reproduced the exact
saved validation predictions.

## Demonstration Notebook

    notebooks/student3_ms2_demo.ipynb

The notebook verifies the saved validation metrics and
reproduces the eight-trial comparison without retraining.

## Documentation

    report/student3_ms2_development_log.md
    report/student3_ms2_convnext.md

## Limitations

- Initial experiments use one random seed.
- MS1 and MS2 timing measurements use different hardware.
- Training-time measurement scopes differ slightly between
  the baseline and recoverable training scripts.
- Synthetic GPU inference excludes preprocessing and
  host-to-device transfers.
- The overall winning architecture remains subject to
  the team-wide comparison.
- MS2 TEST evaluation remains locked until final selection.

