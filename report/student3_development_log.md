# Student 3 — Classification and Feature Selection

## Implemented Components

- TRAIN-only feature standardisation.
- NumPy implementation of 1-NN and K-NN.
- Euclidean and cosine distance calculations.
- Uniform majority voting with nearest-neighbour tie-breaking.
- K-NN hyperparameter grid search.
- Accuracy, Macro-F1 and confusion matrix evaluation.
- mRMR feature selection.
- Classification and computational cost visualisations.
- Reproducible Jupyter demonstration notebook.

## Experimental Protocol

- TRAIN: 2944 images.
- VAL: 736 images.
- TEST: 3669 images.
- Number of classes: 37.
- Number of feature representations: 9.
- K-NN values: 3, 5, 9, 15.
- Distance metrics: Euclidean and cosine.
- Total grid-search configurations: 72.
- Total final TEST evaluations: 21.

All hyperparameters were selected using validation accuracy.
The TEST set was reserved for final evaluation.

## Main Results

| Representation | Features | VAL Accuracy | TEST Accuracy |
|---|---:|---:|---:|
| Colour | 88 | 14.27% | 5.26% |
| LBP | 170 | 13.99% | 7.30% |
| GLCM | 40 | 9.10% | 6.35% |
| HOG | 4356 | 11.41% | 8.89% |
| Pooled HOG | 144 | 9.38% | 6.79% |
| Handcrafted | 4798 | 13.99% | 9.59% |
| Swin-Tiny | 768 | 92.12% | 90.00% |
| BoVW | 200 | 11.41% | 8.83% |
| ALL | 5766 | 71.60% | 68.36% |

The table reports tuned K-NN performance.

## mRMR Results

| Selected Features | VAL Accuracy | TEST Accuracy |
|---|---:|---:|
| 20 | 80.84% | 81.47% |
| 50 | 88.45% | 87.27% |
| 100 | 90.35% | 88.74% |

All selected features belonged to the Swin-Tiny backbone.

Independent verification confirmed correct feature matrix
integration and substantially higher relevance scores
for Swin-Tiny features.

## Main Findings

- Swin-Tiny achieved the highest classification accuracy.
- K-NN outperformed 1-NN on all nine representations.
- Combining all feature representations reduced accuracy
  compared with Swin-Tiny alone.
- mRMR-100 reduced the ALL representation by 98.27%.
- mRMR-100 improved TEST accuracy by 20.39 percentage points
  compared with the original ALL representation.

## Computational Cost

Feature extraction benchmarks were collected by Students 1 and 2.

Student 3 measured mRMR selection times and K-NN prediction
times for all grid-search configurations.

Extraction benchmarks used different hardware and sample sizes
and should not be interpreted as strictly controlled comparisons.

### Benchmark Hardware and Conditions

- Student 1: Intel Core i7-11370H, 15.79 GiB RAM.
- Student 2: Intel Core i7-14650HX, 15.78 GiB RAM.
- Student 3: AMD Ryzen 7 5700U, 13.85 GiB system-reported RAM,
  8 physical cores, 16 logical cores, Python 3.11.9.

Student 2 benchmarked frozen Swin-Tiny and SIFT + BoVW
using 64 TRAIN images on the CPU.

Model loading and vocabulary training were excluded from
Student 2's extraction timings.

Memory measurements represent maximum observed process RSS,
not memory consumption per image or GPU memory.

Student 1's memory benchmark used 736 VAL images.
The handcrafted extraction timing of 21.8 ms/image was
measured separately from the 24.90-second memory benchmark.

K-NN prediction timings include feature standardisation
and classification using the cached feature matrices.

Extraction benchmarks used different hardware and sample
sizes and are therefore not strictly controlled comparisons.

## Verification

- Seven nearest-neighbour unit tests passed.
- All 72 validation configurations were reproduced successfully.
- All 21 final TEST experiments were completed.
- All 21 confusion matrices were generated.

## Deliverables

- Classification source code.
- Nearest-neighbour unit tests.
- Validation and TEST result CSV files.
- Confusion matrices and predictions.
- mRMR selected feature indices and method counts.
- Classification and computational cost figures.
- Demonstration notebook.

Results directory: results/classification/

Notebook: notebooks/student3_demo.ipynb