# CSE480 Machine Vision – Milestone 1

**Milestone 2:** see [README_MS2.md](README_MS2.md) for the final deep-learning results, demonstration and evaluation protocol.

Ain Shams University, Faculty of Engineering, Mechatronics Department, Fall 2026.

Oxford-IIIT Pet Breed Classification — 37 classes.

## Contents

- `src/`: Complete team implementation.
- `tests/`: Automated unit tests.
- `splits/`: Stratified TRAIN/VAL indices (80/20, seed 42) and official TEST indices.
- `features/`: Feature matrices, labels and feature dictionaries, supplied with the complete feature package.
- `results/`: Experimental CSV tables, figures, confusion matrices, mRMR results and computational costs.
- `notebooks/student3_demo.ipynb`: Reproducible classification demonstration.
- `report/`: Final milestone report and development documentation.

## 1. Installation

Run the following commands from the project root using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

## 2. Dataset

Oxford-IIIT Pet contains 7,349 images representing 37 breeds.

| Split | Images |
|---|---:|
| TRAIN | 2,944 |
| VAL | 736 |
| TEST | 3,669 |

Download the dataset if it is not already available:

```powershell
python -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet(root='data', split='trainval', download=True); OxfordIIITPet(root='data', split='test', download=True)"
```

Use the existing saved split indices to preserve reproducibility.

## 3. Automated Tests

Run all unit tests:

```powershell
python -m pytest -v
```

The documented test execution successfully passed all 90 tests.

## 4. Official Preprocessing Experiment

The final preprocessing study evaluates a full factorial grid of 72 configurations:

- Resolution: 64, 96 and 128 pixels.
- Filtering: None, mean, Gaussian and median.
- Contrast: None, histogram equalisation and contrast stretching.
- Intensity normalisation: Off and on.

Total configurations: 3 × 4 × 3 × 2 = 72.

All configurations are evaluated using the same 442-dimensional handcrafted representation and Euclidean 1-NN classifier with TRAIN-only feature standardisation.

### Run the official experiment

```powershell
python -m src.compare_preprocessing_grid
```

### Generate figures from saved results

```powershell
python -m src.plot_preprocessing_grid
```

### Official experimental results

- `results/tables/preprocessing_grid_72.csv`
- `results/tables/preprocessing_top10.csv`
- `results/figures/preprocessing/grid_72_heatmap.png`
- `results/figures/preprocessing/accuracy_vs_cost.png`

### Selected preprocessing configuration

| Parameter | Selected value |
|---|---|
| Resolution | 96 × 96 |
| Filtering | None |
| Contrast adjustment | None |
| Intensity normalisation | Off |
| Validation accuracy | 18.21% |
| Extraction time | 19.409 ms/image |
| Time reduction compared with 128 × 128 baseline | 33.11% |

The 72-configuration grid supersedes the earlier preprocessing comparison and is the authoritative source for the final report.

The complete grid is computationally intensive. For a short demonstration, use the saved results and plotting script.

## 5. Handcrafted Feature Extraction

The final handcrafted representation uses three descriptor families:

| Descriptor | Features |
|---|---:|
| Colour statistics and histograms | 88 |
| LBP | 170 |
| GLCM | 40 |
| HOG | 4,356 |
| Pooled HOG | 144 |
| **Total** | **4,798** |

The main implementation files are:

- `src/preprocessing.py`
- `src/color_features.py`
- `src/lbp.py`
- `src/glcm.py`
- `src/hog.py`
- `src/handcrafted.py`

### Visual demonstrations

```powershell
python -m src.visualize_preprocessing
python -m src.visualize_color
python -m src.visualize_lbp
python -m src.visualize_glcm
python -m src.visualize_hog
python -m src.visualize_breed_comparison
```

### Direct preprocessing effects on descriptors

```powershell
python -m src.analyze_preprocessing_feature_effects
```

This supplementary experiment measures descriptor sensitivity using 100 fixed TRAIN images.

## 6. Frozen Backbone and BoVW

The frozen Swin-Tiny backbone produces 768-dimensional feature vectors from 224 × 224 RGB images.

SIFT with Bag of Visual Words produces 200-dimensional histograms using the selected visual vocabulary.

The combined ALL representation contains 5,766 features.

Relevant implementation files:

- `src/backbone.py`
- `src/bovw.py`
- `src/feature_integration.py`
- `src/create_feature_dictionary.py`
- `src/benchmark_bovw_accuracy_cost.py`

Raw dataset images and pretrained model checkpoints are not bundled in the source repository. Internet access may be required for initial dataset and pretrained-weight downloads.

BoVW vocabulary fitting uses TRAIN descriptors only.

## 7. Cached Feature Layout

The classification scripts expect the following cache structure:

```text
features/
├── handcrafted/
├── backbone/
├── bovw/
│   └── k200/
├── all/
└── feature_dictionary.json
```

Handcrafted matrices use:

```text
{split}_{descriptor}_full.npy
{split}_labels_full.npy
```

Backbone, BoVW and ALL matrices use:

```text
X_train.npy
X_val.npy
X_test.npy
y_train.npy
y_val.npy
y_test.npy
```

Install the separately supplied feature package if the cached matrices are not included in the GitHub download.

The intermediate SIFT descriptors and additional BoVW vocabularies are only needed for reproducing the corresponding extraction and vocabulary experiments.

## 8. Demonstration Notebook

The demonstration notebook is:

```text
notebooks/student3_demo.ipynb
```

Register the Python environment:

```powershell
python -m ipykernel install --user --name cse480-machine-vision --display-name "CSE480 Machine Vision"
```

Execute the notebook:

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 --ExecutePreprocessor.kernel_name=cse480-machine-vision notebooks/student3_demo.ipynb
```

The notebook uses cached feature matrices to reproduce all 72 K-NN validation configurations and display the saved TEST and mRMR results.

Reported execution time: approximately 48.26 seconds. Runtime varies according to hardware.

## 9. Final Results

| Representation | Features | VAL Accuracy | TEST Accuracy |
|---|---:|---:|---:|
| Handcrafted | 4,798 | 13.99% | 9.59% |
| Swin-Tiny | 768 | 92.12% | 90.00% |
| BoVW | 200 | 11.41% | 8.83% |
| ALL | 5,766 | 71.60% | 68.36% |
| mRMR-100 | 100 | 90.35% | 88.74% |

The selected final baseline is frozen Swin-Tiny with K-NN, K = 5 and cosine distance.

The final report documents the experimental methodology, architecture, results, computational costs, limitations and individual contributions.

## 10. Reproducibility and Submission

- Use the existing dataset split indices.
- Fit learned transformations using TRAIN only.
- Select experimental configurations using VAL.
- Do not use TEST to optimise experimental settings.
- Use the final cached feature package for cached classification.
- Refer to the `m1-final` tag for the approved milestone submission.

Repository: https://github.com/amzraouf-dot/CSE480-Machine-Vision

Milestone submission: https://github.com/amzraouf-dot/CSE480-Machine-Vision/tree/m1-final

