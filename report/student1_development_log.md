# Student 1 Development Log — Milestone 1

**Course:** CSE480 — Machine Vision  
**Project:** Oxford-IIIT Pet Breed Classification  
**Student:** Ahmed Mokhtar Zahed  
**ID:** 23P0081  
**Development period:** 30 November–1 December 2026  
**Documentation date:** 2 December 2026  
**Development branch:** `student-1-handcrafted`

## 1. Scope and objectives

Student 1 was responsible for image preprocessing, handcrafted feature extraction, descriptor integration, testing, preprocessing evaluation, feature caching and extraction benchmarking. The objective was to provide consistent numerical image representations for the shared classification pipeline.

## 2. Development timeline

The following retrospective timeline is based on the supplied branch commit history. Merge commits are not treated as evidence of individual implementation.

| Date | Commit | Development activity |
|---|---|---|
| 2026-11-30 | `96eb1e7` | Shared project structure and configuration initialized. |
| 2026-11-30 | `f1cde6d` | Initial preprocessing progress saved. |
| 2026-11-30 | `22e889f` | Preprocessing algorithms, tests and visualizations completed. |
| 2026-11-30 | `2383000` | Preprocessing implementation and visualizations finalized. |
| 2026-11-30 | `a328f5e` | Handcrafted colour features implemented and tested. |
| 2026-11-30 | `d814b1e` | Uniform Local Binary Pattern (LBP) descriptor implemented. |
| 2026-11-30 | `8624a2b` | Grey-Level Co-occurrence Matrix (GLCM) texture features implemented. |
| 2026-11-30 | `f84a2f4` | Histogram of Oriented Gradients (HOG) and pooled HOG implemented. |
| 2026-11-30 | `fb829f6` | Handcrafted feature integration and tests completed. |
| 2026-11-30 | `89d02f7` | Shared Oxford-IIIT Pet dataset loader implemented and verified. |
| 2026-11-30 | `d104797` | Handcrafted extraction benchmark added. |
| 2026-12-01 | `0c7ba72` | Dataset feature extraction, alignment verification and dictionaries added. |
| 2026-12-01 | `75509aa` | Student 1 handcrafted features and preprocessing evaluation completed. |

## 3. Implementation and testing

| Component | Implementation | Test file |
|---|---|---|
| Preprocessing | `src/preprocessing.py` | `tests/test_preprocessing.py` |
| Colour features | `src/color_features.py` | `tests/test_color_features.py` |
| Uniform LBP | `src/lbp.py` | `tests/test_lbp.py` |
| GLCM | `src/glcm.py` | `tests/test_glcm.py` |
| HOG and pooled HOG | `src/hog.py` | `tests/test_hog.py` |
| Combined handcrafted features | `src/handcrafted.py` | `tests/test_handcrafted.py` |

Colour features describe image colour distributions; LBP and GLCM describe complementary texture properties; HOG describes local gradient orientation, and pooled HOG provides a more compact gradient representation. The combined handcrafted representation supports comparison of individual and integrated descriptors.

Supporting scripts include `src/dataset.py`, `src/create_splits.py`, `src/test_dataset_integration.py`, `src/extract_dataset_features.py`, `src/generate_feature_dictionary.py`, `src/verify_feature_alignment.py` and `src/verify_final_features.py`. These support shared dataset loading, feature generation, column documentation and alignment verification.

The listed tests and verification scripts are repository evidence of testing work. A fresh test execution and exact pass count were not recorded when compiling this retrospective log.

## 4. Preprocessing experiments

The preprocessing comparison evaluated nine configurations using 442 features and 736 validation images. The saved results are in `results/tables/preprocessing_comparison.csv`.

| Configuration | Resolution | Correct / 736 | Validation accuracy (%) | Extraction (ms/image) | Prediction (s) |
|---|---:|---:|---:|---:|---:|
| Baseline | 128 | 134 | 18.2065 | 28.630 | 0.078601 |
| Mean filtering | 128 | 131 | 17.7989 | 30.251 | 0.062782 |
| Gaussian filtering | 128 | 126 | 17.1196 | 30.597 | 0.055224 |
| Median filtering | 128 | 119 | 16.1685 | 31.699 | 0.119109 |
| Equalization | 128 | 114 | 15.4891 | 30.938 | 0.085123 |
| Stretching | 128 | 132 | 17.9348 | 30.562 | 0.093006 |
| Normalization | 128 | 132 | 17.9348 | 32.665 | 0.059757 |
| Resize only | 96 | 134 | 18.2065 | 18.393 | 0.054022 |
| Resize only | 64 | 127 | 17.2554 | 10.716 | 0.057606 |

### Final preprocessing decision

Resize-only preprocessing at 96 × 96 was selected. It matched the 128 × 128 baseline accuracy while reducing extraction time per image by approximately 35.76% (1.56× speedup). The 64 × 64 configuration was faster but produced lower validation accuracy. None of the tested filtering or enhancement configurations surpassed the baseline accuracy. These findings apply to the saved 442-feature validation experiment, not necessarily to every classifier or feature representation.

Relevant scripts include `src/compare_preprocessing.py`, `src/compare_full_handcrafted.py`, `src/evaluate_baseline_1nn.py` and `src/plot_preprocessing_results.py`.

## 5. Feature generation and handoff

Cached full TRAIN, VAL and TEST matrices were generated at 96 × 96 and 128 × 128. Each resolution contains colour, LBP, GLCM, HOG, pooled HOG, combined handcrafted features and corresponding labels. The local 96-resolution cache contains 21 full matrix/label files; the 128-resolution cache contains 21 full files and seven additional 10-image sample files.

The selected 96-resolution cache is stored in `features/baseline_96/`; the comparison cache is in `features/baseline_128/`. Large matrices are ignored by Git in the inspected working branch and can be transferred separately while preserving the directory structure. Source code, dictionaries and alignment scripts support reproducibility and integration with the other students' work.

## 6. Computational benchmarking

The saved `results/tables/handcrafted_benchmark.csv` records the following extraction benchmark, associated with `src/benchmark_handcrafted.py`:

| Metric | Recorded value |
|---|---:|
| Sample count | 30 |
| Resolution | 128 × 128 |
| Feature count | 8,542 |
| Mean extraction time | 0.0319619621 s/image (31.962 ms/image) |

This benchmark uses a different feature count and sample size from the 442-feature preprocessing comparison. The timings must not be treated as directly equivalent. The supplied benchmark CSV does not contain hardware or memory measurements, so no such values are claimed here.

## 7. Experimental figures and tables

The repository includes the following Student 1 deliverables:

- `results/figures/preprocessing/preprocessing_comparison.png`
- `results/figures/preprocessing/preprocessing_accuracy.png`
- `results/figures/preprocessing/resolution_comparison.png`
- `results/figures/color/color_histograms.png`
- `results/figures/lbp/lbp_visualization.png`
- `results/figures/glcm/glcm_visualization.png`
- `results/figures/hog/hog_visualization.png`
- `results/figures/breed_comparison/breed_feature_comparison.png`
- `results/tables/sample_color_features.csv`
- `results/tables/sample_glcm_features.csv`
- `results/tables/preprocessing_comparison.csv`
- `results/tables/handcrafted_benchmark.csv`

## 8. Technical challenges and decisions

- **Resolution versus cost:** The validation comparison justified selecting 96 × 96 rather than retaining the higher-cost 128 × 128 baseline.
- **Preprocessing choice:** The tested enhancements and filters did not improve the saved baseline validation accuracy, supporting a simpler resize-only pipeline.
- **Feature integration:** Dedicated extraction, dictionary and verification scripts address consistent feature ordering and label alignment across the shared pipeline.
- **Storage and reproducibility:** Cached matrices are kept separately from tracked source code to avoid unnecessary repository size; the original extraction scripts remain available for regeneration.

## 9. Milestone summary

The Student 1 contribution covers preprocessing, handcrafted descriptor implementation, integration, associated tests, comparative experiments, visualizations and computational benchmarking. The selected preprocessing configuration and cached feature matrices provide inputs for subsequent feature integration and classification.

**Evidence and limitations:** This retrospective log was compiled on 2 December 2026 using the supplied commit history, repository file listings, local cache listing and two experimental CSV outputs. Experiments were not rerun for this document. The student should review the contribution attribution and all recorded details before committing it.
