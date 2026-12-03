# Student 1 Development Log — Milestone 1

**Course:** CSE480 — Machine Vision  
**Project:** Oxford-IIIT Pet Breed Classification  
**Student:** Ahmed Mokhtar Zahed  
**ID:** 23P0081  
**Development period:** 30 November–3 December 2026  
**Documentation date:** 3 December 2026  
**Development branches:** `student-1-handcrafted` (initial work), `student-1-preprocessing-grid` (final updates)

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
| 2026-12-03 | `77a878f` | Added three descriptor-family interfaces and backward compatibility tests. |
| 2026-12-03 | `fe0969d` | Added the 72-configuration evaluation, CSV results, plotting script and updated histograms. |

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

### Separate descriptor families and verification

The three explicit image-to-vector functions in `src/handcrafted.py` accept preprocessed uint8 RGB images:

| Family | Function | Dimensions at 96 × 96 |
|---|---|---:|
| A — Colour | `extract_color_family` | 88 |
| B — Texture | `extract_texture_family` | 170 LBP + 40 GLCM = 210 |
| C — Gradients | `extract_gradient_family` | 4,356 HOG + 144 pooled HOG = 4,500 |
| Combined | `extract_handcrafted_features` | 4,798 |

`extract_handcrafted_families` exposes all three families. Existing component interfaces, feature order, default arguments and resize-only extraction behaviour were preserved. The selected resolution is passed explicitly as 96 in the final pipeline.

On 3 December 2026, the student reported **83 tests passed in 1.69 seconds** for the Student 1 suite. Tests cover dimensions at 64, 96 and 128, finite values, constant images, repeatability, invalid inputs, component equality and exact numerical compatibility with the original extraction on tested inputs. A PowerShell `Select-String` search of the five handcrafted source files for `skimage`, `HOGDescriptor`, `local_binary_pattern`, `graycomatrix`, `graycoprops`, `greycomatrix` and `greycoprops` returned no matches in the supplied terminal output. This screening is not an exhaustive source audit. The tests were executed locally by the student, not independently repeated for this log.

## 4. Preprocessing experiments

The final reported study is a full factorial grid of 72 configurations: three resolutions (64, 96, 128), four filtering choices (none, mean, Gaussian, median), three contrast choices (none, equalization, stretching), and two normalization choices (off, on). Operations are applied in the order resize, filter, contrast, normalize. Filters use 3 × 3 kernels, with Gaussian sigma 1.0. Intensity operations use the HSV value channel and custom histogram counting where applicable.

All configurations use the same 442-dimensional comparison vector (88 colour + 170 LBP + 40 GLCM + 144 pooled HOG), 2,944 TRAIN images, 736 VAL images, TRAIN-only standardization and Euclidean 1-NN. Full HOG is computed during extraction but excluded from the comparison vector, so extraction timings include that computation. The final full handcrafted representation retains full HOG. No TEST images entered the grid.

### One-change-at-a-time comparison (subset of the 72 runs)

| Configuration | Resolution | Correct / 736 | VAL accuracy (%) | Extraction (ms/image) | Prediction (s) |
|---|---:|---:|---:|---:|---:|
| Resize only | 128 | 134 | 18.2065 | 29.016 | 0.069812 |
| Mean filtering | 128 | 131 | 17.7989 | 28.090 | 0.052197 |
| Gaussian filtering | 128 | 126 | 17.1196 | 31.405 | 0.056525 |
| Median filtering | 128 | 119 | 16.1685 | 38.235 | 0.067962 |
| Equalization | 128 | 114 | 15.4891 | 28.885 | 0.065313 |
| Stretching | 128 | 132 | 17.9348 | 28.414 | 0.06916 |
| Normalization | 128 | 132 | 17.9348 | 27.169 | 0.060201 |
| Resize only | 96 | 134 | 18.2065 | 19.409 | 0.149741 |
| Resize only | 64 | 127 | 17.2554 | 11.372 | 0.09622 |

### Final preprocessing decision

Three configurations tied at 134/736 correct (18.2065%): resize-only at 96 (19.409 ms/image), resize-only at 128 (29.016 ms/image), and mean filtering plus stretching at 128 with normalization off (34.668 ms/image). Ranking by correct predictions, then extraction time, then configuration name selects **96 × 96 resize-only**, with VAL macro-F1 of 17.0373%. Its measured extraction time is 33.11% lower than the 128 resize-only configuration (approximately 1.49× speedup). The 64 resize-only configuration is faster but less accurate. No configuration exceeded the tied maximum.

The full grid was run after the existing TEST results were known; it used only TRAIN and VAL and confirmed the previously used pipeline. No new independent holdout evaluation is claimed. The original nine-run study and the separate LBP-only grid are retained as historical/local work but are not used as numerical evidence in the final report.

Sources: `src/compare_preprocessing_grid.py`, `src/plot_preprocessing_grid.py`, `results/tables/preprocessing_grid_72.csv` and `results/tables/preprocessing_top10.csv`. Both figures were regenerated locally from the grid CSV without rerunning extraction.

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

Final preprocessing deliverables:

- `results/figures/preprocessing/preprocessing_comparison.png` — same TRAIN example, original 128 × 128 baseline and six independent operations, with L1-normalized HSV value histograms on shared scales.
- `results/figures/preprocessing/resolution_histogram_comparison.png` — original image and all three resized images, with normalized histograms.
- `results/figures/preprocessing/grid_72_heatmap.png` — validation accuracy for all 72 combinations.
- `results/figures/preprocessing/accuracy_vs_cost.png` — validation accuracy versus measured extraction time.
- `results/tables/preprocessing_grid_72.csv` and `results/tables/preprocessing_top10.csv`.
- `src/visualize_preprocessing.py`, `src/compare_preprocessing_grid.py` and `src/plot_preprocessing_grid.py`.

Other handcrafted deliverables:

- `results/figures/color/color_histograms.png`
- `results/figures/lbp/lbp_visualization.png`
- `results/figures/glcm/glcm_visualization.png`
- `results/figures/hog/hog_visualization.png`
- `results/figures/breed_comparison/breed_feature_comparison.png`
- `results/tables/sample_color_features.csv`
- `results/tables/sample_glcm_features.csv`
- `results/tables/handcrafted_benchmark.csv`

The old preprocessing accuracy plot and image-only resolution comparison are superseded in the final report. The original tracked files are preserved for history. The LBP-only experiment is excluded from the final preprocessing commit.

## 8. Technical challenges and decisions

- **Resolution versus cost:** The full factorial grid confirms the 96 × 96 resize-only selection without changing the existing feature pipeline.
- **Controlled comparison:** Excluding full HOG from the comparison vector keeps its dimension constant across resolutions, while the final extraction retains all descriptors.
- **Family interfaces:** Added explicit family functions and regression tests without changing the existing component calculations or order; no regeneration of the existing matrices is required on the basis of these tested changes.
- **Visualization:** Added original and resized image histograms with common axes and normalized counts; selection is based on VAL accuracy, not visual appearance.
- **Storage and reproducibility:** Cached matrices remain separate from tracked source where ignored. Selected figures were explicitly force-added because `results/figures/` is ignored. The team must verify cache delivery and dictionary availability for submission.

## 9. Milestone summary and handoff

Student 1 completed preprocessing, handcrafted descriptors, family interfaces, integration, comparative evaluation, visualizations and associated tests. The selected 96 × 96 representation contains 4,798 features and is compatible with the existing integrated 5,766-feature representation. The supplied Git log confirms that `77a878f` and `fe0969d` were pushed to `origin/student-1-preprocessing-grid`. Final report updates, merge into main, cache delivery verification and coordinated milestone tagging remain submission tasks; they are not claimed complete here.

**Evidence and limitations:** Updated on 3 December 2026 from the original development log, supplied 72-grid CSV and top-ten CSV, local terminal outputs, generated figure listings and Git history. No experiments or tests were independently rerun for this document. Contribution attribution, final repository contents and submission status should be reviewed by the student and team before submission.
