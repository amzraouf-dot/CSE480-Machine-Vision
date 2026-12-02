CSE480 Machine Vision – Milestone 1
Student 2 Development Log
Project: Oxford-IIIT Pet Breed Classification
Environment: VS Code, Python, PyTorch, GitHub
Development branch: student-2-features
Student role: Dataset preparation, pretrained transformer features, SIFT and Bag of Visual Words, feature integration, and feature documentation.
Last updated: 2 December 2026
Step 1 – Environment setup
Status: Completed
- Cloned the shared GitHub repository.
- Created and activated a Python virtual environment (.venv).
- Installed the project's Python dependencies.
- Verified that the required libraries could be imported.
Purpose: Establish a consistent development environment for the project.
Step 2 – Git branch and files
Status: Completed

Created the development branch student-2-features to develop and review Student 2's implementation separately before integration into main.

Created or maintained the following modules during Milestone 1:
- src/create_splits.py
- src/dataset.py
- src/backbone.py
- src/bovw.py
- src/evaluate_bovw_1nn.py
- src/feature_integration.py
- src/create_feature_dictionary.py
- src/export_feature_sets.py
- src/benchmark_features.py
- src/visualize_sift.py (SIFT keypoint visualization)
Purpose: Keep the workflow modular and allow the team to reuse the split definitions and extracted features.
Step 3 – Dataset download
Status: Completed

Downloaded the Oxford-IIIT Pet dataset using torchvision.datasets.OxfordIIITPet and checked the official dataset sizes:
Dataset	Images
Trainval	3,680
Test	3,669
Total	7,349


Issue encountered: The initial download was stored outside the GitHub project folder because the script was executed from the parent directory.

Solution: Moved the dataset into the repository's data/ directory and verified it using download=False rather than downloading it again.
Step 4 – Dataset splitting
Status: Completed and verified

Implemented src/create_splits.py using a stratified split of the official trainval partition.
- Random seed: 42.
- TRAIN: 80% of official trainval.
- VAL: 20% of official trainval.
- Official TEST: unchanged.
Split	Images
TRAIN	2,944
VAL	736
TEST	3,669


Saved split indices:
- splits/train_indices.npy
- splits/val_indices.npy
- splits/test_indices.npy
Verified that TRAIN and VAL do not overlap.

Issue encountered: create_splits.py was initially placed in src/src/, which caused an incorrect dataset path.

Solution: Moved the script into src/, corrected the folder structure and reran it successfully.
Step 5 – Shared dataset loader
Status: Completed and verified

Implemented src/dataset.py using torchvision.datasets.OxfordIIITPet, NumPy and PyTorch Subset. The loader reads the saved indices, returns the requested images and labels in a consistent order, and reuses the local dataset without downloading it again.
train = load_dataset("train")
val = load_dataset("val")
test = load_dataset("test")
Verification command:
python -m src.dataset
Results:
Split	Images	First image size	First breed label
TRAIN	2,944	460 × 500	33
VAL	736	500 × 441	1
TEST	3,669	300 × 225	0


Outcome: All three datasets loaded without errors. Students 1 and 3 could reuse the interface for consistent image selection and labels.
Step 6 – GitHub version control
Status: Completed

Issue encountered: Git initially rejected a commit with Author identity unknown because local Git identity had not been configured.

Solution: Configured user.name and user.email, then completed subsequent commits and pushes.

Purpose: Record Student 2's code changes and integrate them through reviewed pull requests rather than modifying shared work directly.
Step 7 – Shared dataset integration
Status: Completed

The dataset loader and saved split definitions were merged from student-2-features into main.
- Original implementation commit: 89d02f7.
- GitHub merge commit: 5b4a869.
- Pull request: merged and closed.
- Merge conflicts: none reported.
Outcome: The shared dataset interface and split indices were available on main before subsequent feature extraction.
Step 8 – Frozen pretrained transformer features
Status: Completed and verified

Implemented src/backbone.py for frozen image embeddings from a pretrained Swin-Tiny transformer.
- Model: swin_tiny_patch4_window7_224.ms_in1k from timm.
- Classification head removed (num_classes=0); model used in evaluation mode with pretrained weights and without fine-tuning.
- Image preprocessing: resize to 224 × 224, convert to tensor, normalize using ImageNet mean and standard deviation.
- Extraction batch size: 8.
- Output: 768 features per image.
- The implementation supports CPU or GPU; the recorded extraction benchmark used CPU.
Saved the feature matrices and class labels under features/backbone/:
File	Shape
X_train.npy	(2944, 768)
X_val.npy	(736, 768)
X_test.npy	(3669, 768)


Corresponding y_train.npy, y_val.npy and y_test.npy files retain the official split labels.

Outcome: A common 768-dimensional pretrained feature representation was generated for every image without training on the TEST set.
Step 9 – SIFT descriptors and Bag of Visual Words
Status: Completed and verified

Implemented src/bovw.py to extract SIFT descriptors from grayscale input images and build Bag of Visual Words (BoVW) histograms.
- Extracted up to 200 SIFT descriptors per image.
- Cached image-level descriptor arrays under features/sift/{split}/{index:05d}.npy to avoid redundant extraction.
- Cached descriptors for all 7,349 images.
- Used TRAIN descriptors only to fit the visual vocabularies.
- Sampled 30 descriptors per TRAIN image, resulting in 88,320 sampled training descriptors of dimension 128.
- Fit MiniBatchKMeans vocabularies for K = 100, 200, 500, with random seed 42, batch size 2048, and n_init=3.
- Saved vocabularies under features/vocabularies/kmeans_{k}.joblib.
- Assigned each image's descriptors to visual words and formed L1-normalized histograms.
Saved all TRAIN, VAL and TEST histograms and corresponding labels under:
- features/bovw/k100/
- features/bovw/k200/
- features/bovw/k500/
Each matrix contains one row per image and one column per visual word. Labels were checked against the transformer feature labels.

Experimental rule: TEST data was not used to train vocabularies or choose K.
Step 10 – BoVW vocabulary-size selection
Status: Completed

Implemented src/evaluate_bovw_1nn.py and evaluated each vocabulary on all 736 validation images using Student 3's shared predict_1nn implementation. The baseline standardizes features using TRAIN statistics.
Vocabulary	Euclidean 1-NN VAL accuracy	Cosine 1-NN VAL accuracy
K = 100	8.56% (63/736)	10.05% (74/736)
K = 200	9.92% (73/736)	9.10% (67/736)
K = 500	8.15% (60/736)	10.87% (80/736)


Final selection: K = 200. The milestone specifies Euclidean 1-NN as the baseline for this decision; among the Euclidean results, K = 200 achieved the highest VAL accuracy. Although K = 500 had the strongest cosine result, cosine was not used to select the final vocabulary.

Saved the six validation prediction outputs under results/bovw_1nn/.

Outcome: Selected features/bovw/k200/ as the BoVW input for the final feature integration. No TEST labels or accuracy results were used to make this selection.
Step 11 – Handcrafted feature integration and alignment checks
Status: Completed and verified

Received Student 1's handcrafted feature matrices and labels, stored under features/handcrafted/:
- train_handcrafted_full.npy, val_handcrafted_full.npy, test_handcrafted_full.npy.
- train_labels_full.npy, val_labels_full.npy, test_labels_full.npy.
- handcrafted_dictionary_96.json.
The handcrafted features use 96 × 96 preprocessing and comprise 4,798 columns per image.

Implemented src/feature_integration.py to concatenate:
Component	Columns	Column indices in ALL
Student 1 handcrafted	4,798	0–4,797
Swin-Tiny	768	4,798–5,565
Selected BoVW (K = 200)	200	5,566–5,765
ALL	5,766	0–5,765


Run command:
python -m src.feature_integration
Saved features/all/X_train.npy, X_val.npy, X_test.npy and the corresponding labels.
Split	Final ALL matrix shape
TRAIN	(2944, 5766)
VAL	(736, 5766)
TEST	(3669, 5766)


Verified split sizes, feature dimensions, finite numeric values and matching label arrays across handcrafted, backbone and BoVW sources. Note: Equal label arrays alone cannot independently prove image-by-image alignment; consistent use of the shared dataset order is also required.
Step 12 – Feature dictionary and exported feature sets
Status: Completed and verified

Implemented src/create_feature_dictionary.py to preserve Student 1's per-column handcrafted metadata and add transformer and BoVW metadata.

The combined dictionary is saved at features/feature_dictionary.json and contains 5,766 per-feature records, aligned with the ALL matrix. The recorded fields include feature index, name, method, how computed, preprocessing and resolution.
Feature method	Number of columns
Color statistics	88
LBP	170
GLCM	40
HOG	4,356
Pooled HOG	144
Swin-Tiny	768
BoVW (K = 200)	200
ALL	5,766


Implemented src/export_feature_sets.py to export the individual handcrafted methods, retaining the same TRAIN/VAL/TEST order and labels. The following nine feature-set configurations are available to Student 3:
1. Color (88).
2. LBP (170).
3. GLCM (40).
4. HOG (4,356).
5. Pooled HOG (144).
6. All handcrafted (4,798).
7. Frozen Swin-Tiny (768).
8. Selected BoVW K = 200 (200).
9. ALL (5,766).
Outcome: The classifier/evaluation stage can load each feature set directly without repeating extraction.
Step 13 – Computational cost measurements
Status: Completed for Student 2 extraction methods

Implemented src/benchmark_features.py and saved measurements in results/feature_extraction_costs.csv.

Student 2 hardware:
- CPU: Intel Core i7-14650HX.
- Installed RAM: 15.78 GiB.
- Benchmark device: CPU (no GPU used for the reported timings).
- Benchmark input: 64 images from TRAIN.
Student 2 method	Average extraction time	Images/sec	Maximum observed process RSS
Frozen Swin-Tiny	113.044 ms/image	8.85	698.16 MiB
SIFT + BoVW K = 200	19.038 ms/image	52.53	730.16 MiB


Swin-Tiny extraction took approximately 7.2348 seconds for 64 images; SIFT + BoVW extraction took approximately 1.2184 seconds for 64 images. Both benchmarks exclude model loading and vocabulary training. Memory figures refer to sampled process resident set size (RSS), not per-image allocation or GPU memory, and should not be interpreted as independently proven absolute process peaks.

For the team's Table 1.5, Student 1 separately supplied these handcrafted measurements:
- Handcrafted resolution: 96 × 96; output: 4,798 features.
- Extraction timing: approximately 21.8 ms/image, measured separately.
- Memory profiling: 736 VAL images, 24.90 seconds, peak observed process RSS 353.09 MiB.
- Student 1 hardware: Intel Core i7-11370H (11th Gen, 3.30 GHz), 15.79 GiB installed RAM.
Interpretation: Student 1 and Student 2 used different processors, image counts and benchmarking procedures. These numbers document computational cost but do not constitute a controlled hardware-to-hardware speed comparison. The Student 1 memory-profiling runtime must not be substituted for its separately reported average extraction time.

Coordination: These measurements and Student 2's hardware specifications were provided for inclusion in Table 1.5. Feature selection and classifier prediction timings remain part of the downstream evaluation work.
Step 14 – SIFT keypoint visualization
Status: Generated

Implemented/used src/visualize_sift.py to draw detected SIFT keypoints over a cat image from the dataset, using OpenCV's rich-keypoint rendering.
- Visualization filename: sift_keypoints.png.
- Output location: results/sift_keypoints.png.
- Circle position indicates the detected keypoint, circle size represents its scale and the line indicates its orientation.
Outcome: Created the SIFT visualization requested for the milestone report. This visualization does not require retraining BoVW or regenerating stored descriptors. The figure can be supplied independently to Student 3 for report inclusion.
Step 15 – Verification, delivery and GitHub merge
Status: Completed

Verified that all nine feature-set configurations have saved TRAIN, VAL and TEST matrices and labels with the expected dimensions. Prepared student2_step5_delivery.zip containing the exported features, selected BoVW vocabulary representation, ALL matrices, feature dictionary and extraction-cost CSV. Verified the ZIP contents and supplied the deliverable to Student 3 for classification experiments.

Submitted Student 2's feature/integration code through GitHub. The recorded integration commit was 0147152 ("Implement feature integration, dictionary, exports, and benchmarks"). The later Git history confirms:
- 27643ce — Merge pull request #5 from student-2-features into main.
- 69dd4e3 — Merge pull request #4 from student-1-handcrafted into main.
- b851244 — Add handcrafted feature memory benchmark.
On 1 December 2026, student-2-features and the fetched origin/main both pointed to b851244; git merge origin/main reported Already up to date, and git status showed a clean working tree. The local feature branch was ahead of its own remote tracking branch because it already contained the main-branch merge history; this was not evidence of an unmerged Student 2 pull request.

Outcome: Student 2's implementation was merged into the team's main branch and the matrices were delivered for downstream analysis. The later standalone SIFT visualization and this documentation update should be tracked separately if the team wants them included in the Git repository.
Experimental rules followed
- Fit vocabulary models and other learned training-dependent statistics on TRAIN only.
- Use VAL to select the BoVW vocabulary size; final choice was K = 200 under the specified Euclidean 1-NN baseline.
- Keep the official TEST partition unchanged and reserve it for final evaluation.
- Keep the same split indices and class labels across feature methods.
- Reuse cached images, descriptors and pretrained weights instead of repeating expensive downloads or extraction.
- Record differing hardware and benchmark methods transparently when comparing computational costs.
Milestone 1 handoff status
Student 2 implementation, verification and feature delivery are complete. Student 3 is responsible for downstream K-NN evaluation, feature selection and their associated timing results. The team is responsible for assembling the final report, including the SIFT figure, Table 1.5 and final evaluation findings.