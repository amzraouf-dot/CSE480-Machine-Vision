# CSE480 Machine Vision – Milestone 1

Ain Shams University, Faculty of Engineering, Mechatronics Department, Fall 2026.
Oxford-IIIT Pet breed classification (37 classes). Repository snapshot:
`339772e60af15e15da74da3e425924347b28d2db`.

## Contents
- `src/`, `tests/`: original merged team implementation and tests.
- `splits/`: official trainval stratified 80/20 (seed 42), plus untouched official test indices.
- `features/`: final TRAIN/VAL/TEST caches for all nine representations, labels and JSON dictionaries.
- `results/`: original tables and plots, all 72 configurations, 21 TEST prediction/confusion matrix records, mRMR subsets, costs, and reported BoVW vocabulary-validation measurements transcribed from Student 2's log.
- `notebooks/student3_demo.ipynb`: executed reproducible demonstration.
- `report/`: complete team report, development logs, and package verification.

## Setup and quick reproduction (Windows PowerShell)
From the extracted project root:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests/test_nearest_neighbor.py -v
python -m ipykernel install --user --name cse480-machine-vision --display-name "CSE480 Machine Vision"
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/student3_demo.ipynb
```
The notebook uses the cached arrays and reproduces all 72 VAL accuracies. It displays the saved TEST and mRMR results without re-tuning on TEST. The original reported times are retained; machine timing will vary.

## File layout and data download
The final handcrafted caches are in `features/handcrafted/{split}_{descriptor}_full.npy`
with `{split}_labels_full.npy`. The other three groups use
`features/{backbone,bovw/k200,all}/X_{split}.npy` and `y_{split}.npy`.
Equivalent individual family exports can be generated via `python -m src.export_feature_sets`;
the package avoids redundant copies of identical matrices. Intermediate 64/128-resolution
feature matrices and K=100/500 BoVW caches/vocabularies are not included, because they
were not in the supplied handover and are not needed for final cached classification.

Raw dataset images and pretrained model checkpoint files are not bundled. For extraction
experiments, download the official dataset into `data/` (internet required):
```powershell
python -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet(root='data', split='trainval', download=True); OxfordIIITPet(root='data', split='test', download=True)"
```
Use the existing split indices. The backbone extraction script downloads ImageNet-1K weights
on first use. See `src/create_splits.py`, `src/backbone.py`, `src/bovw.py`,
`src/extract_dataset_features.py` and `src/compare_preprocessing.py`.
BoVW vocabulary training requires TRAIN SIFT caches; see `python -m src.bovw --help`.
The SIFT keypoint example supplied by Student 2 is included in
`results/figures/sift_keypoints.png` and the report. With the dataset installed,
`python -m src.bovw` generates a keypoint example. The team roster and discussion roles are listed in the final report. Do not use TEST to choose settings.

All final cached data are checked in the verification log. The original git history is not
embedded in this ZIP; the shared repository remains authoritative. The team must add the final
report to the shared repository and tag the agreed milestone commit `m1-final` once complete.
