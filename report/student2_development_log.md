# CSE480 Machine Vision – Milestone 1
## Student 2 Development Log

**Project:** Oxford-IIIT Pet Breed Classification  
**Environment:** VS Code, Python, PyTorch, GitHub  
**Student role:** Dataset preparation, pretrained transformer, Bag of Visual Words and feature integration.

### Step 1 – Environment setup
**Status: Completed**

- Cloned the shared GitHub repository.
- Created and activated a Python virtual environment.
- Installed the project's Python dependencies.
- Verified the required libraries could be imported.

**Purpose:** Establish a consistent development environment for the project.

### Step 2 – Git branch and files
**Status: Completed**

Created the development branch `student-2-features`.

Created the following source files:

- `src/dataset.py`
- `src/backbone.py`
- `src/bovw.py`
- `src/feature_integration.py`

**Purpose:** Keep Student 2's implementation separate from the other students until reviewed and integrated.

### Step 3 – Dataset download
**Status: Completed**

Downloaded the Oxford-IIIT Pet dataset using `torchvision.datasets.OxfordIIITPet`.

Verified the official dataset sizes:

| Dataset | Images |
|---|---:|
| Trainval | 3,680 |
| Test | 3,669 |
| Total | 7,349 |

**Purpose:** Obtain the classification dataset while preserving its official test partition.

**Issue encountered:** The initial download was stored outside the GitHub project folder because the script was executed from the parent directory.

**Solution:** Moved the downloaded dataset into the repository's `data/` directory and verified it using `download=False`, avoiding another download.

### Step 4 – Dataset splitting
**Status: Completed**

Implemented `src/create_splits.py` using stratified splitting.

Configuration:
- Random seed: 42
- Training proportion: 80% of official trainval
- Validation proportion: 20% of official trainval
- Official TEST split: unchanged

Results:

| Split | Images |
|---|---:|
| TRAIN | 2,944 |
| VAL | 736 |
| TEST | 3,669 |

Saved:
- `splits/train_indices.npy`
- `splits/val_indices.npy`
- `splits/test_indices.npy`

Verified that TRAIN and VAL have no overlapping indices.

**Issue encountered:** `create_splits.py` was accidentally created in `src/src/`, causing an incorrect dataset path.

**Solution:** Moved the script into the correct `src/` directory, corrected the folder structure and reran the script successfully.

### Step 5 – Shared dataset loader
**Status: Implementation prepared; verification pending**

The updated `src/dataset.py` will:
1. Load the official dataset from local storage.
2. Read the saved split indices.
3. Use PyTorch `Subset` to select the requested images.
4. Return a reusable dataset object for TRAIN, VAL or TEST.

Proposed interface:

```python
train = load_dataset("train")
val = load_dataset("val")
test = load_dataset("test")
```

**Purpose:** Ensure all three students use identical image selections and breed labels.

### Next planned steps

- Test and verify the shared dataset loader.
- Push the tested dataset module and split files to GitHub.
- Integrate the dataset module into the main branch.
- Implement frozen transformer feature extraction.
- Implement SIFT and Bag of Visual Words.
- Integrate feature matrices with Student 1's handcrafted features.
- Prepare the required documentation, experiments and visualisations.

### Important experimental rules

- Fit learned preprocessing statistics and vocabularies using TRAIN only.
- Use VAL for choosing configurations.
- Keep the official TEST set unchanged and reserve it for final evaluation.
- Use the same saved split indices and class labels throughout the project.
- Avoid repeatedly downloading the dataset or pretrained weights.

### Step 5 – Shared Dataset Loader
**Status: Completed and verified**

Implemented `src/dataset.py` using `torchvision.datasets.OxfordIIITPet`, NumPy and PyTorch `Subset`.

The loader accepts three options: `train`, `val` and `test`. It reads the previously saved split indices and loads the corresponding images without downloading the dataset again.

**Verification command:**
`python -m src.dataset`

**Results:**

| Split | Images | First image size | First breed label |
|---|---:|---|---:|
| TRAIN | 2,944 | 460 × 500 | 33 |
| VAL | 736 | 500 × 441 | 1 |
| TEST | 3,669 | 300 × 225 | 0 |

All three splits loaded successfully without errors.

**Outcome:** The dataset interface is ready to be shared with Students 1 and 3 for consistent feature extraction and classification.

### Step 6 – GitHub Version Control

**Issue encountered:** Git rejected the initial commit with the error `Author identity unknown` because the local Git username and email were not configured.

**Solution:** Configured Git's `user.name` and `user.email`, then retried the commit and push.

**Purpose:** Ensure code changes are recorded with the correct author and can be shared with the other team members.

**Status:** Git configuration and successful push pending verification.

### Step 7 – Shared Dataset Integration

**Status: Completed**

The dataset implementation was successfully merged from `student-2-features` into the shared `main` branch.

- Original implementation commit: `89d02f7`
- GitHub merge commit: `5b4a869`
- Pull request status: Merged and closed
- Merge conflicts: None

**Outcome:** All team members can now obtain the shared dataset loader, stratified split indices and documentation from the main branch.

**Next task:** Implement pretrained transformer feature extraction using the shared dataset loader.