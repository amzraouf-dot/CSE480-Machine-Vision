from pathlib import Path
import nbformat as nbf


nb = nbf.v4.new_notebook()

nb.cells = [

    nbf.v4.new_markdown_cell("""
# CSE480 Machine Vision — Milestone 1

## Student 3: Classification and Feature Selection

This notebook demonstrates pet breed classification using
1-NN, K-NN and mRMR feature selection.

The dataset contains 37 breeds.

- TRAIN: 2944 images
- VAL: 736 images
- TEST: 3669 images

All standardisation and feature selection are fitted
using TRAIN data only.
"""),

    nbf.v4.new_code_cell("""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from IPython.display import display

ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "src" / "evaluation.py").exists()
)

sys.path.insert(0, str(ROOT))

from src.evaluation import grid_search_knn

FEATURES = ROOT / "features"
RESULTS = ROOT / "results/classification"

print("Project root:", ROOT)
"""),

    nbf.v4.new_markdown_cell("""
## 1. Reproduce the K-NN grid search

We evaluate nine feature representations using:

- K = 3, 5, 9, 15
- Euclidean and cosine distances
- Uniform majority voting

Total configurations: 9 × 4 × 2 = 72.

The best configuration for each representation
is selected using validation accuracy only.
"""),

    nbf.v4.new_code_cell("""
handcrafted = [
    "color", "lbp", "glcm",
    "hog", "pooled_hog", "handcrafted"
]

folders = {
    "backbone": FEATURES / "backbone",
    "bovw": FEATURES / "bovw/k200",
    "all": FEATURES / "all"
}

feature_sets = handcrafted + list(folders)

reproduced = []

for name in feature_sets:

    print("Evaluating:", name)

    if name in handcrafted:

        p = FEATURES / "handcrafted"

        X_train = np.load(p / f"train_{name}_full.npy")
        X_val = np.load(p / f"val_{name}_full.npy")

        y_train = np.load(p / "train_labels_full.npy")
        y_val = np.load(p / "val_labels_full.npy")

    else:

        p = folders[name]

        X_train = np.load(p / "X_train.npy")
        X_val = np.load(p / "X_val.npy")

        y_train = np.load(p / "y_train.npy")
        y_val = np.load(p / "y_val.npy")

    grid, best = grid_search_knn(
        X_train, y_train.ravel(),
        X_val, y_val.ravel()
    )

    grid.insert(0, "Feature_Set", name)

    reproduced.append(grid)

reproduced = pd.concat(reproduced, ignore_index=True)

print("Total configurations:", len(reproduced))
"""),

    nbf.v4.new_markdown_cell("""
## 2. Verify reproducibility

Compare the newly calculated validation accuracies
against the previously saved experiment results.

Execution times may vary between runs.
"""),

    nbf.v4.new_code_cell("""
saved = pd.read_csv(RESULTS / "all_grid_search.csv")

keys = ["Feature_Set", "K", "Distance"]

a = reproduced.sort_values(keys).reset_index(drop=True)
b = saved.sort_values(keys).reset_index(drop=True)

assert len(a) == len(b) == 72
assert a[keys].equals(b[keys])

assert np.allclose(
    a["VAL_Accuracy"],
    b["VAL_Accuracy"]
)

print("All 72 validation accuracies reproduced successfully.")
"""),

    nbf.v4.new_markdown_cell("""
## 3. Table 1.3 — Grid search results

Validation accuracy (%) for all 72 configurations.
"""),

    nbf.v4.new_code_cell("""
table = reproduced.pivot(
    index="Feature_Set",
    columns=["K", "Distance"],
    values="VAL_Accuracy"
)

display((table * 100).round(2))
"""),

    nbf.v4.new_markdown_cell("""
## 4. Table 1.2 — Final classification results

The following table displays the previously saved TEST
results. TEST data is not used for hyperparameter tuning.
"""),

    nbf.v4.new_code_cell("""
summary = pd.read_csv(RESULTS / "final_test_summary.csv")

display(summary.round(4))
"""),

    nbf.v4.new_markdown_cell("""
## 5. Table 1.4 — mRMR feature selection

mRMR selects relevant and non-redundant features
from the combined ALL representation.

The selected subsets contain 20, 50 and 100 features.

The K-NN configuration remains fixed at K = 15
with cosine distance.
"""),

    nbf.v4.new_code_cell("""
mrmr = pd.read_csv(RESULTS / "mrmr_test_results.csv")

display(mrmr.round(4))

methods = pd.read_csv(
    RESULTS / "mrmr_feature_method_counts.csv"
)

display(methods)
"""),

    nbf.v4.new_markdown_cell("""
## Conclusion

Swin-Tiny achieved the highest classification accuracy.

mRMR reduced the combined representation from 5766
to 100 features while substantially improving accuracy
relative to the original ALL representation.

All hyperparameters were selected using validation data
before final TEST evaluation.
""")
]

nb.metadata = {
    "kernelspec": {
        "display_name": "CSE480 Machine Vision",
        "language": "python",
        "name": "cse480-machine-vision"
    }
}

output = Path("notebooks/student3_demo.ipynb")
output.parent.mkdir(parents=True, exist_ok=True)

nbf.write(nb, output)

print("Notebook created:", output)