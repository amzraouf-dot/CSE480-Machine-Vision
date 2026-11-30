
from pathlib import Path
import argparse

import cv2
import joblib
import numpy as np

from sklearn.cluster import MiniBatchKMeans
from src.dataset import load_dataset


# ==========================================
# Project configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "figures"
SIFT_CACHE_DIR = PROJECT_ROOT / "features" / "sift"
VOCAB_DIR = PROJECT_ROOT / "features" / "vocabularies"
BOVW_DIR = PROJECT_ROOT / "features" / "bovw"

RANDOM_SEED = 42
MAX_SIFT_FEATURES = 200
VOCABULARY_SIZES = [100, 200, 500]
SAMPLE_PER_IMAGE = 30


# ==========================================
# 1. Extract SIFT descriptors
# ==========================================

def extract_sift(image, max_features=MAX_SIFT_FEATURES):
    """
    Detect SIFT keypoints and extract descriptors.

    Returns:
        keypoints: OpenCV keypoint objects
        descriptors: NumPy array of shape (N, 128)
    """

    image_rgb = np.array(image.convert("RGB"))

    image_gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY
    )

    sift = cv2.SIFT_create(
        nfeatures=max_features
    )

    keypoints, descriptors = sift.detectAndCompute(
        image_gray,
        None
    )

    if descriptors is None:
        descriptors = np.empty(
            (0, 128),
            dtype=np.float32
        )

    return keypoints, descriptors.astype(np.float32)


# ==========================================
# 2. Test SIFT on one image
# ==========================================

def test_sift():
    """Test SIFT and save a keypoint visualisation."""

    dataset = load_dataset("train")
    image, label = dataset[0]

    keypoints, descriptors = extract_sift(image)

    print("Breed label:", label)
    print("Detected keypoints:", len(keypoints))
    print("Descriptor shape:", descriptors.shape)

    assert descriptors.ndim == 2
    assert descriptors.shape[1] == 128
    assert len(keypoints) == len(descriptors)

    image_rgb = np.array(image.convert("RGB"))

    image_with_keypoints = cv2.drawKeypoints(
        image_rgb,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = RESULTS_DIR / "sift_keypoints.png"

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(
            image_with_keypoints,
            cv2.COLOR_RGB2BGR
        )
    )

    print("SIFT visualisation saved to:", output_path)


# ==========================================
# 3. Cache SIFT descriptors
# ==========================================

def cache_sift_descriptors(split):
    """
    Extract and cache SIFT descriptors.

    Existing cached files are reused.
    """

    dataset = load_dataset(split)

    cache_dir = SIFT_CACHE_DIR / split
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting SIFT extraction for {split.upper()}")
    print(f"Total images: {len(dataset)}")

    total_descriptors = 0

    for i, (image, label) in enumerate(dataset):

        cache_path = cache_dir / f"{i:05d}.npy"

        if cache_path.exists():
            descriptors = np.load(
                cache_path,
                allow_pickle=False
            )

        else:
            _, descriptors = extract_sift(image)
            np.save(cache_path, descriptors)

        total_descriptors += len(descriptors)

        if (i + 1) % 100 == 0:
            print(
                f"{split.upper()}: "
                f"{i + 1}/{len(dataset)} images processed",
                flush=True
            )

    print(f"{split.upper()} completed!")
    print("Total descriptors:", total_descriptors)
    print("Cache location:", cache_dir)


# ==========================================
# 4. Collect TRAIN descriptors
# ==========================================

def collect_train_descriptors(
    sample_per_image=SAMPLE_PER_IMAGE
):
    """
    Collect a reproducible sample of TRAIN descriptors.

    Only TRAIN data is used for K-means fitting.
    """

    train_dataset = load_dataset("train")
    cache_dir = SIFT_CACHE_DIR / "train"

    rng = np.random.default_rng(RANDOM_SEED)

    all_descriptors = []

    print("Collecting TRAIN SIFT descriptors...")
    print("Images:", len(train_dataset))

    for i in range(len(train_dataset)):

        cache_path = cache_dir / f"{i:05d}.npy"

        if not cache_path.exists():
            raise FileNotFoundError(cache_path)

        descriptors = np.load(
            cache_path,
            allow_pickle=False
        )

        if descriptors.ndim != 2 or descriptors.shape[1] != 128:
            raise ValueError(
                f"Invalid descriptor shape: {cache_path}"
            )

        if not np.isfinite(descriptors).all():
            raise ValueError(
                f"Non-finite values in {cache_path}"
            )

        if len(descriptors) == 0:
            continue

        n_samples = min(
            sample_per_image,
            len(descriptors)
        )

        selected = rng.choice(
            len(descriptors),
            size=n_samples,
            replace=False
        )

        all_descriptors.append(
            descriptors[selected].astype(np.float32)
        )

        if (i + 1) % 500 == 0:
            print(
                f"Collected from {i + 1}/"
                f"{len(train_dataset)} images",
                flush=True
            )

    if not all_descriptors:
        raise RuntimeError(
            "No TRAIN descriptors found."
        )

    X_descriptors = np.vstack(all_descriptors)

    print("Descriptor collection completed!")
    print("Descriptor matrix:", X_descriptors.shape)

    return X_descriptors


# ==========================================
# 5. Build K-means vocabulary
# ==========================================

def build_vocabulary(descriptors, k):
    """
    Build a visual vocabulary using MiniBatchKMeans.
    """

    if len(descriptors) < k:
        raise ValueError(
            f"Not enough descriptors for K={k}"
        )

    print(f"Building vocabulary with K={k}")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_SEED,
        batch_size=2048,
        n_init=3,
        max_iter=100
    )

    model.fit(descriptors)

    print("K-means training completed!")
    print(
        "Cluster centres shape:",
        model.cluster_centers_.shape
    )

    return model


# ==========================================
# 6. Train and save vocabularies
# ==========================================

def train_all_vocabularies(
    vocabulary_sizes=VOCABULARY_SIZES
):
    """Train K-means using TRAIN descriptors only."""

    VOCAB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Only collect descriptors if a model is missing
    missing_sizes = [
        k for k in vocabulary_sizes
        if not (VOCAB_DIR / f"kmeans_{k}.joblib").exists()
    ]

    if not missing_sizes:
        print("All requested vocabularies already exist.")
        return

    descriptors = collect_train_descriptors()

    for k in missing_sizes:

        model = build_vocabulary(descriptors, k)

        output_path = VOCAB_DIR / f"kmeans_{k}.joblib"

        joblib.dump(model, output_path)

        print("Vocabulary saved to:", output_path)

    print("Vocabulary construction finished!")


# ==========================================
# 7. Convert descriptors to BoVW histogram
# ==========================================

def encode_bovw(descriptors, model):
    """
    Assign SIFT descriptors to their nearest visual
    words and create an L1-normalised histogram.
    """

    k = model.n_clusters

    histogram = np.zeros(
        k,
        dtype=np.float32
    )

    if descriptors.ndim != 2 or descriptors.shape[1] != 128:
        raise ValueError(
            "Descriptors must have shape (N, 128)"
        )

    if len(descriptors) == 0:
        return histogram

    if not np.isfinite(descriptors).all():
        raise ValueError(
            "Descriptors contain non-finite values"
        )

    # Assign descriptors to their nearest cluster
    word_ids = model.predict(descriptors)

    # Count the occurrences of each visual word
    histogram = np.bincount(
        word_ids,
        minlength=k
    ).astype(np.float32)

    # L1 normalisation
    total = histogram.sum()

    if total > 0:
        histogram /= total

    return histogram


# ==========================================
# 8. Generate BoVW feature matrices
# ==========================================

def generate_bovw_features(split, k):
    """
    Generate a BoVW matrix for TRAIN, VAL or TEST.

    Loads saved descriptors and the saved vocabulary.
    """

    model_path = VOCAB_DIR / f"kmeans_{k}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {model_path}"
        )

    model = joblib.load(model_path)

    dataset = load_dataset(split)

    n_images = len(dataset)

    X = np.zeros(
        (n_images, k),
        dtype=np.float32
    )

    y = np.zeros(
        n_images,
        dtype=np.int64
    )

    cache_dir = SIFT_CACHE_DIR / split

    print()
    print(f"Generating BoVW for {split.upper()}, K={k}")

    for i in range(n_images):

        cache_path = cache_dir / f"{i:05d}.npy"

        if not cache_path.exists():
            raise FileNotFoundError(cache_path)

        descriptors = np.load(
            cache_path,
            allow_pickle=False
        )

        X[i] = encode_bovw(
            descriptors,
            model
        )

        _, label = dataset[i]
        y[i] = label

        if (i + 1) % 250 == 0:
            print(
                f"{split.upper()} K={k}: "
                f"{i + 1}/{n_images}",
                flush=True
            )

    # Verify output
    assert X.shape == (n_images, k)
    assert np.isfinite(X).all()

    row_sums = X.sum(axis=1)

    assert np.all(
        np.isclose(row_sums, 1.0, atol=1e-5)
        | np.isclose(row_sums, 0.0, atol=1e-5)
    )

    # Save feature matrix and labels
    output_dir = BOVW_DIR / f"k{k}"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        output_dir / f"X_{split}.npy",
        X
    )

    np.save(
        output_dir / f"y_{split}.npy",
        y
    )

    print(f"Saved {split.upper()} K={k}: {X.shape}")
    print("Output directory:", output_dir)


# ==========================================
# 9. Command-line interface
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="SIFT and Bag of Visual Words pipeline"
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default=None,
        help="Dataset split"
    )

    parser.add_argument(
        "--build-vocab",
        action="store_true",
        help="Build K-means visual vocabularies"
    )

    parser.add_argument(
        "--encode",
        action="store_true",
        help="Generate BoVW feature matrices"
    )

    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        choices=VOCABULARY_SIZES,
        default=VOCABULARY_SIZES,
        help="Vocabulary sizes"
    )

    args = parser.parse_args()

    if args.build_vocab and args.encode:
        parser.error(
            "Use either --build-vocab or --encode, not both."
        )

    if args.build_vocab:
        if args.split is not None:
            parser.error(
                "--build-vocab does not accept --split"
            )

        train_all_vocabularies(args.k)

    elif args.encode:
        if args.split is None:
            parser.error(
                "--encode requires --split"
            )

        for k in args.k:
            generate_bovw_features(args.split, k)

    elif args.split is not None:
        cache_sift_descriptors(args.split)

    else:
        test_sift()


# ==========================================
# 10. Program entry point
# ==========================================

if __name__ == "__main__":
    main()
