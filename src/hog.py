
import cv2
import numpy as np


# ==========================================
# 1. GRADIENT CALCULATION
# ==========================================

def compute_gradients(image):

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Expected grayscale or RGB image.")

    gray = gray.astype(np.float32)

    # Replicate border pixels for central differences
    padded = np.pad(gray, 1, mode="edge")

    gx = (
        padded[1:-1, 2:]
        - padded[1:-1, :-2]
    )

    gy = (
        padded[2:, 1:-1]
        - padded[:-2, 1:-1]
    )

    magnitude = np.sqrt(gx**2 + gy**2)

    orientation = (
        np.degrees(np.arctan2(gy, gx)) % 180.0
    )

    return magnitude, orientation


# ==========================================
# 2. CELL ORIENTATION HISTOGRAMS
# ==========================================

def compute_cell_histograms(
    image,
    cell_size=8,
    bins=9
):

    if cell_size < 1 or bins < 1:
        raise ValueError("Cell size and bins must be positive.")

    magnitude, orientation = compute_gradients(image)

    height, width = magnitude.shape

    cells_y = height // cell_size
    cells_x = width // cell_size

    if cells_y == 0 or cells_x == 0:
        raise ValueError("Image is smaller than one cell.")

    # Discard incomplete boundary cells
    valid_h = cells_y * cell_size
    valid_w = cells_x * cell_size

    magnitude = magnitude[:valid_h, :valid_w]
    orientation = orientation[:valid_h, :valid_w]

    bin_width = 180.0 / bins

    # Bin-centred orientation interpolation
    position = orientation / bin_width - 0.5

    lower = np.floor(position).astype(np.int32)
    fraction = position - lower

    bin0 = lower % bins
    bin1 = (lower + 1) % bins

    # Identify each pixel's cell
    yy, xx = np.indices((valid_h, valid_w))

    cell_y = yy // cell_size
    cell_x = xx // cell_size

    cell_index = cell_y * cells_x + cell_x

    number_of_cells = cells_y * cells_x

    # Accumulate weighted votes without per-pixel loops
    hist0 = np.bincount(
        (cell_index * bins + bin0).ravel(),
        weights=(magnitude * (1.0 - fraction)).ravel(),
        minlength=number_of_cells * bins
    )

    hist1 = np.bincount(
        (cell_index * bins + bin1).ravel(),
        weights=(magnitude * fraction).ravel(),
        minlength=number_of_cells * bins
    )

    histograms = (hist0 + hist1).reshape(
        cells_y, cells_x, bins
    )

    return histograms.astype(np.float32)


# ==========================================
# 3. L2-HYS BLOCK NORMALISATION
# ==========================================

def normalize_block(block, eps=1e-5):

    vector = np.asarray(block, dtype=np.float32).ravel()

    # First L2 normalisation
    norm = np.sqrt(np.sum(vector**2) + eps**2)
    vector = vector / norm

    # Hysteresis clipping
    vector = np.minimum(vector, 0.2)

    # Second L2 normalisation
    norm = np.sqrt(np.sum(vector**2) + eps**2)
    vector = vector / norm

    return vector.astype(np.float32)


# ==========================================
# 4. FULL HOG DESCRIPTOR
# ==========================================

def extract_hog_features(
    image,
    cell_size=8,
    block_size=2,
    bins=9
):

    cells = compute_cell_histograms(
        image, cell_size=cell_size, bins=bins
    )

    cells_y, cells_x, _ = cells.shape

    if block_size < 1:
        raise ValueError("Block size must be positive.")

    if cells_y < block_size or cells_x < block_size:
        raise ValueError("Image is too small for block size.")

    blocks = []

    # Overlapping blocks with stride of one cell
    for y in range(cells_y - block_size + 1):
        for x in range(cells_x - block_size + 1):

            block = cells[
                y:y + block_size,
                x:x + block_size,
                :
            ]

            blocks.append(normalize_block(block))

    return np.concatenate(blocks).astype(np.float32)


# ==========================================
# 5. POOLED HOG DESCRIPTOR
# ==========================================

def extract_pooled_hog_features(
    image,
    cell_size=8,
    bins=9,
    pool_grid=(4, 4)
):

    cells = compute_cell_histograms(
        image, cell_size=cell_size, bins=bins
    )

    rows, cols = pool_grid

    if rows < 1 or cols < 1:
        raise ValueError("Pool grid dimensions must be positive.")

    if rows > cells.shape[0] or cols > cells.shape[1]:
        raise ValueError("Pool grid exceeds cell grid.")

    row_regions = np.array_split(cells, rows, axis=0)

    features = []

    for row_region in row_regions:
        column_regions = np.array_split(
            row_region, cols, axis=1
        )

        for region in column_regions:

            pooled = region.mean(axis=(0, 1))

            # Normalise each pooled orientation histogram
            norm = np.linalg.norm(pooled)

            if norm > 1e-8:
                pooled = pooled / norm

            features.extend(pooled)

    return np.asarray(features, dtype=np.float32)


# ==========================================
# 6. FEATURE NAMES
# ==========================================

def get_hog_feature_names(
    image_size=128,
    cell_size=8,
    block_size=2,
    bins=9
):

    cells = image_size // cell_size
    blocks = cells - block_size + 1

    names = []

    for by in range(blocks):
        for bx in range(blocks):
            for cy in range(block_size):
                for cx in range(block_size):
                    for b in range(bins):
                        names.append(
                            f"hog_block_{by}_{bx}"
                            f"_cell_{cy}_{cx}_bin_{b}"
                        )

    return names


def get_pooled_hog_feature_names(
    bins=9,
    pool_grid=(4, 4)
):

    names = []

    for row in range(pool_grid[0]):
        for col in range(pool_grid[1]):
            for b in range(bins):
                names.append(
                    f"pooled_hog_region_{row}_{col}_bin_{b}"
                )

    return names
