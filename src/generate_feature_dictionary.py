
import json
from pathlib import Path

from src.handcrafted import get_handcrafted_feature_names


# ==========================================
# 1. EXTRACTION TIME METADATA
# ==========================================

# Measured full handcrafted extraction at 96x96:
# TRAIN: 62.06 seconds (2944 images)
# VAL:   12.86 seconds (736 images)
# TEST:  85.26 seconds (3669 images)

EXTRACTION_TIME_96 = 160.18 / 7349


# ==========================================
# 2. IDENTIFY FEATURE METHOD
# ==========================================

def get_method(name):

    if name.startswith("color_"):
        return "color"

    if name.startswith("lbp_"):
        return "lbp"

    if name.startswith("glcm_"):
        return "glcm"

    if name.startswith("pooled_hog_"):
        return "pooled_hog"

    if name.startswith("hog_"):
        return "hog"

    raise ValueError(f"Unknown feature method: {name}")


# ==========================================
# 3. COLOUR FEATURE DESCRIPTIONS
# ==========================================

def describe_color_feature(name):

    parts = name.split("_")

    channel = parts[1]
    component = parts[2]

    channel_names = {
        "R": "red RGB channel",
        "G": "green RGB channel",
        "B": "blue RGB channel",
        "H": "hue HSV channel",
        "S": "saturation HSV channel",
        "V": "value HSV channel",
    }

    if channel not in channel_names:
        raise ValueError(f"Unknown colour channel: {name}")

    channel_description = channel_names[channel]

    if component == "mean":
        return (
            f"Arithmetic mean of all pixel values "
            f"in the {channel_description}."
        )

    if component == "std":
        return (
            f"Population standard deviation of "
            f"pixel values in the {channel_description}."
        )

    if component == "skewness":
        return (
            f"Mean cubed standardised pixel value "
            f"in the {channel_description}. "
            f"Returns zero when standard deviation "
            f"is below 1e-8."
        )

    if component == "kurtosis":
        return (
            f"Mean fourth power of standardised "
            f"pixel values minus 3 in the "
            f"{channel_description}. "
            f"Returns zero when standard deviation "
            f"is below 1e-8."
        )

    if component == "hist":

        bin_id = int(parts[-1])

        if not 0 <= bin_id < 16:
            raise ValueError(
                f"Invalid colour histogram bin: {name}"
            )

        if channel not in ("R", "G", "B", "H"):
            raise ValueError(
                f"Histogram channel not supported: {name}"
            )

        levels = 180 if channel == "H" else 256

        return (
            f"Normalised histogram bin {bin_id} "
            f"of the {channel_description}. "
            f"Each pixel value v is assigned to "
            f"bin floor(v * 16 / {levels}), "
            f"clipped to the range 0-15. "
            f"The bin count is divided by the "
            f"total number of pixels."
        )

    raise ValueError(f"Unknown colour feature: {name}")


# ==========================================
# 4. LBP FEATURE DESCRIPTIONS
# ==========================================

def describe_lbp_feature(name):

    parts = name.split("_")

    radius = 1
    neighbors = 8

    if parts[1] == "global":

        bin_id = int(parts[3])
        region = "the complete valid LBP map"

    elif parts[1] == "cell":

        row = int(parts[2])
        col = int(parts[3])
        bin_id = int(parts[5])

        if not (0 <= row < 4 and 0 <= col < 4):
            raise ValueError(
                f"Invalid LBP grid cell: {name}"
            )

        region = (
            f"grid cell at row {row}, column {col} "
            f"of the 4x4 spatial partition "
            f"using zero-based indexing"
        )

    else:
        raise ValueError(f"Unknown LBP feature: {name}")

    if not 0 <= bin_id <= neighbors + 1:
        raise ValueError(f"Invalid LBP bin: {name}")

    if bin_id <= neighbors:

        pattern_description = (
            f"uniform LBP patterns containing "
            f"exactly {bin_id} one-bits and at most "
            f"two circular bit transitions"
        )

    else:

        pattern_description = (
            "non-uniform LBP patterns containing "
            "more than two circular bit transitions"
        )

    return (
        f"Normalised histogram frequency of "
        f"{pattern_description} in {region}. "
        f"The input image is converted to grayscale. "
        f"{neighbors} neighbours are sampled "
        f"on a circle of radius {radius} pixel "
        f"using bilinear interpolation. "
        f"Each sampled intensity is compared "
        f"with the centre pixel using >=. "
        f"The histogram count is divided by the "
        f"number of valid LBP pixels in that region."
    )


# ==========================================
# 5. GLCM FEATURE DESCRIPTIONS
# ==========================================

def describe_glcm_feature(name):

    parts = name.split("_")

    # Example: glcm_d2_a90_entropy

    if len(parts) != 4:
        raise ValueError(f"Invalid GLCM name: {name}")

    distance = int(parts[1][1:])
    angle = int(parts[2][1:])
    statistic = parts[3]

    if distance not in (1, 2):
        raise ValueError(
            f"Unexpected GLCM distance: {distance}"
        )

    if angle not in (0, 45, 90, 135):
        raise ValueError(
            f"Unexpected GLCM angle: {angle}"
        )

    descriptions = {

        "contrast": (
            "Sum of P(i,j) multiplied by "
            "(i-j)^2 over all grey-level pairs."
        ),

        "homogeneity": (
            "Sum of P(i,j) divided by "
            "(1+(i-j)^2) over all grey-level pairs."
        ),

        "energy": (
            "Square root of the sum of squared "
            "GLCM probabilities P(i,j)^2."
        ),

        "correlation": (
            "Sum of (i-mu_i)(j-mu_j)P(i,j) divided "
            "by sigma_i*sigma_j. Returns 1.0 when "
            "either marginal standard deviation "
            "is below 1e-10."
        ),

        "entropy": (
            "Negative sum of P(i,j)*log2(P(i,j)) "
            "over all nonzero probabilities."
        ),
    }

    if statistic not in descriptions:
        raise ValueError(
            f"Unknown GLCM statistic: {statistic}"
        )

    return (
        f"GLCM {statistic} at pixel distance "
        f"{distance} and angle {angle} degrees. "
        f"The image is converted to grayscale "
        f"and quantised into 16 grey levels using "
        f"floor(pixel_value * 16 / 256). "
        f"The neighbour offset is "
        f"dx=round(distance*cos(angle)) and "
        f"dy=-round(distance*sin(angle)), "
        f"with the angle in degrees. "
        f"Grey-level pixel pairs are counted. "
        f"The matrix is made symmetric by adding "
        f"its transpose and then normalised "
        f"so its probabilities sum to one. "
        f"{descriptions[statistic]}"
    )


# ==========================================
# 6. FULL HOG FEATURE DESCRIPTIONS
# ==========================================

def describe_hog_feature(name, size):

    parts = name.split("_")

    # Example:
    # hog_block_2_3_cell_1_0_bin_5

    if (
        len(parts) != 9
        or parts[0] != "hog"
        or parts[1] != "block"
        or parts[4] != "cell"
        or parts[7] != "bin"
    ):
        raise ValueError(f"Invalid HOG name: {name}")

    block_y = int(parts[2])
    block_x = int(parts[3])

    cell_y = int(parts[5])
    cell_x = int(parts[6])

    bin_id = int(parts[8])

    cells_per_axis = size // 8
    blocks_per_axis = cells_per_axis - 1

    if not (
        0 <= block_y < blocks_per_axis
        and 0 <= block_x < blocks_per_axis
    ):
        raise ValueError(
            f"Invalid HOG block coordinates: {name}"
        )

    if not (
        0 <= cell_y < 2
        and 0 <= cell_x < 2
    ):
        raise ValueError(
            f"Invalid HOG cell coordinates: {name}"
        )

    if not 0 <= bin_id < 9:
        raise ValueError(
            f"Invalid HOG bin: {name}"
        )

    absolute_cell_y = block_y + cell_y
    absolute_cell_x = block_x + cell_x

    return (
        f"L2-Hys-normalised HOG orientation bin "
        f"{bin_id} of local cell "
        f"({cell_y},{cell_x}) inside overlapping "
        f"block ({block_y},{block_x}). "
        f"The corresponding image cell is "
        f"({absolute_cell_y},{absolute_cell_x}), "
        f"using zero-based coordinates. "
        f"The image is converted to grayscale. "
        f"Horizontal and vertical gradients are "
        f"calculated using central differences "
        f"with replicated image borders. "
        f"Gradient magnitudes weight the votes, "
        f"and orientations are mapped into "
        f"the unsigned range [0,180) degrees. "
        f"Each 8x8-pixel cell has 9 orientation "
        f"bins with linear interpolation between "
        f"adjacent bin centres. "
        f"Overlapping 2x2-cell blocks use "
        f"a stride of one cell. "
        f"The 36-value block vector undergoes "
        f"L2 normalisation with epsilon 1e-5, "
        f"clipping at 0.2, followed by a "
        f"second L2 normalisation."
    )


# ==========================================
# 7. POOLED HOG FEATURE DESCRIPTIONS
# ==========================================

def describe_pooled_hog_feature(name):

    parts = name.split("_")

    # Example:
    # pooled_hog_region_2_1_bin_5

    if (
        len(parts) != 7
        or parts[0] != "pooled"
        or parts[1] != "hog"
        or parts[2] != "region"
        or parts[5] != "bin"
    ):
        raise ValueError(
            f"Invalid pooled HOG name: {name}"
        )

    row = int(parts[3])
    col = int(parts[4])
    bin_id = int(parts[6])

    if not (0 <= row < 4 and 0 <= col < 4):
        raise ValueError(
            f"Invalid pooled HOG region: {name}"
        )

    if not 0 <= bin_id < 9:
        raise ValueError(
            f"Invalid pooled HOG bin: {name}"
        )

    return (
        f"Normalised pooled HOG orientation "
        f"histogram bin {bin_id} from spatial "
        f"region ({row},{col}) in a 4x4 pooling "
        f"grid, using zero-based indexing. "
        f"The image is converted to grayscale. "
        f"Central-difference image gradients "
        f"are calculated using replicated borders. "
        f"Gradient magnitudes are accumulated "
        f"into 9 orientation bins per 8x8-pixel "
        f"cell, with interpolation between "
        f"adjacent orientation-bin centres. "
        f"The cell histogram grid is divided "
        f"into 4x4 approximately equal regions. "
        f"The histograms in this region are "
        f"averaged separately for each bin. "
        f"The resulting 9-bin vector is divided "
        f"by its L2 norm when the norm exceeds "
        f"1e-8; otherwise it remains unchanged."
    )


# ==========================================
# 8. DESCRIBE EACH FEATURE
# ==========================================

def describe_feature(name, method, size):

    if method == "color":
        return describe_color_feature(name)

    if method == "lbp":
        return describe_lbp_feature(name)

    if method == "glcm":
        return describe_glcm_feature(name)

    if method == "hog":
        return describe_hog_feature(name, size)

    if method == "pooled_hog":
        return describe_pooled_hog_feature(name)

    raise ValueError(
        f"Unknown feature method: {method}"
    )


# ==========================================
# 9. GENERATE FEATURE DICTIONARIES
# ==========================================

def main():

    output_dir = Path("features")
    output_dir.mkdir(exist_ok=True)

    for size in (128, 96, 64):

        names = get_handcrafted_feature_names(
            size=size
        )

        entries = []

        for index, name in enumerate(names):

            method = get_method(name)

            entry = {

                "index": index,

                "name": name,

                "method": method,

                "how_computed": describe_feature(
                    name, method, size
                ),

                "preprocessing": "resize_only",

                "resolution": [size, size],

                "extraction_time": {

                    "seconds_per_image": (
                        round(EXTRACTION_TIME_96, 6)
                        if size == 96
                        else None
                    ),

                    "scope": "full_handcrafted_pipeline",

                    "measured_resolution": 96,

                    "note": (
                        "Average extraction time for "
                        "the complete 96x96 handcrafted "
                        "pipeline, not this individual "
                        "feature. No corresponding "
                        "full-dataset measurement is "
                        "recorded for other resolutions."
                    ),
                },
            }

            entries.append(entry)

        output_path = (
            output_dir /
            f"handcrafted_dictionary_{size}.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                entries,
                f,
                indent=2
            )

        print(
            f"Resolution {size}x{size}: "
            f"{len(entries)} features -> "
            f"{output_path}"
        )

    print(
        "\nAll feature dictionaries generated successfully!"
    )


if __name__ == "__main__":
    main()
