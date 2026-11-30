
import json
from pathlib import Path

from src.handcrafted import get_handcrafted_feature_names


def main():
    output_dir = Path("features")
    output_dir.mkdir(exist_ok=True)

    for size in (128, 96, 64):
        names = get_handcrafted_feature_names(size=size)

        entries = []

        for index, name in enumerate(names):
            if name.startswith("color"):
                method = "color"
            elif name.startswith("lbp"):
                method = "lbp"
            elif name.startswith("glcm"):
                method = "glcm"
            elif name.startswith("pooled_hog"):
                method = "pooled_hog"
            elif name.startswith("hog"):
                method = "hog"
            else:
                method = "unknown"

            entries.append({
                "index": index,
                "name": name,
                "method": method,
                "resolution": [size, size],
                "preprocessing": "resize_only",
            })

        path = output_dir / f"handcrafted_dictionary_{size}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

        print(
            f"Resolution {size}x{size}: "
            f"{len(entries)} features -> {path}"
        )


if __name__ == "__main__":
    main()
