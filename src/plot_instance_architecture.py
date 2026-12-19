
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Patch,
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path(
    "results/figures/instance_segmentation"
)

COLORS = {
    "input": "#E8F0FE",
    "pretrained": "#DCEAFB",
    "finetuned": "#DCFCE7",
    "new": "#FEE2E2",
    "output": "#F3E8FF",
    "border": "#334155",
    "arrow": "#475569",
    "feature_arrow": "#2563EB",
}


# ============================================================
# DRAWING HELPERS
# ============================================================

def add_box(
    ax,
    x,
    y,
    width,
    height,
    title,
    description,
    color,
):
    """Draw a rounded architecture block."""

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        linewidth=1.3,
        edgecolor=COLORS["border"],
        facecolor=color,
        zorder=3,
    )

    ax.add_patch(patch)

    ax.text(
        x + width / 2,
        y + height * 0.68,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
        zorder=4,
    )

    ax.text(
        x + width / 2,
        y + height * 0.28,
        description,
        ha="center",
        va="center",
        fontsize=8.4,
        color="#334155",
        linespacing=1.3,
        zorder=4,
    )


def add_arrow(
    ax,
    start,
    end,
    color=None,
):
    """Draw a directed connection between blocks."""

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.6,
        color=color or COLORS["arrow"],
        connectionstyle="arc3",
        shrinkA=0,
        shrinkB=0,
        zorder=2,
    )

    ax.add_patch(arrow)


def add_line(
    ax,
    points,
    color=None,
):
    """Draw a multi-segment connection."""

    xs, ys = zip(*points)

    ax.plot(
        xs,
        ys,
        color=color or COLORS["arrow"],
        linewidth=1.7,
        solid_joinstyle="round",
        zorder=1,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        figsize=(16, 15.5)
    )

    ax.set_xlim(0, 16)
    ax.set_ylim(0, 15.5)
    ax.axis("off")

    fig.patch.set_facecolor("white")

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    ax.text(
        8,
        15.10,
        "Mask R-CNN: ResNet-50 + FPN Architecture",
        ha="center",
        fontsize=19,
        fontweight="bold",
        color="#0F172A",
    )

    ax.text(
        8,
        14.70,
        "Oxford-IIIT Pet | One pet class + background",
        ha="center",
        fontsize=11,
        color="#475569",
    )

    # --------------------------------------------------------
    # PARAMETER SUMMARY
    # --------------------------------------------------------

    ax.text(
        0.3,
        13.90,
        "Parameters",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
    )

    ax.text(
        0.3,
        13.52,
        "Total: 43,922,395\n"
        "Trainable: 42,487,579\n"
        "Frozen: 1,434,816",
        fontsize=9.2,
        va="top",
        color="#334155",
        linespacing=1.5,
    )

    ax.text(
        13.1,
        13.90,
        "Training",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
    )

    ax.text(
        13.1,
        13.52,
        "COCO-pretrained\n"
        "SGD optimizer\n"
        "LR = 0.001\n"
        "Best epoch = 7\n"
        "Batch size = 1",
        fontsize=9.2,
        va="top",
        color="#334155",
        linespacing=1.4,
    )

    # --------------------------------------------------------
    # ARCHITECTURE BLOCKS
    # --------------------------------------------------------

    # RGB input
    add_box(
        ax,
        5.2, 13.35, 5.6, 0.82,
        "RGB Input Image",
        "[3, H, W] | float32 | values in [0, 1]",
        COLORS["input"],
    )

    # GeneralizedRCNNTransform
    add_box(
        ax,
        5.2, 12.15, 5.6, 0.90,
        "Mask R-CNN Image Transform",
        "Internal normalization | min side 320, max side 512",
        COLORS["pretrained"],
    )

    # ResNet backbone
    add_box(
        ax,
        3.4, 10.70, 9.2, 1.10,
        "ResNet-50 Backbone",
        "COCO-pretrained | frozen: stem, layer1, layer2\n"
        "Fine-tuned: layer3, layer4",
        COLORS["pretrained"],
    )

    # Feature Pyramid Network
    add_box(
        ax,
        3.4, 9.35, 9.2, 1.00,
        "Feature Pyramid Network (FPN)",
        "COCO-pretrained and fine-tuned | multiscale fusion",
        COLORS["finetuned"],
    )

    # RPN
    add_box(
        ax,
        3.4, 8.05, 9.2, 0.90,
        "Region Proposal Network (RPN)",
        "COCO-pretrained and fine-tuned | anchors, objectness, box offsets",
        COLORS["finetuned"],
    )

    # RoI Align
    add_box(
        ax,
        3.9, 6.10, 8.2, 0.90,
        "RoI Align",
        "RPN proposals + FPN feature maps\n"
        "Box pooling: 7x7 | Mask pooling: 14x14",
        COLORS["finetuned"],
    )

    # Pretrained box feature head
    add_box(
        ax,
        1.0, 4.65, 6.2, 1.00,
        "Box Feature Head",
        "COCO-pretrained, fine-tuned\n"
        "RoI features -> two fully connected layers",
        COLORS["finetuned"],
    )

    # Pretrained mask feature head
    add_box(
        ax,
        8.8, 4.65, 6.2, 1.00,
        "Mask Feature Head",
        "COCO-pretrained, fine-tuned\n"
        "Convolutional mask features",
        COLORS["finetuned"],
    )

    # New box predictor
    add_box(
        ax,
        1.0, 3.25, 6.2, 1.00,
        "NEW Box Predictor",
        "Classification logits: 2 | box regression: 8\n"
        "Pet + background",
        COLORS["new"],
    )

    # New mask predictor
    add_box(
        ax,
        8.8, 3.25, 6.2, 1.00,
        "NEW Mask Predictor",
        "Class-specific mask logits: [N, 2, 28, 28]\n"
        "New upsampling and classification layers",
        COLORS["new"],
    )

    # Output
    add_box(
        ax,
        3.4, 1.50, 9.2, 1.00,
        "Final Instance Segmentation Predictions",
        "Boxes [N,4] | labels [N] | scores [N] | masks [N,1,H,W]",
        COLORS["output"],
    )

    # --------------------------------------------------------
    # CONNECTIONS
    # --------------------------------------------------------

    # Input -> transform
    add_arrow(
        ax,
        (8, 13.35),
        (8, 13.08),
    )

    # Transform -> ResNet
    add_arrow(
        ax,
        (8, 12.15),
        (8, 11.83),
    )

    # ResNet -> FPN
    add_arrow(
        ax,
        (8, 10.70),
        (8, 10.38),
    )

    # FPN -> RPN
    add_arrow(
        ax,
        (8, 9.35),
        (8, 8.98),
    )

    # RPN -> RoI Align:
    # One continuous arrow with no gap.
    add_arrow(
        ax,
        (8, 8.05),
        (8, 7.03),
    )

    ax.text(
        8.25,
        7.50,
        "RPN proposals",
        fontsize=8.8,
        va="center",
        color=COLORS["arrow"],
    )

    # FPN -> RoI Align:
    # Direct lateral connection from the FPN box.
    # The RPN is NOT the source of this feature path.
    add_line(
        ax,
        [
            (12.64, 9.85),
            (14.10, 9.85),
            (14.10, 6.55),
            (12.60, 6.55),
        ],
        color=COLORS["feature_arrow"],
    )

    add_arrow(
        ax,
        (12.60, 6.55),
        (12.14, 6.55),
        color=COLORS["feature_arrow"],
    )

    ax.text(
        14.22,
        8.05,
        "FPN feature\nmaps",
        fontsize=9,
        va="center",
        color=COLORS["feature_arrow"],
    )

    # RoI Align -> box feature head
    add_arrow(
        ax,
        (5.4, 6.10),
        (4.1, 5.69),
    )

    # RoI Align -> mask feature head
    add_arrow(
        ax,
        (10.6, 6.10),
        (11.9, 5.69),
    )

    # Feature heads -> new predictors
    add_arrow(
        ax,
        (4.1, 4.65),
        (4.1, 4.28),
    )

    add_arrow(
        ax,
        (11.9, 4.65),
        (11.9, 4.28),
    )

    # Predictors -> final outputs
    add_arrow(
        ax,
        (4.1, 3.25),
        (6.2, 2.54),
    )

    add_arrow(
        ax,
        (11.9, 3.25),
        (9.8, 2.54),
    )

    # --------------------------------------------------------
    # LEGEND
    # --------------------------------------------------------

    legend_handles = [
        Patch(
            facecolor=COLORS["input"],
            edgecolor=COLORS["border"],
            label="Input",
        ),
        Patch(
            facecolor=COLORS["pretrained"],
            edgecolor=COLORS["border"],
            label="Pretrained / reused",
        ),
        Patch(
            facecolor=COLORS["finetuned"],
            edgecolor=COLORS["border"],
            label="Pretrained + fine-tuned",
        ),
        Patch(
            facecolor=COLORS["new"],
            edgecolor=COLORS["border"],
            label="New task-specific predictor",
        ),
        Patch(
            facecolor=COLORS["output"],
            edgecolor=COLORS["border"],
            label="Final output",
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=5,
        frameon=False,
        fontsize=9,
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    png_path = (
        OUTPUT_DIR / "mask_rcnn_architecture.png"
    )

    pdf_path = (
        OUTPUT_DIR / "mask_rcnn_architecture.pdf"
    )

    fig.savefig(
        png_path,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("=" * 60)
    print("UPDATED MASK R-CNN ARCHITECTURE GENERATED")
    print("=" * 60)
    print("PNG:", png_path)
    print("PDF:", pdf_path)


if __name__ == "__main__":
    main()
