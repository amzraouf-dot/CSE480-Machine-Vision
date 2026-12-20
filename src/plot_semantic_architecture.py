from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/semantic_segmentation/figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_block(
    ax, x, y, title, details,
    color, width=2.65, height=0.85
):

    patch = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor=color,
        edgecolor="#334155",
        linewidth=1.2,
    )

    ax.add_patch(patch)

    ax.text(
        x, y + 0.14,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

    ax.text(
        x, y - 0.16,
        details,
        ha="center",
        va="center",
        fontsize=10,
    )


def arrow(ax, start, end, color="#475569",
          linestyle="-", width=1.6):

    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": width,
            "linestyle": linestyle,
            "mutation_scale": 14,
        },
    )


def main():

    fig, ax = plt.subplots(figsize=(16, 11))

    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis("off")

    encoder_color = "#DBEAFE"
    decoder_color = "#FFEDD5"
    input_color = "#E2E8F0"
    output_color = "#DCFCE7"
    skip_color = "#7C3AED"

    ex = 3.0
    dx = 11.5

    levels = [9.7, 8.3, 6.9, 5.5, 4.1]

    ax.text(
        8, 11.55,
        "U-Net Semantic Segmentation Architecture",
        ha="center",
        fontsize=23,
        fontweight="bold",
    )

    ax.text(
        8, 11.1,
        "ResNet-34 encoder | ImageNet initialization "
        "| Three-class segmentation",
        ha="center",
        fontsize=13,
        color="#475569",
    )

    ax.text(
        ex, 10.45,
        "ENCODER",
        ha="center",
        fontsize=14,
        fontweight="bold",
        color="#1D4ED8",
    )

    ax.text(
        dx, 10.45,
        "DECODER",
        ha="center",
        fontsize=14,
        fontweight="bold",
        color="#C2410C",
    )

    encoder = [
        ("RGB input", "3 × 256 × 256"),
        ("ResNet-34 stem", "64 × 128 × 128"),
        ("Residual layer 1", "64 × 64 × 64"),
        ("Residual layer 2", "128 × 32 × 32"),
        ("Residual layer 3", "256 × 16 × 16"),
    ]

    decoder = [
        ("Decoder block 5", "16 × 256 × 256"),
        ("Decoder block 4", "32 × 128 × 128"),
        ("Decoder block 3", "64 × 64 × 64"),
        ("Decoder block 2", "128 × 32 × 32"),
        ("Decoder block 1", "256 × 16 × 16"),
    ]

    for i, y in enumerate(levels):

        draw_block(
            ax, ex, y,
            encoder[i][0],
            encoder[i][1],
            input_color if i == 0 else encoder_color,
        )

        draw_block(
            ax, dx, y,
            decoder[i][0],
            decoder[i][1],
            decoder_color,
        )

    # Encoder downsampling arrows

    for i in range(len(levels) - 1):

        arrow(
            ax,
            (ex, levels[i] - 0.48),
            (ex, levels[i + 1] + 0.48),
        )

    # Decoder upsampling arrows

    for i in range(len(levels) - 1):

        arrow(
            ax,
            (dx, levels[i + 1] + 0.48),
            (dx, levels[i] - 0.48),
        )

    # Deepest encoder feature

    bottom_y = 2.7

    draw_block(
        ax, ex, bottom_y,
        "Residual layer 4",
        "512 × 8 × 8",
        encoder_color,
    )

    arrow(
        ax,
        (ex, levels[-1] - 0.48),
        (ex, bottom_y + 0.48),
    )

    # Deepest feature feeds decoder block 1

    ax.plot(
        [ex + 1.38, dx],
        [bottom_y, bottom_y],
        color="#475569",
        linewidth=1.6,
    )

    arrow(
        ax,
        (dx, bottom_y),
        (dx, levels[-1] - 0.48),
    )

    ax.text(
        7.3, bottom_y + 0.2,
        "Deepest encoder feature",
        ha="center",
        fontsize=10,
    )

    # Four actual skip connections.
    # No skip connection from raw RGB input.

    skip_labels = [
        "64 + 64 = 128 channels",
        "128 + 64 = 192 channels",
        "256 + 128 = 384 channels",
        "512 + 256 = 768 channels",
    ]

    for i, y in enumerate(levels[1:]):

        arrow(
            ax,
            (ex + 1.38, y),
            (dx - 1.38, y),
            color=skip_color,
            linestyle="--",
            width=1.8,
        )

        ax.text(
            (ex + dx) / 2,
            y + 0.2,
            "Concatenate: " + skip_labels[i],
            ha="center",
            fontsize=10,
            color=skip_color,
        )

    # Segmentation head and output

    head_x = 14.4

    draw_block(
        ax, head_x, 9.7,
        "3 × 3 Conv",
        "3 × 256 × 256",
        output_color,
        width=2.25,
    )

    arrow(
        ax,
        (dx + 1.38, 9.7),
        (head_x - 1.18, 9.7),
    )

    draw_block(
        ax, head_x, 8.3,
        "Pixel-wise argmax",
        "256 × 256",
        output_color,
        width=2.25,
    )

    arrow(
        ax,
        (head_x, 9.22),
        (head_x, 8.78),
    )

    draw_block(
        ax, head_x, 6.9,
        "Predicted mask",
        "Pet / Background / Border",
        output_color,
        width=2.25,
    )

    arrow(
        ax,
        (head_x, 7.82),
        (head_x, 7.38),
    )

    # Architecture notes

    ax.text(
        8, 1.65,
        "Decoder block: 2× upsampling → skip concatenation "
        "(when available) → 2 × (3×3 Conv + BN + ReLU)",
        ha="center",
        fontsize=12,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
        },
    )

    ax.text(
        8, 0.95,
        "Total parameters: 24,436,659 | "
        "Trainable parameters: 24,436,659",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )

    ax.text(
        8, 0.45,
        "Training: pixel-wise cross-entropy on raw logits "
        "| Inference: pixel-wise argmax",
        ha="center",
        fontsize=11,
        color="#475569",
    )

    path = OUTPUT_DIR / "22_unet_resnet34_architecture.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Architecture diagram saved:")
    print(path)


if __name__ == "__main__":

    main()