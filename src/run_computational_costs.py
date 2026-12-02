from pathlib import Path
import platform
import subprocess

import pandas as pd
import matplotlib.pyplot as plt
import psutil


RESULTS = Path("results/classification")


def extraction_costs():

    source = pd.read_csv(
        "results/feature_extraction_costs.csv"
    )

    rows = [{
        "Method": "Handcrafted",
        "Features": 4798,
        "Extraction_Time_ms": 21.8,
        "Peak_Process_RAM_MiB": 353.09,
        "Timing_Images": None,
        "Memory_Benchmark_Images": 736,
        "Memory_Benchmark_Split": "VAL",
        "Memory_Benchmark_Runtime_s": 24.90,
        "CPU": "Intel Core i7-11370H 3.30 GHz",
        "Installed_RAM_GiB": 15.79
    }]

    for _, row in source.iterrows():

        method = str(row["method"])

        feature_count = (
            768 if "swin" in method.lower() else 200
        )

        rows.append({
            "Method": method,
            "Features": feature_count,
            "Extraction_Time_ms":
                row["seconds_per_image"] * 1000,
            "Peak_Process_RAM_MiB":
                row["cpu_rss_observed_max_mb"],
            "Timing_Images": row["images"],
            "Memory_Benchmark_Images": row["images"],
            "Memory_Benchmark_Split": "TRAIN",
            "Memory_Benchmark_Runtime_s":
                row["seconds_total"],
            "CPU": "CPU model not provided",
            "Installed_RAM_GiB": None
        })

    costs = pd.DataFrame(rows)

    costs.to_csv(
        RESULTS / "table_1_5_extraction_costs.csv",
        index=False
    )

    return costs


def prediction_costs():

    grid = pd.read_csv(
        RESULTS / "all_grid_search.csv"
    )

    assert len(grid) == 72

    timing = grid.pivot(
        index="Feature_Set",
        columns=["K", "Distance"],
        values="Time_Per_Image_ms"
    )

    timing.columns = [
        f"K{k}_{metric}_ms"
        for k, metric in timing.columns
    ]

    timing.to_csv(
        RESULTS / "table_1_5_knn_prediction_costs.csv"
    )

    return timing


def selection_costs():

    df = pd.read_csv(
        RESULTS / "mrmr_test_results.csv"
    )

    costs = df[[
        "Selected_Features",
        "Selection_Time_s",
        "Prediction_Time_ms",
        "TEST_Prediction_Time_ms"
    ]].copy()

    costs = costs.rename(columns={
        "Prediction_Time_ms":
            "VAL_Prediction_Time_ms"
    })

    costs.to_csv(
        RESULTS / "table_1_5_mrmr_costs.csv",
        index=False
    )

    return costs


def save_hardware_information():

    try:

        cpu = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name"
            ],
            text=True
        ).strip()

    except Exception:

        cpu = platform.processor()

    hardware = pd.DataFrame([{
        "CPU": cpu,
        "Logical_Cores": psutil.cpu_count(),
        "Physical_Cores": psutil.cpu_count(logical=False),
        "RAM_GiB": round(
            psutil.virtual_memory().total / (1024 ** 3),
            2
        ),
        "Operating_System": platform.platform(),
        "Python_Version": platform.python_version()
    }])

    hardware.to_csv(
        RESULTS / "student3_hardware.csv",
        index=False
    )

    return hardware


def plot_costs(extraction, selection):

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))

    axes[0].bar(
        extraction["Method"],
        extraction["Extraction_Time_ms"],
        color="steelblue"
    )

    axes[0].set_title("Feature Extraction Time")
    axes[0].set_ylabel("Milliseconds per image")

    axes[1].bar(
        extraction["Method"],
        extraction["Peak_Process_RAM_MiB"],
        color="darkorange"
    )

    axes[1].set_title("Peak Process Memory")
    axes[1].set_ylabel("MiB")

    axes[2].bar(
        selection["Selected_Features"].astype(str),
        selection["Selection_Time_s"],
        color="seagreen"
    )

    axes[2].set_title("mRMR Selection Time")
    axes[2].set_xlabel("Selected Features")
    axes[2].set_ylabel("Seconds")

    for ax in axes:

        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelrotation=20)

        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f")

    fig.suptitle("Computational Cost Analysis")

    fig.text(
        0.5, 0.01,
        "Extraction benchmarks used different hardware "
        "and sample sizes.",
        ha="center",
        fontsize=10
    )

    fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    fig.savefig(
        RESULTS / "computational_cost_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    extraction = extraction_costs()
    prediction = prediction_costs()
    selection = selection_costs()
    hardware = save_hardware_information()

    plot_costs(extraction, selection)

    print("\nFEATURE EXTRACTION COSTS")
    print(extraction.to_string(index=False))

    print("\nK-NN PREDICTION COSTS")
    print(prediction.to_string())

    print("\nMRMR COMPUTATIONAL COSTS")
    print(selection.to_string(index=False))

    print("\nSTUDENT 3 HARDWARE")
    print(hardware.to_string(index=False))

    print("\nComputational cost analysis completed.")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()