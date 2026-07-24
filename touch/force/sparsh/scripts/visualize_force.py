import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Change this to your CSV file
csv_file = (
    "/ontouch/force_logs/apple/log_files/force_log_20260723_141236.csv"
)

df = pd.read_csv(csv_file)

serial_numbers = {
    0: "D20866",
    1: "D20955",
}

csv_path = Path(csv_file)


if csv_path.parent.name == "log_files":
    experiment_root = csv_path.parent.parent
else:
    experiment_root = csv_path.parent

plots_folder = experiment_root / "plots"
output_folder = plots_folder / csv_path.stem
output_folder.mkdir(parents=True, exist_ok=True)

sensor_results = {}

# Process each DIGIT sensor
for sensor, serial_number in serial_numbers.items():

    required_columns = [
        "step_number",
        "gripper_width",
        "reading_number",
        f"sensor_{sensor}_max",
        f"sensor_{sensor}_mean",
        f"sensor_{sensor}_contact",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns for DIGIT {serial_number}: "
            f"{missing_columns}"
        )

    # Average all readings for each gripper step
    result = (
        df.groupby("step_number")
        .agg(
            gripper_width=("gripper_width", "mean"),
            force_max=(f"sensor_{sensor}_max", "mean"),
            force_mean=(f"sensor_{sensor}_mean", "mean"),
            force_max_std=(f"sensor_{sensor}_max", "std"),
            force_mean_std=(f"sensor_{sensor}_mean", "std"),
            contact=(f"sensor_{sensor}_contact", "mean"),
            readings=("reading_number", "count"),
        )
        .reset_index()
    )

    # Remove rows where no gripper width was recorded
    result = result.dropna(subset=["gripper_width"]).copy()

    # A standard deviation is NaN when a step has one reading
    result["force_max_std"] = result["force_max_std"].fillna(0)
    result["force_mean_std"] = result["force_mean_std"].fillna(0)

    # Convert contact to 0 or 1
    # result = result[result["gripper_width"] <= 0.04].copy()
    result["contact"] = (result["contact"] > 0).astype(int)

    # Find first contact
    if (result["contact"] == 1).any():
        first_contact_row = result.loc[
            result["contact"] == 1
        ].iloc[0]

        first_contact_step = int(
            first_contact_row["step_number"]
        )

        first_contact_width = float(
            first_contact_row["gripper_width"]
        )

        result["relative_step"] = (
            result["step_number"] - first_contact_step
        )

        result["phase"] = "After Contact"

        result.loc[
            result["relative_step"] < 0,
            "phase",
        ] = "Before Contact"

        result.loc[
            result["relative_step"] == 0,
            "phase",
        ] = "First Contact"

    else:
        first_contact_step = None
        first_contact_width = None
        result["relative_step"] = result["step_number"]
        result["phase"] = "No Contact"

    # Save processed data for this sensor
    result.to_csv(
        output_folder / f"{serial_number}_processed.csv",
        index=False,
    )

    sensor_results[sensor] = {
        "serial_number": serial_number,
        "result": result,
        "first_contact_step": first_contact_step,
        "first_contact_width": first_contact_width,
    }


def configure_gripper_axis(results):
    """Configure the common gripper-width x-axis."""

    all_widths = pd.concat(
        [
            sensor_data["result"]["gripper_width"]
            for sensor_data in results.values()
        ],
        ignore_index=True,
    ).dropna()

    if all_widths.empty:
        raise ValueError("No valid gripper-width values were found.")

    unique_widths = sorted(
        all_widths.unique(),
        reverse=True,
    )

    plt.xticks(
        unique_widths,
        rotation=45,
        ha="right",
    )

    minimum_width = float(all_widths.min())
    maximum_width = float(all_widths.max())

    # Add a small margin when all widths are identical
    if minimum_width == maximum_width:
        margin = max(abs(minimum_width) * 0.01, 0.0001)

        plt.xlim(
            maximum_width + margin,
            minimum_width - margin,
        )
    else:
        # Reversed limits make gripper width decrease left to right
        plt.xlim(maximum_width, minimum_width)

    plt.xlabel("Gripper Width")
    plt.grid(True)


def add_first_contact_marker(
    result,
    first_contact_width,
    serial_number,
):
    """Add a marker at the sensor's first-contact width."""

    if first_contact_width is None:
        return

    first_contact_force = result.loc[
        result["contact"] == 1,
        "_plot_force",
    ].iloc[0]

    plt.scatter(
        first_contact_width,
        first_contact_force,
        s=90,
        zorder=5,
        label=f"{serial_number} First Contact",
    )

    plt.axvline(
        first_contact_width,
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
    )


# ---------------------------------------------------------
# Plot 1: Maximum force for both DIGIT sensors
# ---------------------------------------------------------

plt.figure(figsize=(12, 7))

for sensor_data in sensor_results.values():
    result = sensor_data["result"].copy()
    serial_number = sensor_data["serial_number"]

    result["_plot_force"] = result["force_max"]

    plt.plot(
        result["gripper_width"],
        result["force_max"],
        "-o",
        linewidth=2,
        markersize=6,
        label=f"DIGIT {serial_number}",
    )

    plt.fill_between(
        result["gripper_width"],
        result["force_max"] - result["force_max_std"],
        result["force_max"] + result["force_max_std"],
        alpha=0.20,
    )

    add_first_contact_marker(
        result=result,
        first_contact_width=sensor_data["first_contact_width"],
        serial_number=serial_number,
    )

configure_gripper_axis(sensor_results)

plt.ylabel("Maximum Force")
plt.title("Maximum Force Comparison Between DIGIT Sensors")
plt.legend()
plt.tight_layout()

plt.savefig(
    output_folder / "combined_max_force.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ---------------------------------------------------------
# Plot 2: Mean force for both DIGIT sensors
# ---------------------------------------------------------

plt.figure(figsize=(12, 7))

for sensor_data in sensor_results.values():
    result = sensor_data["result"].copy()
    serial_number = sensor_data["serial_number"]

    result["_plot_force"] = result["force_mean"]

    plt.plot(
        result["gripper_width"],
        result["force_mean"],
        "-o",
        linewidth=2,
        markersize=6,
        label=f"DIGIT {serial_number}",
    )

    plt.fill_between(
        result["gripper_width"],
        result["force_mean"] - result["force_mean_std"],
        result["force_mean"] + result["force_mean_std"],
        alpha=0.20,
    )

    add_first_contact_marker(
        result=result,
        first_contact_width=sensor_data["first_contact_width"],
        serial_number=serial_number,
    )

configure_gripper_axis(sensor_results)

plt.ylabel("Mean Force")
plt.title("Mean Force Comparison Between DIGIT Sensors")
plt.legend()
plt.tight_layout()

plt.savefig(
    output_folder / "combined_mean_force.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(f"\nResults saved in:\n{output_folder}")
print("Created:")
print("  combined_max_force.png")
print("  combined_mean_force.png")
print("Done!")