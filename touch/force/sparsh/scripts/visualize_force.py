import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Change this to your CSV file
csv_file = "/ontouch/force_logs/force_log_20260717_154607.csv"

# Read the CSV
df = pd.read_csv(csv_file)
serial_numbers = {
    0: "D20866",
    1: "D20955",
}
csv_path = Path(csv_file)

plots_folder = csv_path.parent / "plots"

# Create a folder with the CSV filename (without .csv)
output_folder = plots_folder / csv_path.stem
output_folder.mkdir(parents=True, exist_ok=True)

#add the above serial number into tge graoh plots
for sensor in [0, 1]:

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

    # Replace NaN (only one reading in a step)
    result = result.fillna(0)

    # Convert contact to 0 or 1
    result["contact"] = (result["contact"] > 0).astype(int)

    # Find first contact
    if (result["contact"] == 1).any():

        first_contact = result.loc[
            result["contact"] == 1,
            "step_number",
        ].iloc[0]

        result["relative_step"] = (
            result["step_number"] - first_contact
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

        first_contact = None
        result["relative_step"] = result["step_number"]
        result["phase"] = "No Contact"

    # Save processed CSV
    result.to_csv(
    output_folder / f"{serial_numbers[sensor]}_processed.csv",
    index=False,
)

    plt.figure(figsize=(10, 6))

    plt.plot(
        result["gripper_width"],
        result["force_max"],
        "-o",
        linewidth=2,
        markersize=6,
        label="Average Max Force",
    )

    plt.fill_between(
        result["gripper_width"],
        result["force_max"] - result["force_max_std"],
        result["force_max"] + result["force_max_std"],
        alpha=0.25,
        label="Std. Dev.",
    )

    if first_contact is not None:

        plt.axvline(
            first_contact,
            color="green",
            linestyle="--",
            linewidth=2,
            label="First Contact",
        )

        plt.axvspan(
            result["gripper_width"].min(),
            first_contact,
            color="skyblue",
            alpha=0.15,
        )

        plt.axvspan(
            first_contact,
            result["gripper_width"].max(),
            color="lightcoral",
            alpha=0.15,
        )

    plt.xticks(result["gripper_width"])
    # cap the x-axis to the range of gripper widths in the data
    plt.xlim(result["gripper_width"].min(), result["gripper_width"].max())
    # flip the x-axis to have the gripper width decrease from left to right
    plt.gca().invert_xaxis()

    plt.xlabel("Gripper Width")
    plt.ylabel("Maximum Force")
    
    plt.title(f"DIGIT {serial_numbers.get(sensor, sensor)} - Maximum Force")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_folder / f"{serial_numbers.get(sensor, sensor)}_max_force.png",
        dpi=300,
    )

    plt.close()


    plt.figure(figsize=(10, 6))

    plt.plot(
        result["gripper_width"],
        result["force_mean"],
        "-o",
        linewidth=2,
        markersize=6,
        label="Average Mean Force",
    )

    plt.fill_between(
        result["gripper_width"],
        result["force_mean"] - result["force_mean_std"],
        result["force_mean"] + result["force_mean_std"],
        alpha=0.25,
        label="Std. Dev.",
    )

    plt.xlim(result["gripper_width"].min(), result["gripper_width"].max())
    # flip the x-axis to have the gripper width decrease from left to right
    plt.gca().invert_xaxis()

    if first_contact is not None:

        plt.axvline(
            first_contact,
            color="green",
            linestyle="--",
            linewidth=2,
            label="First Contact",
        )

        plt.axvspan(
            result["gripper_width"].min(),
            first_contact,
            color="skyblue",
            alpha=0.15,
        )

        plt.axvspan(
            first_contact,
            result["gripper_width"].max(),
            color="lightcoral",
            alpha=0.15,
        )

    plt.xticks(result["gripper_width"])

    plt.xlabel("Gripper Width")
    plt.ylabel("Mean Force")
    plt.title(f"DIGIT {serial_numbers.get(sensor, sensor)} - Mean Force")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

# serial number for saving logic as well
    plt.savefig(
        output_folder / f"{serial_numbers.get(sensor, sensor)}_mean_force.png",
        dpi=300,
    )

    plt.close()

print(f"\nResults saved in:\n{output_folder}")
print("Done!")