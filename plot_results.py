"""
Make charts and a summary table from the files saved by extract_pose.py.

Run with:  python plot_results.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window needed
import matplotlib.pyplot as plt


RESULTS_DIR = "results"
FIGURES_DIR = "figures"

# The speeds in the order we want them, with one colour each
SPEEDS = ["slow", "normal", "fast"]
COLOURS = {"slow": "#2a78b5", "normal": "#3d9a5b", "fast": "#d9822b"}


# ---------------------------------------------------------------
# Step 1: load the data for each speed
# ---------------------------------------------------------------
def load_data():
    """Return a dict like {"slow": (frames, reps), ...} for files that exist."""
    data = {}
    for speed in SPEEDS:
        frames_path = os.path.join(RESULTS_DIR, f"{speed}_frames.csv")
        reps_path = os.path.join(RESULTS_DIR, f"{speed}_reps.csv")

        # Skip this speed if either file is missing
        if not os.path.exists(frames_path) or not os.path.exists(reps_path):
            print(f"Skipping {speed}: file not found")
            continue

        frames = pd.read_csv(frames_path)
        reps = pd.read_csv(reps_path)
        data[speed] = (frames, reps)
    return data


# ---------------------------------------------------------------
# Step 2: knee angle over time, one panel per speed
# ---------------------------------------------------------------
def plot_knee_angle(data):
    speeds = list(data.keys())
    fig, axes = plt.subplots(len(speeds), 1, figsize=(10, 3 * len(speeds)), squeeze=False)

    for ax, speed in zip(axes[:, 0], speeds):
        frames, reps = data[speed]
        colour = COLOURS[speed]

        # Shade the time of each stand-up (drawn first so lines sit on top)
        for _, rep in reps.iterrows():
            ax.axvspan(rep["rise_start_s"], rep["rise_end_s"], color=colour, alpha=0.15, linewidth=0)

        # Raw angle as a thin grey line, smoothed angle in the speed colour
        ax.plot(frames["time_s"], frames["knee_angle"], color="lightgrey", linewidth=0.8, label="Raw")
        ax.plot(frames["time_s"], frames["knee_angle_smooth"], color=colour, linewidth=2, label="Smoothed")

        ax.set_title(f"{speed.capitalize()} set: {len(reps)} sit-to-stands found", loc="left")
        ax.set_ylim(60, 190)
        ax.set_ylabel("Knee angle (°)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)

    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "knee_angle_over_time.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------
# Steps 3 and 4: one dot per rep, with a line at the mean
# ---------------------------------------------------------------
def plot_dots_by_speed(data, column, y_label, title, file_name, unit):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    speeds = list(data.keys())

    for i, speed in enumerate(speeds):
        reps = data[speed][1]
        values = reps[column].dropna()

        # Spread the dots a little sideways so they do not sit on top of each other
        offsets = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else [0]
        ax.scatter(i + np.array(offsets), values, color=COLOURS[speed], s=50, zorder=3)

        # Short black line at the mean, with the number written next to it
        mean = values.mean()
        ax.hlines(mean, i - 0.25, i + 0.25, color="black", linewidth=2, zorder=4)
        ax.text(i + 0.28, mean, f"{mean:.2f} {unit}" if unit == "s" else f"{mean:.1f}{unit}",
                va="center", fontsize=10)

    ax.set_xticks(range(len(speeds)))
    ax.set_xticklabels([s.capitalize() for s in speeds])
    ax.set_xlim(-0.5, len(speeds) - 0.5 + 0.3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(y_label)
    ax.set_title(title, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = os.path.join(FIGURES_DIR, file_name)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------
# Step 5: summary table, one row per speed
# ---------------------------------------------------------------
def make_summary(data):
    rows = []
    for speed, (frames, reps) in data.items():
        # Gaps between the start of one stand-up and the start of the next
        gaps = reps["rise_start_s"].diff().dropna()

        # Five Times Sit-to-Stand (5xSTS): time from the start of the 1st
        # stand-up to the end of the 5th. Left blank if fewer than 5 reps.
        if len(reps) >= 5:
            five_reps_time = reps["rise_end_s"].iloc[4] - reps["rise_start_s"].iloc[0]
        else:
            five_reps_time = np.nan

        rows.append({
            "speed": speed,
            "reps_found": len(reps),
            # points_clear is True/False, so its mean is the share of clear frames
            "clear_frames_pct": round(frames["points_clear"].mean() * 100, 1),
            "stand_up_time_mean_s": round(reps["rise_duration_s"].mean(), 3),
            "stand_up_time_sd_s": round(reps["rise_duration_s"].std(), 3),
            "time_between_reps_mean_s": round(gaps.mean(), 3) if len(gaps) > 0 else np.nan,
            # The smallest knee angle in each rep is when the person is seated
            "seated_knee_angle_mean": round(reps["min_knee_angle"].mean(), 1),
            "max_trunk_lean_mean": round(reps["max_trunk_lean"].mean(), 1),
            "five_reps_time_s": round(five_reps_time, 2),
        })

    summary = pd.DataFrame(rows)
    out_path = os.path.join(RESULTS_DIR, "summary_by_speed.csv")
    summary.to_csv(out_path, index=False)
    print(f"Saved {out_path}\n")
    print(summary.to_string(index=False))


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    data = load_data()
    if not data:
        print("No results found. Run extract_pose.py first.")
        return

    plot_knee_angle(data)
    plot_dots_by_speed(
        data,
        column="rise_duration_s",
        y_label="Stand-up time (s)",
        title="Time to stand up, by speed",
        file_name="stand_up_time_by_speed.png",
        unit="s",
    )
    plot_dots_by_speed(
        data,
        column="max_trunk_lean",
        y_label="Max trunk lean (°)",
        title="Most forward trunk lean, by speed",
        file_name="trunk_lean_by_speed.png",
        unit="°",
    )
    make_summary(data)


if __name__ == "__main__":
    main()
