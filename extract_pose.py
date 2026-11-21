"""
extract_pose.py

Reads a side-view video of someone doing sit-to-stands, finds the body
points in every frame with MediaPipe Pose, and saves two CSV files:

  results/<name>_frames.csv  one row per frame: knee, hip and trunk angles
  results/<name>_reps.csv    one row per sit-to-stand: timing and angles

How to run (from the project folder, with (.venv) active):
  python extract_pose.py videos/normal.mov

The raw video never leaves your computer. Only numbers are saved.
"""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# MediaPipe gives 33 body points. These are the numbers for the ones we need.
POINTS = {
    "left":  {"shoulder": 11, "hip": 23, "knee": 25, "ankle": 27},
    "right": {"shoulder": 12, "hip": 24, "knee": 26, "ankle": 28},
}


# ---------------------------------------------------------------------------
# Small maths helpers
# ---------------------------------------------------------------------------

def angle_at(a, b, c):
    """Angle in degrees at point b, made by the lines b->a and b->c.
    Example: angle_at(hip, knee, ankle) is the knee angle.
    About 90 when sitting, close to 180 when standing straight."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def trunk_lean(hip, shoulder):
    """How far the trunk (hip -> shoulder line) leans away from straight up.
    0 = upright. Bigger number = leaning more.
    Note: in images, y goes DOWN, so 'up' is (0, -1)."""
    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]
    return float(np.degrees(np.arctan2(abs(dx), -dy)))


# ---------------------------------------------------------------------------
# Step A: run MediaPipe on every frame
# ---------------------------------------------------------------------------

def extract_landmarks(video_path, model_path):
    """Returns a table with one row per frame: time and the pixel
    positions (and visibility) of shoulder, hip, knee and ankle on BOTH sides.
    We keep both sides for now and choose the better side later."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Video: {video_path.name} | {fps:.1f} frames per second")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,   # video mode follows the person between frames
        num_poses=1,
    )

    rows = []
    frame_idx = 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break  # end of video

            h, w = frame_bgr.shape[:2]
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            timestamp_ms = int(round(frame_idx * 1000 / fps))
            result = landmarker.detect_for_video(image, timestamp_ms)

            row = {"frame": frame_idx, "time_s": frame_idx / fps}
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                for side, ids in POINTS.items():
                    for name, i in ids.items():
                        # MediaPipe gives x, y between 0 and 1. We turn them into pixels
                        # so that angles are correct even when the video is not square.
                        row[f"{side}_{name}_x"] = lms[i].x * w
                        row[f"{side}_{name}_y"] = lms[i].y * h
                        row[f"{side}_{name}_vis"] = lms[i].visibility
            rows.append(row)

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"  processed {frame_idx} frames...")

    cap.release()
    print(f"Done: {frame_idx} frames")
    return pd.DataFrame(rows), fps


# ---------------------------------------------------------------------------
# Step B: choose the side facing the camera and compute angles
# ---------------------------------------------------------------------------

def choose_side(df):
    """Pick the side (left or right) that MediaPipe could see best on average."""
    scores = {}
    for side in POINTS:
        cols = [f"{side}_{n}_vis" for n in POINTS[side] if f"{side}_{n}_vis" in df]
        scores[side] = df[cols].mean().mean() if cols else 0.0
    side = max(scores, key=scores.get)
    print(f"Side used: {side} (visibility left={scores['left']:.2f}, right={scores['right']:.2f})")
    return side


def compute_angles(df, side, fps, min_visibility=0.5):
    """Adds knee, hip and trunk angles for the chosen side.
    Frames where the points are unclear are left empty, then small gaps are filled."""
    out = df[["frame", "time_s"]].copy()
    if f"{side}_knee_x" not in df:
        raise SystemExit("No body found in any frame. Check the video and lighting.")

    def pt(name, r):
        return (r[f"{side}_{name}_x"], r[f"{side}_{name}_y"])

    knee, hip, trunk, ok_list = [], [], [], []
    for _, r in df.iterrows():
        vis = [r.get(f"{side}_{n}_vis", np.nan) for n in POINTS[side]]
        ok = not np.any(pd.isna(vis)) and min(vis) >= min_visibility
        ok_list.append(ok)
        if ok:
            knee.append(angle_at(pt("hip", r), pt("knee", r), pt("ankle", r)))
            hip.append(angle_at(pt("shoulder", r), pt("hip", r), pt("knee", r)))
            trunk.append(trunk_lean(pt("hip", r), pt("shoulder", r)))
        else:
            knee.append(np.nan); hip.append(np.nan); trunk.append(np.nan)

    out["knee_angle"], out["hip_angle"], out["trunk_angle"] = knee, hip, trunk
    out["points_clear"] = ok_list

    # Fill short gaps (up to 0.25 s) by drawing a straight line between good frames.
    max_gap = max(1, int(0.25 * fps))
    for col in ["knee_angle", "hip_angle", "trunk_angle"]:
        out[col] = out[col].interpolate(limit=max_gap, limit_area="inside")
        # Light smoothing (moving average over about 0.15 s) to remove jitter.
        win = max(3, int(0.15 * fps) | 1)
        out[col + "_smooth"] = out[col].rolling(win, center=True, min_periods=1).mean()

    # Save the points of the chosen side too (useful later for a stick-figure GIF).
    for n in POINTS[side]:
        out[f"{n}_x"] = df[f"{side}_{n}_x"]
        out[f"{n}_y"] = df[f"{side}_{n}_y"]
    return out


# ---------------------------------------------------------------------------
# Step C: find each sit-to-stand from the knee angle
# ---------------------------------------------------------------------------

def find_reps(frames, low_frac=0.15, high_frac=0.85):
    """Finds repetitions using the smoothed knee angle.

    We look at this video's own range of knee angles:
      'sitting'  = knee angle in the bottom 15% of the range
      'standing' = knee angle in the top 15% of the range
    A sit-to-stand (the 'rise') starts the last moment you are still sitting
    and ends the first moment you are standing.
    Using two different levels (not one) stops tiny wobbles counting as reps."""
    knee = frames["knee_angle_smooth"].to_numpy()
    t = frames["time_s"].to_numpy()
    valid = ~np.isnan(knee)
    if valid.sum() < 10:
        return pd.DataFrame()

    lo_ref, hi_ref = np.percentile(knee[valid], [5, 95])
    rng = hi_ref - lo_ref
    low = lo_ref + low_frac * rng
    high = lo_ref + high_frac * rng
    print(f"Knee range about {lo_ref:.0f} to {hi_ref:.0f} degrees "
          f"(sitting below {low:.0f}, standing above {high:.0f})")

    reps = []
    state = "sitting" if knee[valid][0] < high else "standing"
    last_sitting_i = None   # last frame where we were still sitting
    current = None
    for i in range(len(knee)):
        if np.isnan(knee[i]):
            continue
        if knee[i] <= low:
            last_sitting_i = i
        if state == "sitting" and knee[i] >= high and last_sitting_i is not None:
            current = {"rise_start_i": last_sitting_i, "rise_end_i": i}
            state = "standing"
        elif state == "standing" and knee[i] <= low:
            if current is not None:
                current["sit_end_i"] = i
                reps.append(current)
                current = None
            state = "sitting"
    if current is not None:          # stood up but video ended before sitting down
        current["sit_end_i"] = None
        reps.append(current)

    rows = []
    prev_end = 0   # where the previous rep finished sitting down
    for n, r in enumerate(reps, start=1):
        s, e = r["rise_start_i"], r["rise_end_i"]
        rise = frames.iloc[s:e + 1]
        seated = frames["knee_angle"].iloc[prev_end:e + 1]   # sitting part before this rise
        row = {
            "rep": n,
            "rise_start_s": round(t[s], 3),
            "rise_end_s": round(t[e], 3),
            "rise_duration_s": round(t[e] - t[s], 3),        # time to stand up
            "min_knee_angle": round(np.nanmin(seated), 1),    # knee angle when seated
            "max_trunk_lean": round(np.nanmax(rise["trunk_angle"]), 1),
            "min_hip_angle": round(np.nanmin(rise["hip_angle"]), 1),
        }
        if r["sit_end_i"] is not None:
            row["sit_down_end_s"] = round(t[r["sit_end_i"]], 3)
            row["full_cycle_s"] = round(t[r["sit_end_i"]] - t[s], 3)  # stand up + sit down
            prev_end = r["sit_end_i"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Sit-to-stand measures from a side-view video")
    parser.add_argument("video", type=Path, help="path to the video, e.g. videos/normal.mov")
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_full.task"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model file not found: {args.model}. See the download step.")
    args.out.mkdir(exist_ok=True)
    name = args.video.stem   # e.g. 'normal'

    raw, fps = extract_landmarks(args.video, args.model)
    side = choose_side(raw)
    frames = compute_angles(raw, side, fps)
    reps = find_reps(frames)

    clear = frames["points_clear"].mean() * 100
    print(f"Frames with clear body points: {clear:.0f}%")

    frames.round(3).to_csv(args.out / f"{name}_frames.csv", index=False)
    reps.to_csv(args.out / f"{name}_reps.csv", index=False)

    print(f"\nFound {len(reps)} sit-to-stands:")
    if len(reps):
        print(reps[["rep", "rise_start_s", "rise_duration_s",
                    "min_knee_angle", "max_trunk_lean"]].to_string(index=False))
        print(f"\nAverage time to stand up: {reps['rise_duration_s'].mean():.2f} s")
    print(f"\nSaved: {args.out / (name + '_frames.csv')}")
    print(f"Saved: {args.out / (name + '_reps.csv')}")


if __name__ == "__main__":
    main()
