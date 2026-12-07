# Sit-to-stand measures from a phone video

A small project that turns a normal side-view phone video into simple movement measures, using markerless pose estimation (MediaPipe Pose). No sensors and no markers on the body: just a video.

I filmed myself doing sit-to-stands at three speeds (slow, normal and fast) and checked that the measures change in the way they should. The aim was to build and test the pipeline, not to study a group of people.

![Knee angle over time](figures/knee_angle_over_time.png)

## What it measures

For every video frame, MediaPipe finds 33 body points. The script uses the shoulder, hip, knee and ankle on the side facing the camera, and works out:

| Measure | What it means |
|---|---|
| Knee angle | Angle at the knee (hip, knee, ankle). About 85° sitting, about 177° standing. |
| Hip angle | Angle at the hip (shoulder, hip, knee). |
| Trunk lean | How far the upper body leans forward from straight up. 0° is upright. |
| Stand-up time | Time for the knee to go from clearly bent to nearly straight in each repetition. |

Repetitions are found from the smoothed knee angle. For each video, "sitting" is the bottom 15% of its knee angle range and "standing" is the top 15%. A stand-up starts at the last sitting frame and ends at the first standing frame. Using two levels, not one, stops small wobbles from being counted as repetitions.

## Results

All three videos: 5 repetitions found, right side used, body points clear in 98.5% to 100% of frames.

| Set | Stand-up time (s), mean (SD) | Time between reps (s) | Five-rep time (s) | Seated knee angle (°) | Max trunk lean (°) |
|---|---|---|---|---|---|
| Slow | 1.42 (0.19) | 8.9 | 37.1 | 84.2 | 29.8 |
| Normal | 0.53 (0.07) | 4.5 | 18.3 | 83.2 | 21.2 |
| Fast | 0.33 (0.01) | 1.9 | 7.8 | 83.4 | 20.8 |

Five-rep time runs from the start of the first stand-up to the end of the fifth.

Full table: [`results/summary_by_speed.csv`](results/summary_by_speed.csv). Per repetition: `results/*_reps.csv`.

<p>
  <img src="figures/stand_up_time_by_speed.png" width="48%">
  <img src="figures/trunk_lean_by_speed.png" width="48%">
</p>

**Sanity checks that passed**
- Stand-up time is in the expected order: slow > normal > fast.
- Seated knee angle stays about 83° to 84° in all three sets. Same seat and same person gives the same number, which suggests the measure is stable.
- The script picked the correct side (right) on its own in every video.

**One observation.** In my recordings, the slow set used more forward trunk lean (about 30°) than the normal and fast sets (about 21°). A likely reason is that without momentum, more lean is needed to bring the body weight over the feet before rising. This comes from one person and 15 repetitions, so it is an observation, not a finding.

## How the videos were recorded

- One healthy adult (me), filmed from the right side with an iPhone at 60 frames per second
- Phone held still, in portrait, at about hip height, full body in frame
- Wooden bench, seat height about XX cm, plain wall behind, no mirrors
- 5 repetitions per set, at slow, normal and fast speed
- Each video starts standing, then sitting, then the 5 repetitions

## Privacy

The raw videos are not shared, and neither is the frame-by-frame body point data (`results/*_frames.csv`). Only per-repetition results, summaries and charts are in this repository. The `.gitignore` keeps videos and frame data out of Git. The pose model is Google's public file, so it is downloaded separately rather than stored here.

## How to run it

Tested on macOS (Apple chip) with Python 3.14 and MediaPipe 1.2.3.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mediapipe opencv-python pandas matplotlib

# Download the pose model (Google, Apache 2.0 licence)
mkdir -p models
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

# Put your side-view videos in videos/ as slow.mov, normal.mov and fast.mov, then:
python extract_pose.py videos/normal.mov
python plot_results.py
```

## Limitations

- **One person, one session.** All data comes from one healthy adult. Nothing here says anything about other people, and **nothing here applies to older adults**.
- **Not checked against a reference system.** The angles were not compared with motion capture or a goniometer, so their accuracy is unknown. They are 2D angles from one camera, so they depend on the camera being side-on.
- **Stand-up time is the middle part of the rise.** It runs from clearly bent to nearly straight, so the slow start and the last small part of standing are not counted. It is useful for comparing sets, but it is shorter than a stopwatch time.
- **Five-rep time is close to, but not the same as, the clinical five times sit-to-stand test.** That test uses a standard chair and a stopwatch, so these numbers should not be compared with published norms.
- **A bench, not a chair.** Seat height and having no back rest change how people stand up.
- **Thresholds were not tuned on separate data.** The 15% sitting and standing levels were chosen by hand and checked on these same videos.

## Files

| File | What it does |
|---|---|
| `extract_pose.py` | Video in, angles and repetitions out (CSV) |
| `plot_results.py` | Charts and a summary table from the CSV files |
| `figures/` | The three charts |
| `results/` | Per-repetition results and the summary table |
