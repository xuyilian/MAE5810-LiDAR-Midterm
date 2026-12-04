# Collaborative 3D LiDAR SLAM, map fusion and cuboid detection with two quadcopters

MAE 5810 final project. Built on the midterm LiDAR model
(https://github.com/xuyilian/MAE5810-LiDAR-Midterm, copied unchanged into `lidar_project/`).

## Video

<a href="outputs/explorer3d_fog.mp4"><img src="outputs/previews/explorer3d_fog.gif" width="100%" alt="3D replay: one quadcopter vs two collaborating at 18 m fog visibility"></a>

<sub>3D replay at 18 m fog visibility: one quadcopter (left) against two collaborating (right). Click for the MP4.</sub>

## What is here

| Path | Content |
|---|---|
| `lidar_project/` | Midterm sensor model (ray casting, LiDAR equation, extinction, noise, skew) |
| `collab/world.py` | Arena and object generator, exact surface distance, ground-truth surface samples |
| `collab/sensor.py` | Fog: visibility to extinction, backscatter false returns; de-skewing |
| `collab/quad.py` | 6-DOF quadrotor, geometric controller, wind, IMU |
| `collab/eskf.py` | Error-state Kalman filter (IMU prediction, GICP pose update) |
| `collab/gicp.py` | Generalized ICP |
| `collab/posegraph.py` | SE(3) pose-graph optimisation |
| `collab/slam.py` | Odometry front end, loop closure, collaborative back end, post-hoc map fusion |
| `collab/explore.py` | Occupancy grid, coordinated frontier exploration, inspection viewpoints |
| `collab/detect.py` | Cuboid detection (RANSAC ground, clustering, normal test, box fit) |
| `collab/metrics.py` | IoU, detection matching, map quality, trajectory error |
| `collab/mission.py` | Closed-loop mission and evaluation |
| `data/runs/` | One JSON per mission; `data/summary.csv`, `data/summary_table.csv` aggregate them |
| `outputs/figures/`, `outputs/collaborative_slam_demo.mp4` | Report figures and demo video |
| `report/` | Report draft (Word), its Markdown source and template |

## Reproduce

Python 3.10+ with numpy, scipy, matplotlib; ffmpeg for the video; pandoc and python-docx for the report.

```sh
python -m unittest discover -s tests -v
python studies.py          # single-scan dependency studies   (seconds)
python experiments.py      # 54 missions                       (about 45 min on 2 cores)
python make_video.py       # 4 logged missions + MP4           (about 8 min)
python make_figures.py
python make_report.py
```

A single mission: `python -c "from collab.mission import run_mission; print(run_mission('collab','medium',1,'dense_fog')['detection'])"`

Modes: `single`, `independent` (two robots, no communication, maps fused afterwards), `collab`.
Environments: `clear`, `light_fog` (V = 100 m), `moderate_fog` (50 m), `dense_fog` (25 m).

## Assumptions to know about

- Fog backscatter uses an uncalibrated receiver suppression factor (set for 6 % false returns per beam at V = 20 m).
- Communication between the quadcopters is ideal.
- Quadcopter A's start pose is surveyed; B's start pose is known to 0.4 m / 4 deg (1 sigma).
- Visibility (extinction) is assumed known to the robots for the reflectance gate and the planner.
- Loop-closure candidates come from pose proximity, not place recognition.
