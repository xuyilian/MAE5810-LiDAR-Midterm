# Collaborative 3D LiDAR SLAM, map fusion and cuboid detection with two quadcopters

MAE 5810 final project. Two LiDAR-equipped quadcopters explore an indoor arena together, build one shared 3D map,
and find every cuboid target in it, in clear air and in fog. Built on the midterm LiDAR model
(https://github.com/xuyilian/MAE5810-LiDAR-Midterm, copied unchanged into `lidar_project/`).

<p align="center">
  <a href="outputs/explorer3d_fog.mp4"><img src="outputs/previews/explorer3d_fog.gif" width="100%" alt="3D replay: one quadcopter vs two collaborating at 18 m fog visibility"></a>
  <br><sub><b>3D replay at 18 m fog visibility</b>, recorded from the interactive explorer: one quadcopter (left) against two
  collaborating (right). The white ring is the fog-limited LiDAR reach (about 12 m), points are the LiDAR map at their true
  height, and green boxes are the cuboids found at the end. Click for the MP4.</sub>
</p>

| | |
|---|---|
| **Interactive explorer** | [`outputs/scenario_explorer.html`](outputs/scenario_explorer.html): download and double-click. A fog slider and an obstacle slider replay both missions in 3D with live results. Works offline. |
| **Videos** | [3D replay at 18 m fog](outputs/explorer3d_fog.mp4) · [Fog levels, 3D](outputs/fog_scenarios.mp4) · [Fog levels, top view](outputs/fog_scenarios_top.mp4) · [Obstacle levels, 3D](outputs/obstacle_scenarios.mp4) · [Obstacle levels, top view](outputs/obstacle_scenarios_top.mp4) · [One vs two quadcopters, clear vs fog](outputs/collaborative_slam_demo.mp4) |
| **Figures** | [`outputs/figures/`](outputs/figures/) (gallery [below](#figures)) |
| **Data** | [`data/runs/`](data/runs/) (54 baseline missions) · [`data/scenarios/`](data/scenarios/) (fog and obstacle sweeps) · [`data/studies.json`](data/studies.json) (single-scan sensor studies) |

## Contents

- [The system](#the-system)
- [Scenario 1: fog level](#scenario-1-fog-level)
- [Scenario 2: obstacle level](#scenario-2-obstacle-level)
- [Interactive explorer](#interactive-explorer)
- [Baseline study: one vs two quadcopters](#baseline-study-one-vs-two-quadcopters)
- [Figures](#figures)
- [What is here](#what-is-here)
- [Reproduce](#reproduce)
- [Assumptions to know about](#assumptions-to-know-about)

## The system

| Part | Model |
|---|---|
| **Robot** | 6-DOF quadrotor with geometric controller, gusty wind and a noisy IMU (`collab/quad.py`) |
| **Sensor** | 24-channel spinning LiDAR (−30° to +10° vertical, 360° horizontal, 60 m max range): ray casting, LiDAR range equation, two-way Beer–Lambert extinction, SNR-dependent range noise, rolling-scan motion skew (midterm model) |
| **Environment** | Fog as visibility *V* → extinction α = 3.912 / *V* (Koschmieder), plus stochastic fog-backscatter false returns; wind acts on the robots |
| **Targets** | 3 to 19 cuboids of five materials (reflectance 0.05 to 0.85), plus barrels, spheres and pillars as distractors, a third of the cuboids pushed against walls |
| **Estimation** | Error-state Kalman filter + GICP scan matching, loop closure, one joint SE(3) pose graph for both robots |
| **Active perception** | Coordinated frontier exploration (robots never chase the same frontier), then inspection viewpoints around candidate objects. In fog the planner is localizability-aware: cells farther than 0.4 × the fog-limited LiDAR reach from mapped structure cost more, so paths stay near walls and objects where scan matching works |
| **Detection** | RANSAC ground removal, clustering, surface-normal test, oriented box fit |

## Scenario 1: fog level

Medium obstacle layout (9 cuboids, 8 distractors). Only the visibility changes; robot, sensor, controller, planner
and wind are identical at every level.

<p align="center">
  <a href="outputs/fog_scenarios.mp4"><img src="outputs/previews/fog_scenarios.gif" width="100%" alt="Six 3D replays of the collaborative mission at visibility clear, 70, 35, 25, 18 and 12 m"></a>
  <br><sub><b>Fog level scenario.</b> The collaborative mission at six fog levels. White ring = fog-limited LiDAR reach,
  green = detected cuboids. Click for the MP4.</sub>
</p>

<!-- fog-results:start -->
<!-- fog-results:end -->

**What it shows.** Fog shortens the usable LiDAR range (the "LiDAR reach" column, for a 20 % reflectance target).
Down to 25 m visibility both setups still find every cuboid and map almost the whole arena, and the collaborative
pair finishes the mission much sooner. Below that, scans see too little structure for scan matching, so the
position estimate drifts (position error column). With positions off by most of a metre, map points land in the
wrong place, so map completeness falls and the fitted boxes stop matching the true cuboids. Exploration itself
still covers about 99 % of the floor; the failure is in localization, not in the planner.

<p align="center">
  <img src="outputs/figures/fog_sweep_results.png" width="100%" alt="Metrics versus visibility for one and two quadcopters">
  <br><sub>Every metric against visibility. Lines are means, dots individual seeds; grey = one quadcopter, orange = two collaborating.</sub>
</p>

## Scenario 2: obstacle level

Clear air. Only the number of objects changes, from 3 cuboids + 2 distractors up to 19 + 18.

<p align="center">
  <a href="outputs/obstacle_scenarios.mp4"><img src="outputs/previews/obstacle_scenarios.gif" width="100%" alt="Six 3D replays of the collaborative mission from very sparse to extreme obstacle density"></a>
  <br><sub><b>Obstacle level scenario.</b> Collaborative mission at six clutter levels. Click for the MP4.</sub>
</p>

<!-- obstacles-results:start -->
<!-- obstacles-results:end -->

<p align="center">
  <img src="outputs/figures/obstacle_sweep_results.png" width="100%" alt="Metrics versus obstacle level for one and two quadcopters">
  <br><sub>Every metric against obstacle level. Lines are means, dots individual seeds; grey = one quadcopter, orange = two collaborating.</sub>
</p>

## Interactive explorer

[`outputs/scenario_explorer.html`](outputs/scenario_explorer.html) is one self-contained file (data and the 3D
library are embedded). Download it and double-click: GitHub shows the source of an HTML file, not the page.

<p align="center">
  <img src="outputs/previews/explorer.png" width="100%" alt="The interactive explorer: fog slider, two 3D replays, results">
</p>

- **Fog level / Obstacles** switch, and a slider for the level. Both replays (one quadcopter, two collaborating)
  restart at the chosen level.
- **3D replay**: drag to orbit, scroll or pinch to zoom, or pick the 3D, Top or Low view. Both panels move together. The floor
  shows the live occupancy grid; LiDAR points appear at their true height as they are mapped; the white sphere and ring are
  the fog-limited LiDAR reach; fog in the view thickens with the extinction coefficient.
- **Results table and charts** for the selected level, with every level charted; click a chart column to jump to it.

To add a level and rebuild the page:

```sh
python scenarios.py custom --visibility 40          # any visibility in metres
python scenarios.py custom --density extreme        # any obstacle level, clear air
python make_scenario_media.py
```

## Baseline study: one vs two quadcopters

<p align="center">
  <a href="outputs/collaborative_slam_demo.mp4"><img src="outputs/previews/collaborative_slam_demo.gif" width="100%" alt="One quadcopter vs two collaborating, clear air vs dense fog, top view"></a>
  <br><sub>One quadcopter vs two collaborating, in clear air and in dense fog (visibility 25 m). Grey = unknown, white = free,
  dots = LiDAR map, stars = active-perception goals, green = detected cuboids.</sub>
</p>

54 missions: 3 modes (one quadcopter; two without communication, maps fused afterwards; two collaborating)
× 4 visibilities × 3 seeds, plus sparse/dense clutter and an ablation without the inspection phase.
Means are in [`data/summary_table.csv`](data/summary_table.csv).

## Figures

<table>
<tr>
<td width="50%"><img src="outputs/figures/sensor_dependencies.png" alt="Sensor dependencies"><br>
<sub><b>Sensor model checks.</b> Detection range vs extinction, fog false returns vs visibility, range noise vs range,
returns vs distance to the target, motion-skew error vs speed (before and after de-skewing), returns vs target
reflectance. Simulation against the closed-form model.</sub></td>
<td width="50%"><img src="outputs/figures/coverage_vs_time.png" alt="Coverage versus time"><br>
<sub><b>Coverage over time</b> at each visibility, for the three modes.</sub></td>
</tr>
<tr>
<td><img src="outputs/figures/mapping_vs_environment.png" alt="Mapping versus environment"><br>
<sub><b>Mapping vs visibility:</b> mission time, time to 95 % of the area, path length, map completeness and accuracy.</sub></td>
<td><img src="outputs/figures/detection_vs_environment.png" alt="Detection versus environment"><br>
<sub><b>Detection vs visibility:</b> recall, precision, 3D IoU, localisation, orientation and dimension error of the found cuboids.</sub></td>
</tr>
<tr>
<td><img src="outputs/figures/performance_vs_clutter.png" alt="Performance versus clutter"><br>
<sub><b>Performance vs clutter</b> (sparse, medium, dense) for the three modes.</sub></td>
<td><img src="outputs/figures/fused_map_examples.png" alt="Fused map examples"><br>
<sub><b>Fused maps</b> with detected and true cuboids.</sub></td>
</tr>
</table>

## What is here

| Path | Content |
|---|---|
| `lidar_project/` | Midterm sensor model (ray casting, LiDAR equation, extinction, noise, skew) |
| `collab/world.py` | Arena and object generator (six obstacle levels), exact surface distance, ground-truth surface samples |
| `collab/sensor.py` | Fog: visibility to extinction (named levels or any visibility), backscatter false returns; de-skewing |
| `collab/quad.py` | 6-DOF quadrotor, geometric controller, wind, IMU |
| `collab/eskf.py` | Error-state Kalman filter (IMU prediction, GICP pose update) |
| `collab/gicp.py` | Generalized ICP |
| `collab/posegraph.py` | SE(3) pose-graph optimisation |
| `collab/slam.py` | Odometry front end, loop closure, collaborative back end, post-hoc map fusion |
| `collab/explore.py` | Occupancy grid, coordinated frontier exploration, inspection viewpoints |
| `collab/detect.py` | Cuboid detection (RANSAC ground, clustering, normal test, box fit) |
| `collab/metrics.py` | IoU, detection matching, map quality, trajectory error |
| `collab/mission.py` | Closed-loop mission and evaluation |
| `scenarios.py` | Fog-level and obstacle-level sweeps with 3D playback logs; `custom` runs any level |
| `make_scenario_media.py`, `explorer_template.html` | Explorer page, sweep figures, 3D and top-view videos, GIF previews, README tables |
| `vendor/three.min.js` | three.js r128 (MIT licence), embedded in the explorer so it works offline |
| `data/runs/` | One JSON per baseline mission; `data/summary.csv`, `data/summary_table.csv` aggregate them |
| `data/scenarios/` | One JSON per scenario mission (metrics + playback); `data/scenario_summary.csv` aggregates them |
| `outputs/` | Figures, videos, GIF previews and the explorer page |
| `report/` | Report draft (Word), its Markdown source and template: not committed to this repository |

## Reproduce

Python 3.10+ with numpy, scipy, matplotlib and imageio-ffmpeg (supplies ffmpeg); pandoc and python-docx for the report.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib imageio-ffmpeg python-docx
export OMP_NUM_THREADS=1   # one BLAS thread per mission; parallel runs otherwise oversubscribe the CPU

python -m unittest discover -s tests -v
python studies.py               # single-scan dependency studies   (about a minute)
python experiments.py           # 54 baseline missions             (about 45 min on 6 cores)
python scenarios.py sweep       # 56 fog and obstacle missions      (about 45 min on 6 cores)
python make_scenario_media.py   # explorer, sweep figures, videos, GIFs, README tables
python make_video.py            # 4 logged missions + baseline MP4 (about 8 min)
python make_figures.py
python make_report.py
```

A single mission: `python -c "from collab.mission import run_mission; print(run_mission('collab','medium',1,'dense_fog')['detection'])"`

Modes: `single`, `independent` (two robots, no communication, maps fused afterwards), `collab`.
Environments: `clear`, `light_fog` (V = 100 m), `moderate_fog` (50 m), `dense_fog` (25 m), or any visibility in
metres (`run_mission(..., env=40)`).
Obstacle levels: `very_sparse` (3 cuboids), `sparse` (5), `medium` (9), `dense` (13), `very_dense` (16), `extreme` (19).

Missions are closed loop, so results are not bit-identical across machines: small floating-point differences
between numpy/BLAS builds grow over a mission. Compare runs statistically (means over seeds).
`python experiments.py --out data/runs_rerun` reruns the baseline matrix without touching `data/runs/`.

## Assumptions to know about

- Fog backscatter uses an uncalibrated receiver suppression factor (set for 6 % false returns per beam at V = 20 m).
- Communication between the quadcopters is ideal.
- Quadcopter A's start pose is surveyed; B's start pose is known to 0.4 m / 4 deg (1 sigma).
- Visibility (extinction) is assumed known to the robots for the reflectance gate and the planner.
- Loop-closure candidates come from pose proximity, not place recognition.
- Fog in the explorer's 3D view and the videos is a visual cue scaled with the extinction coefficient; the
  measurements themselves use the physical model above.
