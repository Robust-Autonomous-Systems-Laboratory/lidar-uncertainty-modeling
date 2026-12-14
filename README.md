# Pointcloud Target Processing

A python package to extract planar target points from a pointcloud for automotive lidar metrology studies, calculate experiment repeatability, and evaulate the effect of adverse weather on lidar range statistics.

## Architecture

Point cloud pre-processing and statistics calculation is controlled by `gui.py`, which starts a PyQt application with PyVista graphing embedded for point cloud visualization. The accompanying diagram was generated with [https://gitdiagram.com](https://gitdiagram.com/)

![Project architecture diagram](./artifacts/architecture.png)

## Installation

Clone the package:

```
$ git clone https://github.com/Robust-Autonomous-Systems-Laboratory/lidar-uncertainty-modeling.git
```

### Required packages

Make a new virtual env and source it:
```
$ cd lidar-uncertainty-modelling
$ python3 -m venv ./lidar_venv
$ source lidar_venv/bin/activate
```

Install dependencies from `requirements.txt`:
```
$ pip install -r requirements.txt
```

## Usage

Launch the GUI by running `main.py`

```
$ cd lidar-uncertainty-modelling
$ python3 main.py
```

![Application window on startup](./artifacts/launch_window.png)

### Experiment Configuration File
This application works off an experiment configuration file created by the practioner to define the test field. This defines planar target locations, sizes, reflectivities, etc. and is necessary for the processor to properly iterate through all targets.

Experiment descriptions are YAML files located in `/cfg`. An example is located in [`/cfg/12_target_test.yaml`](/cfg/12_target_test.yaml). Each target lists:

- `x_target`, `y_target`, `z_target`: its approximate centre in the lidar frame (m). It need only be within about half a metre in range; the face is found around it automatically (see [Target location](#target-location)).
- `size`: `[width, height]` of the target face (m).
- `nominal_range` and `reflectivity`: used in the reports, and the reflectivity to separate side-by-side targets.

No extraction volume (`x_extent` etc.) is needed. Older configuration files that list one still load; the extents are ignored.

When ready to process lidar data, select the experiment you wish to process by selecting the "Load Experiment" button.

### Load Bag Directory
At present, this app only processes ROS1 bag files. Select the "Load Bag Directory" button and choose a directory containing the experiment's bags. Subdirectories are searched too, so a parent directory holding several test days can be selected at once.

Bags must be named `test##_lidar_name.bag`:

- `##` is the repeated trial number (e.g. `test7`, `test12`). It numbers the saved results, so each trial number should appear only once per lidar.
- `lidar_name` identifies a distinct lidar unit or operating mode (e.g. `vlp32_last`, `vlp32_strongest`, `ouster_1024x20`). All trials with the same `lidar_name` are processed together, in trial order, and reported as one sensor.

For example, `test3_vlp16_last.bag` is trial 3 of the `vlp16_last` lidar. Bags that do not follow this convention (e.g. `people.bag`) are skipped and listed in the terminal. The control panel summarizes the lidars and trial counts that were found.

### Select Topic
Each lidar's [PC2](https://docs.ros.org/en/noetic/api/sensor_msgs/html/msg/PointCloud2.html) topic is detected automatically when its bags publish a single PointCloud2 topic. For lidars that publish several (e.g. iris: `/pcl_combined_layer` and `/scan_line_combined_layer`), select "Select Topic" to choose one; you are asked once per lidar, not once per bag. If a topic has not been chosen, you are prompted when processing starts.

### Start Processing
Once all details are set, select the "Start" button to begin target planar processing. Bags are processed one lidar at a time, in trial order, and every target in the experiment is extracted from each bag. Each target's face is first located in the bag (see below), then Iterative Recursive Least Squares (IRLS) is used to remove noisy target points and trim the outer edges of the planar target surface area due to range binning errors caused by sharp edges. The control panel shows the current lidar, trial, target, and overall progress.

The display on the left shows the saved face points coloured by return strength (intensity, or reflectance where the lidar reports it) over the points in the surrounding 3 m cube in light grey, seen square-on from the sensor's side, so the face can be checked in the context of its post and the scene around it. The text overlay gives the fit method, where the face was found relative to its listed position, and the trial pose.

#### Target location
The lidar's pose can change between trials by a few degrees (yaw and pitch), which moves a target at 100 m several metres from its listed position, so targets are not extracted from a fixed volume. When a bag is loaded, every target is located in two passes ([`src/target_locator.py`](/src/target_locator.py)):

1. **Pose.** Each target is searched for in a wide window (±3.5° lateral, ±3° vertical, ±0.75 m range) around its listed position. The faces found for targets with no other target near them give the trial pose: starting from the largest group of faces that agree on one angle, their lateral and vertical offsets are fitted as a constant plus range × tan(yaw / pitch), and inconsistent faces are dropped. If that pose moves the targets by more than half a window (a lidar turned further, such as about 5.8° in one Ruby trial), the search is repeated around it.
2. **Final.** Every target is searched for again in a narrow window around its listed position corrected by that pose, so targets a few degrees apart are not confused, and each face is given to only one target. With the pose known, the vertical window is only half the target height plus 0.75 m, so the foot of a target's stand is not taken for a face that is not visible.

A face is recognised by its shape on each scan line: a short run of points about the target's width at a common range. Ground, walls and vegetation give runs far wider than a target, or with scattered range, and are discarded. Sparse ground (grass) that missing columns break into target-sized pieces is recognised because the scan line continues at the same range beyond the target's width, whereas beside a face it goes on to the background. For lidars that fire at fixed azimuths (Ruby, Ouster), each run's width is corrected for the column spacing, since a far face spans only two or three columns, and end columns with under a tenth of the run's typical points per column are trimmed: a dim target that returns only a few points beside a bright neighbour (the Ouster's 10% target at 100 m) would otherwise widen the bright face into what looks like the pair. Two side-by-side targets merged on one run each take a target-wide window about their predicted position; if the two windows overlap by more than half a target width, the run cannot hold both faces and only the target closer to its predicted position gets it. The same happens when the two targets' listed reflectivities differ by at least 1.5x but the two windows' median return strengths do not (or one window has under 10 points of its own): a bright face whose run is widened by blooming and beam footprint (the Ouster's 80% target at 100 m spans up to 2.15 m) is then not split with its unseen dim neighbour. Runs that line up vertically are grouped (a target with its post and stand); the face is the top of the group, and the candidate closest to the predicted position, with the expected width, is taken. If no face is found, the target is skipped with the reason rather than fitted to whatever lies near its listed position.

![Displayed 3D plot of extracted points on target, removing edge points](./artifacts/segmented_target.png)

### Next Target
If the target appears correct, select "Next Target" to save target information. After the last target of a bag, the next bag is loaded automatically; a message appears once every bag and target is processed.

If no target face is found (for example, a target outside a lidar's field of view or too dim to return), or the face cannot be fitted, the display says why, still showing the 3 m around the face or its predicted position, and "Next Target" moves on without saving anything for that target.

### Auto-Process Remaining
To process without reviewing each target, select "Auto-Process Remaining". Every remaining target of every remaining bag is extracted and saved, starting from the current position, so you can review a few targets manually first and then let the rest run. Targets with no points are skipped. Select the button again ("Stop Auto-Process") to stop after the current target; the display then shows where processing stopped, and you can continue manually or resume auto-processing.

Each auto-process run writes `auto_process_log_<date>_<time>.csv` to `results/<experiment>/`, listing every lidar/trial/target with whether it was saved, skipped or set aside for manual review (and why), the number of points saved, where the face was found (`face_x/y/z`, `face_range`, and its offset from the listed position) and the trial's estimated yaw and pitch, so unreviewed extractions can be audited. The `range_step_cm` and `range_step_detail` columns mark faces with a range step (below).

### Range step warning
Some faces come back at two range levels: blocks of neighbouring pixels sit several centimetres (up to about 15 cm) nearer than the rest of the face. This is seen mostly on the VLP-32's dim 10% targets at 45-100 m. Each saved face is checked: its points are grouped into pixels (scan line x 0.1 deg of azimuth, at least 10 returns each) and each pixel's median range is fitted by a plane, then by a plane plus a two-level offset. A step is reported when the offset is at least 5 cm, the step model fits the pixels to a quarter of the offset, it at least halves the plane-only scatter, and each level holds at least 2 pixels. A tilted or turned target is still a plane, so it is not reported. The thresholds are the `RANGE_STEP_*` constants in `src/target_processing.py`.

The check does not change the points. A face with a step is shown with a red "RANGE STEP" line in the view and in the status panel, and is set aside for a manual box (below). If that option is off, the face is saved as found and a message after the run lists every saved face with a step.

### Manual box review
Some targets need their face selected by hand: a target side by side with another (their faces can merge on one scan line, as with the two 1 m targets at 100 m), and a face with a range step. A target's `manual_review: true` (or `false`) in the experiment file forces this on (or off). With "Set aside flagged targets for manual box review" ticked (the default), auto-process does not save these targets: it keeps the points around each (within 2.5 m of the face and of its predicted position) and carries on, so the run does not wait for you. When the last bag is done, each set-aside target is shown in turn, so you can review them all before generating the report:

- The points are coloured by return strength (a bright and a dim target look different), with a box around the face auto-process found, or around the predicted position if it found none. The box's depth runs along the face's normal when the auto-selected face is a clean plane (points within 1.5 cm RMS of it), otherwise along the line of sight.
- Drag the orange handle on each face of the box to move that face, or the centre handle to move the whole box. Drag a face of the box (anywhere but a handle) to rotate it about its centre; right-drag scales the whole box. The handles stay the same size on screen whatever the box size or zoom. The view can be rotated as usual to reach the depth handles.
- **Align Box to Face** turns the box so its depth runs along the normal of a plane fitted to the points inside it, keeping its size. The plane fit is robust: it refits without points more than 3 robust sigmas off the plane. It does nothing when those points do not define a plane, for example a single scan line; rotate the box by hand then.
- The text at the top gives the box's depth, width and height, the direction of its depth axis (yaw, pitch, and the angle off the line of sight), and how many points are inside, after every change. The view uses parallel projection with a distance scale in metres on its left and bottom edges, so sizes on screen can be read off directly, at any depth.
- **Fit Box** fits the target to every point inside the box and shows them in magenta. The box is the selection: none of the automatic face filtering is applied (no reflectivity split, rectangle trim, depth gate or post/edge scan-line drop), so draw it to just enclose the face. Range residuals come from the usual plane > ring line > fixed beam fallback. A point keeps no residual, and so is left out of the statistics, only when the ring-line fallback is used and its channel has too few returns for a line fit; the fit detail reports how many. **Accept & Save** saves it (fitting first if needed). **Skip Target** saves nothing; the report lists the target under Fit Failures as "Skipped in review". **Stop Review** leaves the rest for later: "Review Set-Aside Targets (N)" resumes them.
- After the last target you are offered to evaluate repeatability. Evaluating it while targets still await review asks first, since they are left out of the report.

Set-aside targets are kept on disk, so a review can be finished in a later session. Each one is written next to its target's results as `review_pending_<trial>.json`, with why it was flagged, the starting box and what auto-process found. The points around it are written as `review_pending_<trial>.vtu`. Any face or failure record an earlier run saved for that target is removed, so the report never uses a stale result for a target waiting for review. To resume, start the GUI and load the experiment YAML: the status panel says how many targets are still waiting, and "Review Set-Aside Targets (N)" shows them. The bags are not needed, since the stored points are used. The pending files are removed when a target is saved or skipped, by the review or by processing it again. Processing again keeps every earlier set-aside target queued; one that is set aside again replaces its earlier entry.

A face saved from a box gets `manual_box_<trial>.json` next to it (the box centre, axes and size, its axis-aligned bounds, why it was flagged, the fit), and each review appends to `manual_review_log_<date>.csv`. When stepping through targets by hand, a flagged target is marked in the status panel, and "Select Box Manually" draws the box for the current target (flagged or not); after Accept & Save or Skip Target the next target is shown.

### Saved Results
Extracted target points are saved to `results/<experiment>/<lidar_name>/<target>/` as `inner_planar_target_points_<##>.csv` and `.vtk`, numbered by the bag's trial number, along with `point_counts_per_scan_<##>.csv`. Re-processing a trial overwrites its files. When the face is fitted, scan lines that cross only the target's post (narrow), straddle its edge (noisy), or sit off the plane of the other lines (a line whose beams partly hit something in front of or behind the face, such as a frame or the stand top, needing at least four lines to tell which is wrong) are dropped, and the plane is refitted until the face stops changing. Each point includes its `calculated_range`, its signed orthogonal distance to the fitted target plane (`plane_distance`), and its offset from the plane measured along its own beam (`range_residual`).

### Statistics

Statistics follow a fixed protocol (ISO 5725 repeatability, GUM uncertainty budget, and two-condition hypothesis tests). Two buttons run them:

- **Evaluate Repeatability**: how repeatable are the repeated, nominally identical trials of one experiment?
- **Compare to Baseline**: did changing a variable (e.g. weather) shift the measured range, or change its uncertainty, relative to a baseline experiment?

#### Trial aggregation
Each trial (one bag, one lidar, one target) is reduced to one row before any between-trial statistics, so trials with more points do not carry more weight (no pseudoreplication):

- **Trial mean x<sub>i</sub>**: the unweighted mean of the points' `calculated_range`.
- **Within-trial SD s<sub>i</sub>**: the standard deviation of each point's `range_residual`, its range offset from the fitted target model measured along its own beam. This removes the geometric range variation across a target that is not square-on to the lidar, while keeping s<sub>i</sub> in true range units. Results saved before `range_residual` was exported are handled by refitting the saved points.
- **Day**: the local calendar date of the trial's earliest point `timestamp`, used for the day-to-day drift check. Trials with no timestamp are treated as day "unknown" and left out of the drift test.

Trials with n<sub>i</sub> below 25% of the median for that lidar and target are flagged as degraded, and an inverse-variance weighted mean is given in the CSV alongside the unweighted mean.

#### Evaluate Repeatability
Load the experiment, then select "Evaluate Repeatability". For every lidar and target:

1. **Drift check**: a one-way ANOVA of the trial means grouped by day. When p ≥ 0.05, s<sub>r</sub> is the sample SD of all trial means and s<sub>day</sub> = 0. When p < 0.05, s<sub>r</sub> is the within-day SD and s<sub>day</sub> the between-day variance component (ISO 5725-3).
2. **Precision**: intermediate precision s<sub>I</sub> = √(s<sub>r</sub>² + s<sub>day</sub>²) (equal to s<sub>r</sub> without drift), with a χ² 95% confidence interval (df = k − 1).
3. **Repeatability limit**: r = 2.8 · s<sub>I</sub>, the largest difference expected between two independent trials at 95% confidence.
4. **GUM budget**: u<sub>c</sub> = √(s<sub>r</sub>² + s<sub>day</sub>² + u<sub>spec</sub>² + u<sub>res</sub>²) and U<sub>95</sub> = 2 · u<sub>c</sub>.

The Type B terms come from [`cfg/lidar_type_b_uncertainty.yaml`](/cfg/lidar_type_b_uncertainty.yaml): per lidar, the manufacturer range accuracy ±a (u<sub>spec</sub> = a/√3, rectangular) and the range resolution step (u<sub>res</sub> = step/√12). Values left `null` count as zero, and the report flags that lidar's U<sub>95</sub> as a Type A lower bound.

Static mount offsets come from [`cfg/lidar_mount_offsets.yaml`](/cfg/lidar_mount_offsets.yaml): per lidar, the position of its point-cloud origin in a tripod-plate frame (`translation_m`, metres) and its axes' orientation (`rotation_rpy_deg`). Where a translation is non-zero, the repeatability and comparison reports measure every point's range from the plate reference point, |R·p + t|, recomputed from the saved x, y, z. That puts all lidars on one reference, so the mean ranges can be compared with each other and with the nominal ranges. The offsets are applied at report time, so editing the file and re-running "Evaluate Repeatability" is enough: no bags need reprocessing. Saved target-point CSVs keep the lidar's own `calculated_range`. Each trial's `range_reference` column in `repeatability_trials.csv` records `plate` or `lidar`. Both conditions in a comparison use the same offsets.

Outputs in `results/<experiment>/`:

- `repeatability_report.pdf`: method, Type B inputs, precision-vs-range overview, one statistics table per target (k, days, drift p, s<sub>r</sub>, s<sub>day</sub>, s<sub>I</sub> with CI, r, median s<sub>i</sub>, U<sub>95</sub>, fit method), one chart per target (trial means spread by day with ± U<sub>95</sub>, and s<sub>i</sub> per trial), fit failures, and a per-trial appendix. Only the lidars in `REPORT_CHART_LIDARS` in `src/gui.py` are charted (set it to `None` to chart all); tables include every lidar.
- `repeatability_trials.csv` (one row per trial), `repeatability_summary.csv` (one row per lidar and target), `repeatability_fit_failures.csv`.

If two targets' saved faces from the same bag share points (at least 10% of the smaller face), the same face was saved for both. Both trials are then excluded from the statistics and listed under Fit Failures as "Shared face", since the saved points cannot show which target the face belongs to.

An example report is located here: [`/results/12_target_test/repeatability_report.pdf`](./results/12_target_test/repeatability_report.pdf)

#### Compare to Baseline
Process the changed-condition bags as their own experiment, so their results land in their own `results/<experiment>/` folder. Lidars and targets are matched by name, so keep the lidar names in the bag names and the target names in the experiment YAML the same as in the baseline. Then select "Compare to Baseline" and choose the baseline results folder, then the changed-condition results folder (preselected to the loaded experiment). For every lidar and target in both:

- **Mean shift**: Δ = mean(changed) − mean(baseline), tested with Welch's two-sample t-test (reported with its 95% CI). If either condition's trial means fail a Shapiro-Wilk test or contain an outlier (robust z > 3.5), the Mann-Whitney U test is used instead, with the Hodges-Lehmann median shift. The shift is **statistically significant** when p < 0.05, and **practically significant** when it also exceeds the baseline repeatability limit r.
- **Run-to-run precision**: Brown-Forsythe test on the trial means, with the ratio s<sub>I,new</sub>/s<sub>I,base</sub> and r<sub>new</sub>.
- **Within-trial point scatter**: Mann-Whitney U on the trials' s<sub>i</sub> (decides), with Welch's t on ln(s<sub>i</sub>²) alongside.
- **Updated uncertainty**: U<sub>95</sub> recomputed with the changed condition's s<sub>I</sub>. It is shown in bold where either precision measure increased significantly, i.e. where it replaces the baseline U<sub>95</sub>.

Because both conditions use the same fixture and sensors, Type B errors cancel, so r (not U<sub>95</sub>) is the practical reference. The tests are run at α = 0.05 for every lidar and target with no multiple-comparison correction; the report states how many significant results to expect by chance.

Outputs in the changed-condition folder: `comparison_vs_<baseline>_report.pdf` (decision summary, mean-shift forest plot per lidar, detail tables, per-target charts of both conditions, fit failures), `comparison_vs_<baseline>_results.csv`, and `comparison_vs_<baseline>_trials.csv`.

## To Do
Several functional updates are planned for the future of this processing application, including:

- Robust user interface to catch out-of-order errors
- Expanded data input types, including bag2 and PCDs

## Related
This processing pipeline __supercedes__ an initial experiment processing architecture, located at https://github.com/Robust-Autonomous-Systems-Laboratory/open-lidar-evaluation

## Acknowledgement
This work is supported by the United States National Institute of Standards and Technology (NIST) Grant 60NANB24D227.

## Contact

Ian Q. Mattson, iqmattso \<at\> mtu.edu
