# Reliability-guided human motion prediction for the xArm7

Code and data for the paper *Beyond Uncertainty: Reliability-Aware Human Motion Prediction and
Adaptive Robot Decision-Making for Collaborative Manipulation* (ARSO 2027).

A single webcam tracks a person's elbow, wrist and hand while they reach between dots on a shared
table. Forecasters predict the next 1.5 s of arm motion, and a learned reliability score r_t
estimates whether each forecast will stay within 32 px (about 4 cm) over the next second. The
planner uses that score to choose how fast the xArm7 moves along a fixed pick-and-place path
(dot 6 to dot 8): it slows down or stops when the forecast should not be trusted.

## Pipeline

Scripts are named by stage. Run them from this folder.

| Stage | Scripts | What it does |
|---|---|---|
| 1. Calibration | `calib_*`, `cam_common.py` | table homography from the dots, drift check, re-registration after a camera move |
| 1. Perception | `percep_*` | keypoint recording, visibility, latency and annotation checks |
| 2. Data | `data_*` | record reaches (E1–E5), prepare 16 Hz tracks, freeze the train/val/cal/test split |
| 3. Forecasting | `fc_*` | baselines, deterministic GRU, multimodal GRU, fine-tuned STS-GCN, degraded-view tests |
| 4. Reliability | `rel_*` | features (observation quality, uncertainty, recent errors), the calibrated score r_t and the threshold τ (`FTR_BUDGET = 0.10` in `rel_train.py` gives τ = 0.73) |
| 5. Planning | `plan_*` | robot model, offline replay used to tune the planner settings, caution sweep |
| 6. Live testing | `live_*` | the planners on the real arm, self-tests, freezing, analysis |
| Evaluation | `eval_locked_test.py` | the one run on the locked test set |
| Paper figures | `paper_figs/` | scripts for the paper's Figs. 2 and 3 at 600 dpi |

## Folders

| Folder | Contents |
|---|---|
| `calib/` | calibrations and their analysis from the parked-arm recordings |
| `logs/` | parked-arm recordings (E1–E5), prepared tracks, forecasting and reliability results |
| `h3/` | live testing with the arm running: `h3/calib/` (calib_live2–4), `h3/logs/` (every live run), `h3/photos/` |
| `paper_figs/` | figure scripts and the PNGs used in the paper |

## Participants and live results

P01 (the first author) provided all training data. All models and planner settings were frozen
before live testing. P01 then ran all ten planners in two sessions (A and B) on the same day. P02
and P03 had never been in the training data and ran the GRU and v2 planners only. The live runs are
in `h3/logs/C_*`, and runs that were stopped early are kept with an `X_` prefix but not analysed.
`h3/logs/live_results_corrected/` holds the numbers behind the paper's Table II and Fig. 3. The
session protocol and safety rules are in `H3_LIVE_PROTOCOL.md`.

Install (same pins as `arm_mimic.py`):
```
pip install --user "mediapipe==0.10.21" "numpy<2" opencv-python matplotlib xarm-python-sdk
```
The forecasters also need `pip install torch`.


## 1. Calibration and perception (`calib_*`, `percep_*`)

**None of these scripts moves the arm.** Where the arm is involved, you jog it yourself
(UFactory Studio, teach mode or your own scripts) and the tool only *reads* its position. The
perception recordings are done with the robot parked.

| What it measures | Tool | What you get |
|---|---|---|
| Camera not moved during a session | `calib_drift_check.py` | OK / MOVED check against the calibration's reference frame (run at the start and end of every session) |
| 12–20 table dots, several held out | `calib_collect.py calib` | point list + reference frame |
| Table homography and its held-out error | `calib_analyze.py` | held-out, leave-one-out and in-sample errors, ECDF plot, error map, `camera_calibration_s3.json` |
| Error for points above the table (parallax) | `calib_collect.py parallax` + `calib_parallax.py` | error vs height table and plots, height at which parallax exceeds the calibration error |
| Small camera shift, no new dots | `calib_reregister.py` | the calibration moved by the measured shift, with a new reference frame |
| Camera moved, no arm needed | `calib_from_clicks.py` | a new calibration from 4 clicked corner dots, reusing the dots' robot X, Y, Z |
| Elbow/wrist/hand (+shoulder) recordings | `percep_record.py` | `frames/`, `frames.csv`, `events.csv`, `meta.json` |
| Frame rate, dropped frames, missing keypoints, jitter | `percep_analyze.py` | `summary.json`, per-frame visibility CSV, plots |
| End-to-end perception latency | `percep_latency_test.py` (+ `percep_timing.py`) | camera latency distribution + detection time |
| Hand-annotated keypoint check | `percep_annotate.py` | your clicks on about 130 frames, pixel error, PCK, missed-when-visible rates |

Run everything from this folder. Keep the camera resolution the same for every step
(pass the same `--width/--height`).

### Order of work (your steps on the robot)

**A. Latency test (camera already calibrated: do NOT move the camera or tripod).** Bring the
laptop screen into the camera's view instead, e.g. lay the laptop on the table under the camera
with the lid opened back so the screen faces up. Then:
```
python3 percep_latency_test.py --out logs/latency01 --flips 40 --camera 0
```
The window shows the live camera view: click two opposite corners of the laptop screen as it
appears there (r = redo), press SPACE, and keep everything still for about 40 s while the
window flips black/white full screen. The result includes the screen's refresh delay, so it
slightly overestimates the camera's latency. Put the laptop back afterwards and run the drift
check before the next recording. Then the timing summary (also uses the E1-E4 recordings):
```
python3 percep_timing.py logs/E1_s01 logs/E2_s01 logs/E3_s01 logs/E4_s01 logs/E1_s02 logs/E2_s02 logs/E3_s02 logs/E4_s02 --latency logs/latency01
```

**B. Mount the camera rigidly** in its final reach-view position. Do not touch it again this session.

**C. Calibration points (12–20).**
```
python3 calib_collect.py calib --out calib/calib_session.json        # add --arm manual if the SDK can't connect
```
- Keep the gripper pointing straight down (roll 180, pitch 0) so the tip is directly below the TCP.
- For each point: jog the tip until it **touches the table**, click the tip in the image (use the
  zoom inset), then press `r`. The script reads the arm's X/Y/Z. It warns if Z drifts more than
  3 mm from the other points, which means the tip isn't on the table.
- Cover the **whole area people reach into**: corners, edges and interior, spread evenly. Now that
  the arm can move, avoid the dead space of the 9-point session.
- Collect 16 if you can. 12 is the minimum.

Then:
```
python3 calib_analyze.py calib/calib_session.json --holdout 4
```
The 4 held-out points are chosen at random with `--seed 0` before fitting and written to
`summary.json`. Report the **held-out** numbers as the headline, and leave-one-out as secondary.
To use the new calibration in your other scripts, copy
`calib_session_analysis/camera_calibration_s3.json` over `camera_calibration.json`. It has the same keys.

**D. Drift check at the start and end of every recording session:**
```
python3 calib_drift_check.py calib/calib_session_reference_frame.png --calib calib/calib_session_analysis/camera_calibration_s3.json
```
If it says MOVED, recalibrate before using that session's data.

**E. Parallax (known heights).**
```
python3 calib_collect.py parallax --out calib/parallax_session.json
```
- Pick at least 3 table spots spread over the workspace (near, middle, far from the camera).
- At each spot, first touch the table and record (`r`). Then raise the tip **straight up**,
  changing Z only, to e.g. 50, 100, 150, 200, 250 mm, recording at each height. Cover the
  heights where elbows, wrists and hands actually are during reaches.
- Press `n` before moving to the next spot.

Then:
```
python3 calib_parallax.py calib/parallax_session.json --calib calib/calib_session_analysis/camera_calibration_s3.json
```

**F. Perception recordings (robot parked).**
```
python3 percep_record.py --out logs/session01 --duration 300
```
- Do normal reaches with the arm you'll study (the right arm unless you choose otherwise).
- Include at least 3 **static holds** of 5–10 s with the arm still: press `s` to start and `s`
  to stop. These measure keypoint jitter.
- Do a few deliberate **occlusions** (`o` to start and stop), and press `m` at any cue you want
  marked.
- Pose smoothing is OFF on purpose, so the jitter and latency numbers are honest.

**G. Manual annotation (15 frames from each E1-E4 session, about 130 frames in total):**
```
S="logs/E1_s01 logs/E2_s01 logs/E3_s01 logs/E4_s01 logs/E1_s02 logs/E2_s02 logs/E3_s02 logs/E4_s02"
python3 percep_annotate.py annotate $S        # q saves and quits; run it again to continue
python3 percep_annotate.py evaluate $S
```
Frames are sampled evenly over each recording with a fixed seed (pre-start frames left out),
and the sample is saved before you start, in `logs/keypoint_eval/`. On the reaching arm click:
shoulder (centre of the joint), elbow (centre of the joint), wrist (centre, where it bends),
hand (base knuckle of the middle finger) and index fingertip. A zoom box follows the mouse.
Press `n` if a point isn't visible, `s` to skip a blurry frame. About 10% of frames are shown
twice to measure your own click consistency. MediaPipe's points are never shown while you click.

**H. Statistics:**
```
python3 percep_analyze.py logs/session01 [logs/session02 ...] --side R --latency logs/latency01
```

### What these give the paper
- **Calibration-error distribution:** held-out mean/median/max, LOO, the ECDF figure, and the
  number and spread of fiducials.
- **Height/parallax sensitivity:** error-vs-height table and figure, plus the height above which
  planar projection error exceeds the calibration error. This justifies treating elevated arm
  points as image-space only.
- **Manually annotated subset:** frame count, per-keypoint pixel error, PCK@10 px, and
  missed-when-visible rate.
- **Visibility/missingness:** missing fraction per keypoint (overall and during occlusion),
  detection-failure fraction, dropped frames, fps.
- **Latency:** camera latency distribution, detection time, and their sum as an end-to-end
  estimate (median, p95).

All tools were tested on simulated data (a synthetic camera with known geometry and a
synthetic video of a person). Real values come only from your recordings.

## 2. Recording reaches (`data_*`)

The robot stays **parked** for all of these; the tools only read its state. The targets are
taped calibration dots (default #1, #4, #9, #12), so each target is known in pixels and in
robot millimetres. Run from `reliability_hmp`, with the xArm driver running and the workspace sourced
(`source ~/ros2_ws/install/setup.bash`) so the robot's joint states are logged. The recorder checks this at the start: it prints "robot logging OK" or a WARNING listing the topics it can see, and the banner shows "ROBOT: NO DATA" if nothing arrives.

**Before and after every session:** `python3 calib_drift_check.py calib/now_E5_median.png --camera 2 --dots calib/calib_cam3d.json` must say OK. `--dots` decides on the post-it dots themselves; the whole-scene number is printed for information only, because the parked arm in a slightly different pose can make it look as if the camera moved (this happened on 2026-10-29).

| Set | Command | What you do |
|---|---|---|
| E1 | `python3 data_record_reaches.py --mode E1 --out logs/E1_s01` | Touch the dot shown ("GO TO 9") at a comfortable speed, hold until the next cue |
| E2 | `python3 data_record_reaches.py --mode E2 --out logs/E2_s01` | Keep moving: the next dot appears the moment you arrive. Follow the speed/path hint at the bottom |
| E3 | `python3 data_record_reaches.py --mode E3 --out logs/E3_s01` | Two dots light up ("4 OR 12 ?"). Start moving toward both; the real one is revealed once you are moving |
| E4 | `python3 data_record_reaches.py --mode E4 --out logs/E4_s01` | Go to the dot shown; on about half the reaches the goal changes just after you start moving. Follow the new one |
| E5 | `python3 data_record_reaches.py --mode E5 --out logs/E5_s01 --calib-session calib/calib_cam3c.json` | Hold a sheet of paper in your left hand. "GO TO 4 - COVER": cover your right hand with the paper on the way and uncover it at the dot. "GO TO 4 - HEAD": hold the paper flat above your head like a roof on the way (you can still see the table), lower it at the dot. Arrival is automatic, so HOLD can appear while the paper is still up: put the paper down as soon as HOLD shows. Before reach 21 the screen asks you to dim the room lights (press p when done) and before reach 31 to turn them back on |

- Each session stops after 40 valid reaches (`--reaches`), about 2–4 minutes.
- Start: the screen says "TOUCH 1 TO START". Touch it with your index fingertip.
- Arrival is detected from the fingertip. If a touch isn't picked up, press SPACE.
- Press `x` if a reach went wrong (it stays in the data, flagged invalid), `o` to mark an
  occlusion, `p` to pause, `q` to stop. A new session needs a new `--out` folder (`_s02`, ...).
- Dry run without the camera: add `--sim`.

**Summary (counts, durations, missing keypoints, timing, E4 switch onsets):**
```
python3 data_summary.py logs/E1_s01 logs/E2_s01 logs/E3_s01 logs/E4_s01
```

## 3. Forecasting (`fc_*`, runs on the laptop, no camera or arm needed)

**1. Prepare the tracks and freeze the split** (once, after recording):
```
python3 data_prepare.py logs/E1_s01 logs/E2_s01 logs/E3_s01 logs/E4_s01 logs/E1_s02 logs/E2_s02 logs/E3_s02 logs/E4_s02
```
Resamples every session to 16 Hz (0.0625 s steps), normalises pixels by the image size, and
writes `logs/prepared/` with one `.npz` per session, `split_manifest.json` and
`leakage_audit.csv`. Split: round 1 = train; each round 2 session is cut by reach into
thirds = val, cal, test. A window is used only if it lies inside one block, so the audit
must say PASS. Commit `logs/prepared/` so the split stays frozen.

**2. Baselines on the validation set** (current pose and constant velocity):
```
python3 fc_baselines.py
```
ADE/FDE in pixels at 0.25, 0.5, 1.0 and 1.5 s, saved in `logs/forecast_results/`. The test
set is not used.

**3. Deterministic GRU** (needs `pip install torch`; about 5 min on a laptop CPU):
```
python3 fc_gru.py            # small grid search, chosen on val; --quick for one config
```
Saves the learning curves, the chosen model (`gru_best.pt`), val ADE/FDE (`gru_val.csv`) and
the one-window inference time in `logs/forecast_results/gru/`. The test set is not used.

**4. Pre-trained STS-GCN, fine-tuned (ManiCast recipe)** (needs the ManiCast repository, about 2 GB):
```
git clone https://github.com/portal-cornell/manicast ~/manicast
python3 fc_stsgcn.py --manicast-dir ~/manicast      # 5 runs, roughly 45-75 min; --quick for 2 runs
```
Starts from ManiCast's released STS-GCN weights (pre-trained on AMASS), fine-tunes on round 1
with their recipe (half the updates on transition windows, wrists weighted 5x), tunes the
learning rate on val, and also trains the same network from scratch for comparison. Scored on
the right elbow and wrist on the same validation windows as the GRU. Saves to
`logs/forecast_results/stsgcn/`. Nothing from ManiCast is copied into this repository.

## 4–6. Reliability, planning and live testing

These steps run after forecasting. Each script's opening comment explains its inputs and options.

- **Reliability:** `rel_features.py` builds one row per time step from the frozen multimodal GRU;
  `rel_train.py` fits the estimators on val (5-fold by blocks of reaches), calibrates on cal, and
  picks τ as the lowest score with at most 10% false trust (`FTR_BUDGET`).
- **Planning:** `plan_replay.py` replays the recorded reaches against a simulated xArm7
  (`plan_robot_model.py`) and chooses each planner's settings on val; `plan_tradeoff.py` sweeps
  their caution.
- **Live testing:** follow `H3_LIVE_PROTOCOL.md`. Run `live_selftest.py` and `live_mockarm_test.py`
  before any session with the arm, `live_freeze.py` before the planner comparison, then
  `data_record_reaches.py --live METHOD` for each run and `live_analyze.py` for the results.

## Paper figures

See `paper_figs/README.md`.
