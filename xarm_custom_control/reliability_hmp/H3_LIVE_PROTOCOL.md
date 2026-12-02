# H3 live trials: session protocol

Everything is recorded with the xArm7 actually running pick-and-place (dot 6 to dot 8) while the
participant reaches. Nothing is recorded with the arm parked.

| Phase | Who | What | Time |
|---|---|---|---|
| 0. Setup and checks | Qays | calibration, self-tests, dry runs, slow runs | about 1.5 h |
| A. Training data | Qays (P01) | E1–E4 with the reactive planner running the arm | about 30 min of reaching |
| B. Train and freeze | code | retrain everything on Phase A only, then freeze | a few hours of computer time |
| C. Planner comparison | P01 (sessions A and B), P02, P03 | P01: all 10 planners on E4, twice; P02 and P03: GRU and v2 on E4 | about 40 min per P01 session, about 30 min for P02 and P03 |

Only P01 is in Phases A and B. All training and freezing was finished before Phase C began. P02 and
P03 never appear in the training data, so their Phase C results test the method on new people.

## Safety rules for every session with the arm moving

- Someone other than the participant holds the E-stop for the whole session and watches the arm.
- The xArm ROS driver is NOT running (the SDK script controls the arm). Close UFactory Studio's
  control page too.
- Built into `live_run.py` (all planners): the arm stops if no arm keypoint is seen for 0.25 s, if the
  camera stalls for 0.3 s, if the real arm comes within 20 mm of a keypoint, on any controller error,
  or when `h` is pressed; it waits 3 clear steps before moving again. Speed is capped at 150 mm/s in
  software and in the controller (reduced mode), and collision detection is on.
- First time with a new setup: a run with nobody at the table, then a run at one third of the speed
  (`--speed-scale 0.33`, 50 mm/s) with the participant, before any full-speed run.
- The participant can stop at any time by pulling their arm back, and by saying so.
- The 20 mm stop checks the elbow, wrist and hand keypoints only, not the whole forearm. A forearm
  resting under the pick or place position is not covered, and the controller's collision detection
  is the last line of defence there. Keep the forearm off the robot's path, and fix this check before
  further sessions.

## 0. Setup (once, and again if the camera or table moves)

Work in a separate folder so the original (parked-arm) results are never overwritten:

```bash
cd ~/ros2_ws/src/xarm_custom_control/xarm_custom_control/reliability_hmp
mkdir -p h3/calib h3/logs && cd h3
```

All commands below are run in `reliability_hmp/h3`, as `python3 ../script.py`.

1. Calibrate the camera to the table. Touch the dots **in order 1 to 12**, so that each id matches
   the dot number (6 = pick, 8 = place):
   ```bash
   python3 ../calib_collect.py calib --out calib/calib_live.json
   python3 ../calib_analyze.py calib/calib_live.json --holdout 4
   ```
2. Check the code on this laptop (nothing moves). From `reliability_hmp` (it uses the original data):
   ```bash
   cd .. && python3 live_selftest.py --manicast-dir ~/manicast && python3 live_mockarm_test.py && cd h3
   ```
   Both must print PASS. The self-test also prints the compute time per step; it must stay well under 62.5 ms.
3. Dry run with the camera, robot not connected (`--robot dry` is the default):
   ```bash
   python3 ../data_record_reaches.py --mode E2 --out logs/dry_01 --reaches 10 --live reactive \
       --calib-session calib/calib_live.json
   ```
   The banner shows `ROBOT reactive 1.00` while moving and the stop reason in brackets.
4. Real arm, nobody reaching. The arm only moves while it can see a person's arm, so sit back with your
   forearm visible to the camera and do not reach (use `x` to skip reaches):
   ```bash
   python3 ../data_record_reaches.py --mode E2 --out logs/empty_01 --reaches 5 --live reactive \
       --robot xarm --speed-scale 0.33 --calib-session calib/calib_live.json
   ```
   It asks before moving to the start pose (150 mm above dot 6). Watch one full loop.
5. Real arm, participant, slow: the same with `--out logs/slow_01 --reaches 20`.

## A. Training data (P01, reactive planner, full speed)

Drift check at the start and end of each sitting:
`python3 ../calib_drift_check.py calib/calib_live_reference_frame.png --dots calib/calib_live.json`

Common options: `--live reactive --robot xarm --calib-session calib/calib_live.json --participant P01`

| Session | Extra options |
|---|---|
| `logs/A_P01_E1_s01` | `--mode E1` |
| `logs/A_P01_E2_s01` | `--mode E2` |
| `logs/A_P01_E3_s01` | `--mode E3` |
| `logs/A_P01_E4_s01` | `--mode E4` |
| `logs/A_P01_E1_s02` ... `E4_s02` | same as round 1 |

40 reaches each (the default). Round 1 (`_s01`) is training; round 2 is split in halves into
validation and calibration.

E5 (covering the hand with paper, dimming the lights) was dropped on 2026-11-12: it was hard to run
and not a realistic workspace condition. Degraded views are studied instead where they happen on their
own, e.g. when the robot arm passes between the camera and the hand (`rel_train.py` reports
"clear view" vs "partly hidden" moments). A stray attempt is kept as `logs/X_A_P01_E5_s01_nopaper`;
names starting with `X_` are never used.

Before every session: charger plugged in, `powerprofilesctl set performance`, RViz and the ROS
driver closed (the camera should run at about 14 frames per second). If the drift check says MOVED
by a small, uniform shift, `python3 ../calib_reregister.py calib/calib_live.json` fixes the calibration
without touching the dots again (it refuses if the dots did not all move together).

## B. Train and freeze (in `reliability_hmp/h3`)

```bash
python3 ../data_prepare.py logs/A_P01_E[1-4]_s0[12] --causal --split live
python3 ../fc_baselines.py
python3 ../fc_gru.py
python3 ../fc_mgru.py
python3 ../fc_stsgcn.py --manicast-dir ~/manicast
python3 ../rel_train.py
python3 ../plan_replay.py --manicast-dir ~/manicast --calib calib/calib_live.json
python3 ../live_selftest.py --manicast-dir ~/manicast --session logs/A_P01_E4_s02 --calib calib/calib_live.json
python3 ../live_freeze.py
```

`--causal` makes training use exactly what the robot sees live (a step only uses frames already
seen). The self-test must pass before freezing. After `live_freeze.py`, nothing in `logs/prepared`,
`logs/forecast_results`, `logs/reliability` or `logs/replay` may change.

## C. Planner comparison (P01, P02, P03)

Each run: one planner on E4, 40 valid reaches. Common options:
`--mode E4 --robot xarm --calib-session calib/<calib> --participant P0x --live <planner>`, out
`logs/C_P0x_<planner>_E4` (P01's second session adds `_B`).

What was run (in this order; the order was counterbalanced between P01's two sessions):

| Who | Date | Calibration | Planner order |
|---|---|---|---|
| P01, session A | 2026-11-16 | `calib_live2` | reactive, cv, full2, gru, full_nofb, mgru, full, sts, gate, uncert |
| P01, session B (about 15 min later, `participant` P01-B) | 2026-11-16 | `calib_live2` | cv, gru, reactive, mgru, full2, sts, full_nofb, uncert, full, gate |
| P02 | 2026-11-20 | `calib_live3` | gru, full2 |
| P03 | 2026-11-23 | `calib_live4` | full2, gru |

The camera was re-registered for each new day (`calib_live3`: `calib_from_clicks.py`, 2.12 mm held-out
error; `calib_live4`: `calib_reregister.py`, 2.12 mm). There was a short break every three runs. The
participant was not told which planner was running. P02 and P03 first did slow practice reaches
(`--speed-scale 0.33 --live reactive --out logs/practice_P0x`); practice runs are not analysed.

Runs that did not finish are kept with an `X_` prefix and not analysed, all from P02: the first GRU run (stopped
partway; the GRU run was repeated from the start), a reactive run that ended when the laptop crashed
after 17 valid reaches and was not repeated, and a v2 attempt quit after 13 s with no reaches.

E5 (degraded view) was dropped, so no E5 runs were made.

Notes for future sessions:
- P01 read the cues from the screen. For P02 and P03 the cues were read aloud, which delayed each
  reach, so many reaches with a mid-reach switch timed out (6 s) and were cued again: 69–101 cues per
  run instead of about 50. A screen the participant can see avoids this.
- After a timeout the recorder still treats the old start dot as the hand's position, so a cue for the
  dot the hand already rests on counts after 0.2 s. A one-frame tracking loss also restarts the 0.2 s
  arrival timer. Both should be fixed in `data_record_reaches.py` before new sessions.

## Results

```bash
python3 ../live_analyze.py logs/C_P0*_* --out logs/live_results
```

The paper's numbers (Table II and Fig. 3) are in `logs/live_results_corrected`, with the participants
numbered in the order of their live runs.

Near-misses use the real arm pose (logged joint angles) and where the person actually was at each
step, not the delayed data the planner had. Forecast and reliability accuracy on Phase C can be
recomputed offline from the recorded frames with the frozen models
(`python3 ../data_prepare.py logs/C_* --causal --split live --out logs/prepared_c`).
