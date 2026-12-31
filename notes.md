# notes

things measured and decided that the code no longer shows. numbers are from the rtx 5060 laptop gpu under wsl.

## numpy, cupy and triton (2026-12-07)

beamforming one plane, 10,626 points, plugged in, all in one run:

| | ms |
|---|---|
| numpy | 2,528 |
| cupy, `np` swapped for `cp` | 1,798 |
| cupy, vectorized | 72.6 |
| triton, simple | 1.17 |
| triton, fast | 0.84 |

the other stages and runs are in sweeps/speed.csv, copied from the chat logs. compare within a run: the cpu was up to
3 times slower in some. scaled to 25 planes the numpy pipeline is about 66 s per frame from this run, 194 s from the
slowest one. the script is bench_gpu.py at commit 4c87572, with the numpy and cupy versions.

sweeps/timeline.csv is the whole pipeline's ms per frame after each change, from the first cpu version to now. each is
one run as logged at the time. for numbers to quote use the next section.

## every committed version, timed again (2026-12-30)

question: the timeline's numbers are single runs, and 4.27 ms didn't come back. which ones hold?

answer: all within 5% except "threshold every 4th frame" (3.81 then, 4.13 now) and "detector tuned" (4.27 then, 4.49
now). 4.27 was one of the two fastest of nine passes that day: the others were 4.30 to 5.57, all nine average 4.64.

10 passes of 5 s each, one per round, every other round in reverse order. acquisition 0 on a loop, plugged in, windows
on its balanced plan, omen mode not noted. ms per frame:

| commit | version | mean | passes | p95 | p99 | first logged |
|---|---|---|---|---|---|---|
| 4c87572 | fixed-size fft for the threshold | 22.67 | 22.08 to 23.17 | 27.17 | 29.11 | 23.80 |
| 87ded4b | polynomial sin and cos | 14.40 | 14.10 to 14.77 | 18.11 | 19.44 | 13.76 |
| 87ded4b | 13 slices | 9.77 | 9.51 to 10.25 | 13.65 | 14.95 | 9.49 |
| 87ded4b | detection in triton | 9.17 | 8.99 to 9.54 | 11.62 | 12.62 | 9.11 |
| ab42410 | end of the first round | 7.16 | 6.93 to 7.72 | 8.69 | 9.54 | 6.89 |
| 73da188 | one cpu thread, matrix from 1 in 16 points | 6.22 | 5.90 to 6.43 | 7.39 | 8.08 | 6.09 |
| 73da188 | step_ahead | 5.48 | 5.39 to 5.55 | 6.28 | 7.16 | 5.59 |
| 73da188 | new beamforming kernel | 4.39 | 4.32 to 4.50 | 5.46 | 6.23 | 4.40 |
| 73da188 | page-locked memory | 4.27 | 4.23 to 4.31 | 5.08 | 5.82 | 4.10 |
| 73da188 | tracking (on from here) | 4.43 | 4.31 to 4.53 | 5.52 | 6.32 | 4.47 |
| 73da188 | threshold every 4th frame | 4.13 | 4.05 to 4.21 | 5.46 | 6.42 | 3.81 |
| 7e6b48f | adaptive filter, background per depth | 4.41 | 4.32 to 4.54 | 5.81 | 6.74 | 4.32 |
| 29724b8 | detector tuned | 4.49 | 4.38 to 4.56 | 6.04 | 7.08 | 4.27 |
| be338ec | bigger first piece | 4.27 | 4.18 to 4.37 | 5.89 | 6.98 | |

"bigger first piece": `step_ahead` beamforms the next frame in four pieces, and the gpu ran out of work while the cpu
did the svd weights. the first piece is 40% of the rows now, not 25%. same detections in every frame. less idle
time is the smaller part of the gain, the beamforming itself also takes the gpu less time. why isn't known: all three cuts
below come to the same 20 rows of tiles. average and range of six repeats, separate tracker:

| cuts, of 77 rows | ms per frame | beamforming on the gpu | gpu idle |
|---|---|---|---|
| 19 38 57 (before) | 4.16 (4.08 to 4.28) | 2.41 (2.41 to 2.42) | 0.79 (0.67 to 0.96) |
| 20 40 60 | 4.08 (3.94 to 4.42) | 2.32 (2.31 to 2.33) | 0.80 (0.70 to 0.95) |
| 32 48 60 (now) | 3.91 (3.82 to 4.01) | 2.26 (2.25 to 2.27) | 0.71 (0.62 to 0.88) |

gpu timelines in traces/, open them in ui.perfetto.dev: 7 is `step`, 5 `step_ahead` with the old cuts, 6 with the new ones.
seven recordings of each in turn, the median one kept. 3 and 4 are from the morning, when the laptop was slower, so don't
compare those with 5 to 7. recording slows it down, don't take times from them.

one slice, same rounds: numpy 2,729 ms (2,631 to 2,922), cupy with `np` swapped for `cp` 2,083 (1,879 to 2,722), cupy
vectorized 59.4 (58.5 to 61.5), triton simple 1.28 (1.25 to 1.33), triton fast 0.95 (0.92 to 0.96).

at 222.43 frames per second for 60 s, how late the tracks are, five runs each:

| | typical, per run | worst, per run |
|---|---|---|
| detector tuned | 45 to 547 ms | 110 to 1,047 ms, behind at the end of all five |
| bigger first piece | 9, 9, 9, 14, 41 ms | 32 to 86 ms in four, 1,292 in the fifth, which ended 0.7 s behind |

so the average fits in 4.5 ms in 10 of 10 passes, and keeping up for a minute worked in 4 of 5. 30% of single frames
take longer than 4.5 ms.

- the script behind 4.27 again, two passes as then, three times per version, in unleashed mode: detector tuned 4.52
  (4.46 to 4.56), bigger first piece 4.35 (4.29 to 4.45). with the tracker in its own process 4.37 and 4.11. that
  row was 4.13 on 12-28, so the whole run was about 6% quicker then, not just one pass. windows' power plan, see
  "why the same code changes speed".
- the steps that were never committed can't be run again: 33.57, 26.32, 21.09, 20.19, 17.00, 8.28 and 7.77 in the
  timeline. 7.24 is ab42410 with `exact_gram=True`, 7.71 now.
- `python bench_versions.py` does all of this again (took 40 minutes, about 1.5 hours now that it cools
  down before every pass). sweeps/rerun.csv, sweeps/rerun_paced.csv, and
  every frame's time in sweeps/rerun_frames.npz.

### the tracker in its own process, and the laptop back to its old speed (2026-12-30, 12:20)

`TrackerProcess` in tracker.py. same tracks as `Tracker`, handing it a frame takes 0.03 ms. each call gives back the
bubbles tracked in the frame before (id, detections so far, position, velocity), so it works live. page-locked, acquisition 0, 4
passes of 4 s each in alternating order (`python check_pipeline.py live`, every run of it is in sweeps/live.csv):

| | ms per frame | passes | p95 | p99 |
|---|---|---|---|---|
| even pieces, tracker in the loop | 4.26 | 4.15 to 4.35 | 5.4 | 6.5 |
| bigger first piece, tracker in the loop | 4.04 | 3.95 to 4.07 | 5.3 | 6.2 |
| even pieces, tracker in its own process | 4.13 | 4.07 to 4.18 | 5.3 | 5.8 |
| **bigger first piece, tracker in its own process** | **3.87** | 3.83 to 3.92 | 5.0 | 5.8 |

three more runs that hour: 3.95, 3.96 and 3.99 in the loop, 3.79, 3.83 and 3.77 in its own process.

at 222.43 per second, ms from a frame to its tracks, five runs of 60 s each in alternating order (`live 5`, sweeps/live_paced.csv):

| | mean | runs | median | p95 | p99 | worst, per run |
|---|---|---|---|---|---|---|
| tracker in the loop | 29.9 | 8.8 to 96.0 | 8.3 | 251 | 376 | 30 to 445 |
| **tracker in its own process** | **9.1** | 8.4 to 10.9 | 8.4 | 10.1 | 23.3 | 18 to 111 |

both were on time again at the end of all five. the hiccups are what the separate process makes shorter.

- the first and third row are 12-28's 4.27 and 4.13 again. it's the laptop, not the new test: `bench_versions.py`'s own
  passes gave 4.29 (detector tuned) and 4.10 (bigger first piece) right after, 4.49 and 4.27 in the morning. no restart in
  between, same power plan (balanced, which lets the speed drift), see "why the same code changes speed".

### detector in float32, re and im in one read (2026-12-30, 14:12)

two small changes to the kernels. 8 passes of 3 s per version in alternating order, page-locked, acquisition 0
(sweeps/dec28_to_now.csv has p95, p99, best and worst too):

| | tracker in the loop | tracker in its own process |
|---|---|---|
| 12-28 (29724b8) | 4.45 | 4.32 |
| bigger first piece | 4.18 | 3.99 |
| detector in float32 | 4.00 | 3.85 |
| **re and im in one read** | **3.81** | **3.66** |

`check_pipeline.py live` right after: 3.87 and 3.67. on the balanced plan, in a slow spell: 12-28's version gave 4.27 and 4.13 then.

- detections on the 40 scored acquisitions: the same in 9,595 of 9,600 frames, about one bubble different in the other five.
  not scored again.
- limits of the gpu, measured, in sweeps/roofline_ceilings.csv. sweeps/roofline.csv has every kernel from before these two
  changes: beamforming is limited by arithmetic (25% of peak), the svd filter by memory (98%), the detector was by
  float64. its bytes are what a kernel touches, not measured traffic.
- tried, no gain: other tile shapes, beamforming on a second stream. the gpu's own sin and cos: 1 to 2% off the kernel, but moved 9% of positions by over 1 um.

### why the same code changes speed (2026-12-30, 14:59, corrected 22:10)

question: 12-28's version gives 4.27 one time and 4.45 to 4.52 another. why?

answer: windows' power plan. on "balanced" it drifts from session to session, on "high performance" it's quicker and stays put.
12-28's version, cooled, short passes taking turns between the plans (1.5 s each, 3 s in the first row), ms per frame
(sweeps/power_plan.csv has every pass):

| | balanced, in the loop | high performance, in the loop | balanced, own process | high performance, own process |
|---|---|---|---|---|
| 21:05 | 4.36 | 4.20 | 4.27 | 4.17 |
| 21:21 | 4.34 | 4.12 | 4.27 | 4.12 |
| 21:44 | 4.29 | 4.05 | 4.19 | 4.07 |
| 21:59 | 4.40 | 4.14 | 4.25 | 4.11 |

- two more sessions on high performance only: 4.18 and 4.15 in the loop, 4.13 and 4.09 in its own process.
- every session today: balanced 4.09 to 4.52 in the loop, high performance 4.05 to 4.20.
- what makes balanced quick one time and slow another isn't known. two passes 90 s apart gave 4.41 and 4.16 with nothing changed.
- the plan isn't in windows' list on this laptop, but `powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c` works from
  powershell, 381b4222-f694-41f0-9685-ff5bb260df2e is balanced again. omen's unleashed mode is something else, both were on.
- the difference between the plans: the cpu's lowest speed is 5% on balanced, 100% on high performance. the eigenvector step on
  the cpu takes the same time on both, so the time probably goes between launches. not measured.
- not it: which cpu core python runs on, 2.5 or 4 s passes, restarting.

what it goes with, on balanced:

- 17 passes of 12-28's version, 4.26 to 4.53 ms. correlation of ms per frame with the eigenvector step's time 0.89, gpu temperature
  0.31, beamforming on its own -0.18, the cpu clock windows reports -0.05. so the cpu's side, not the gpu's.
- d4bfb0f in the same run: 3.34 to 3.51 ms, correlation with the eigenvector step 0.13.
- a busy gpu slows the cpu: the eigenvector step takes 402 us alone, 498 with the gpu busy, 416 with four other cores busy.
- 12-28's version next to other work: 4.34 ms alone, 4.32 with one busy core, 4.37 with two, 4.74 with four, 5.15 with eight.

this first said "mostly heat", from this test on balanced:

| laptop | ms per frame |
|---|---|
| rested | 4.09, 4.13 |
| right after 3 minutes of load (gpu 67 C) | 4.29, 4.28 |
| 30 s later | 4.17 |
| 75 s after that | 4.27 |

- heat costs less than that: right after 10 minutes at the scanner's rate, d4bfb0f was 5% slower, 2% quicker and 3% slower than rested.
- the gpu's clock hardly moves (2,550 MHz).

`check_pipeline.py live` and `bench_versions.py` now let the gpu cool to 40 C (10 to 30 s) before every pass. three sessions
in half an hour, ms per frame:

| | session 1 | session 2 | `live` |
|---|---|---|---|
| 12-28 (29724b8), tracker in the loop | 4.14 | 4.15 | |
| 12-28, tracker in its own process | 4.06 | 4.09 | |
| 9abea27, tracker in the loop | 3.68 | 3.61 | 3.62 |
| **9abea27, tracker in its own process** | **3.48** | **3.45** | **3.48** |

only compare numbers from the same session, or on the same plan.

### every step since 12-28, on high performance (2026-12-30, 21:24)

`python bench_versions.py recent`: 6 passes of 4 s per row in alternating order, cooled before each, page-locked, acquisition 0.
ms per frame, best and worst are single frames (sweeps/dec28_to_now.csv, which also has the same table on balanced from 19:46):

| tracker in the loop | mean | passes | p95 | p99 | best | worst |
|---|---|---|---|---|---|---|
| 12-28 (29724b8) | 4.15 | 4.07 to 4.19 | 5.2 | 5.9 | 2.2 | 7.7 |
| bigger first piece (be338ec) | 3.96 | 3.92 to 3.99 | 5.1 | 6.0 | 2.3 | 9.1 |
| detector in float32, re and im in one read (9abea27) | 3.61 | 3.57 to 3.66 | 4.7 | 5.6 | 1.9 | 9.8 |
| arrays wrapped once, 4 x 8 tiles, two pieces (d4bfb0f) | 3.30 | 3.20 to 3.47 | 4.6 | 5.7 | 2.2 | 8.9 |
| the same, 16-bit frames | 3.24 | 3.16 to 3.29 | 4.4 | 5.4 | 2.1 | 8.2 |

| tracker in its own process | mean | passes | p95 | p99 | best | worst |
|---|---|---|---|---|---|---|
| 12-28 (29724b8) | 4.11 | 4.08 to 4.13 | 5.3 | 6.0 | 0.7 | 12.1 |
| bigger first piece (be338ec) | 3.87 | 3.86 to 3.90 | 4.9 | 5.7 | 1.5 | 9.6 |
| detector in float32, re and im in one read (9abea27) | 3.56 | 3.46 to 3.65 | 4.7 | 5.9 | 1.6 | 26.3 |
| **arrays wrapped once, 4 x 8 tiles, two pieces (d4bfb0f)** | **3.10** | 3.05 to 3.13 | 4.2 | 4.9 | 1.1 | 14.1 |
| the same, 16-bit frames | 3.02 | 2.96 to 3.07 | 4.2 | 5.0 | 1.2 | 11.6 |

- d4bfb0f gives the detections of 9abea27 in 9,600 of 9,600 frames on the 40 scored acquisitions, `step_ahead` and 16-bit
  frames included.
- a frame has ~1,050 peaks before the threshold, not ~650. 9% of frames had more than 1,536, so the box list holds 2,048.

ten minutes at 222.43 per second (`python check_pipeline.py long`, sweeps/live_long.csv), d4bfb0f, tracker in its own process,
ms from a frame to its tracks:

| | mean | median | p95 | p99 | best | worst | frames over 20 ms |
|---|---|---|---|---|---|---|---|
| **high performance** | **7.7** | 7.6 | 8.7 | 9.5 | 6.7 | 30.5 | 4 of 133,458 |
| balanced | 8.1 | 7.8 | 9.5 | 10.8 | 6.7 | 74.0 | 290 of 133,452 |
| balanced, again | 25.3 | 8.0 | 10.3 | 895.5 | 6.7 | 1,530.8 | 2,936 of 133,457 |

- the first and last minute on high performance are the same, 7.7. the gpu went from 39 to 61 C.
- the first balanced run is in sweeps/live_long_balanced.csv, the second one's log wasn't kept.
- someone was using the laptop at the end of the first balanced run. the second stalled for 1.5 s right at the start and caught
  up in about 15 s, why isn't known. one run on high performance doesn't show that it can't happen there.

### accuracy of every version, scored again (2026-12-30)

question: do the scores come back too?

answer: yes, exactly. 15 setups on up to 40 acquisitions, everything run twice: the detections are identical both times in
every frame. every score logged with `max_cost=10.0` comes back to the last digit, tracks included, except 25 slices (855
tracks, was 854). "bigger first piece" gives the detections of "detector tuned" in 9,600 of 9,600 frames.

- the rows of tables 2 and 3 below that were only logged with `max_cost=10` move by up to 1.0 point in table 2 and 2.6 in
  table 3 with 10.0. the order stays the same.
- `python bench_accuracy.py`, results in sweeps/rerun_accuracy.csv. took 24 minutes with the versions split over three
  processes. one of them stopped because the gpu couldn't be used for a moment (wsl), and was started again.

## the reduced pipeline (shelved 2026-12-07)

question: the default pipeline runs at 7-8 ms per frame on the rtx 5060 laptop gpu. the frame rate needs 4.5 ms.
what does it cost to get there by doing less work?

answer: it's reachable, but only by finding about a third of their tracks instead of 62%. decided not to:
4.5 ms on this laptop isn't the goal, 4.5 ms on some gpu is. the default stays as it is and the rest is left to a
faster card. the options are still there as `Pipeline` parameters, nothing was removed from the pipeline.

"their tracks" everywhere below = their svd, detector and tracker run on mach's beamformed volumes. it's their
result, not physical truth. a match = a track point within 0.75 mm in x and z, about 2 mm in y, and 3 frames.

### the ways to do less

| reduction | `Pipeline(...)` |
|---|---|
| fewer y planes | `planes=list(range(0, 25, 2))` (13, now the default), `planes=list(range(0, 25, 3))` (9), `planes=None` (all 25) |
| every 2nd / 3rd element along x | `elem_step=2`, `elem_step=3` |
| 2 of the 4 angles | `angles=[1, 2]` or `angles=[0, 3]` |
| 0.6 mm grid instead of 0.4 | `step=3` |

### 1. each one alone

six acquisitions (0, 40, 80, 120, 160, 200), compared with the pipeline as it was then (25 planes), not with theirs.
the control row is the same pipeline on the neighbouring set of pixels: two equally good runs only agree 84%, so
that's the ceiling. timings are from before the later speedups, only compare them with each other.

| variant | points | ms/frame | tracks | finds the 25-plane pipeline's track points | its points agree with it |
|---|---|---|---|---|---|
| 25 planes, nothing reduced | 265,650 | 17.6 | 1,245 | | |
| other set of pixels (control) | 263,725 | 17.1 | 1,260 | 84% | 83% |
| 13 y planes | 138,138 | 12.3 | 1,037 | 82% | 90% |
| 9 y planes | 95,634 | 10.1 | 844 | 70% | 91% |
| every 2nd element | 265,650 | 12.9 | 1,035 | 73% | 85% |
| every 3rd element | 265,650 | 11.3 | 747 | 59% | 88% |
| 2 angles (0 and 3) | 265,650 | 14.3 | 1,018 | 56% | 70% |
| 2 angles (1 and 2) | 265,650 | 14.4 | 1,071 | 64% | 73% |
| 0.6 mm grid | 119,600 | 11.6 | 886 | 66% | 89% |

13 planes is the only one that scores about as well as the control, so it became the default. against their
tracks it finds 62% where 25 planes finds 64% (four acquisitions).

### 2. stacked on the default, until it's under 4.5 ms

four acquisitions (0, 80, 120, 200), against their tracks. ms/frame is raw frame in to positions out.

| | ms/frame | fps | tracks | finds their track points | its points near theirs |
|---|---|---|---|---|---|
| 13 planes, exact svd-matrix update | 8.05 | 124 | 728 | 62% | 75% |
| + quick svd-matrix update (now the default) | 7.07 | 142 | 729 | 62% | 75% |
| + every 2nd element | 6.07 | 165 | 583 | 53% | 80% |
| + 0.6 mm grid | 5.48 | 183 | 480 | 44% | 82% |
| + every 2nd element + 0.6 mm grid | 4.67 | 214 | 348 | 36% | 87% |
| + every 2nd element + 0.6 mm grid + 9 planes | 4.35 | 230 | 285 | 31% | 88% |
| + all of the above + 2 angles (1 and 2) | 4.05 | 247 | 228 | 22% | 86% |
| their pipeline (batch, not real time) | | | 896 | | |

the element, grid and plane rows ran with `exact_gram=True`, the last row with the quick update. measured before
detection was sped up by about 0.6 ms.

### 3. "more often right" isn't an advantage

the reduced rows have a higher share of points near theirs (87% against 75%). that's from only picking up the
strongest bubbles, not from being more accurate: the default gets the same share by keeping only its longer
tracks, which costs no compute, and still finds more. same four acquisitions, reduced = every 2nd element +
0.6 mm grid (4.67 ms):

| pipeline | minimum track length | finds their track points | its points near theirs | matched points | unmatched points |
|---|---|---|---|---|---|
| default | 5 frames | 62% | 75% | 5,430 | 1,842 |
| default | 7 | 52% | 82% | 4,536 | 1,007 |
| **default** | **10** | **42%** | **88%** | **3,654** | **491** |
| default | 14 | 32% | 93% | 2,784 | 225 |
| **reduced** | **5** | **36%** | **87%** | **2,662** | **383** |
| reduced | 7 | 26% | 93% | 1,994 | 145 |

at the same 87-88%, the default finds 42% against 36%. at 93% it's 32% against 26%. so the reductions buy
speed and nothing else.

### caveats

- tables 2 and 3 are on the acquisitions the settings were chosen on. on ones they weren't chosen on the default
  finds 54% (heldout.py's six) and 61% (thirty more), see the next section. the reduced variants were never
  run on any of those.
- every track count in the tables above used their tracker with `max_cost=10` (an int) where their own command
  line uses `10.0`. their cost table is made from that number, so an int rounds every cost down. the scripts pass
  `10.0` now. rerun on 2026-12-14: their side gains about 3% of tracks and the percentages barely move.

  | | with `10` | with `10.0` |
  |---|---|---|
  | their tracks, ten acquisitions | 2,469 | 2,539 |
  | default on the four (table 2, row 2): tracks, finds, near | 729, 62%, 75% | 741, 62%, 75% |
  | 25 planes on the four: tracks, finds, near | 850, 64%, 71% | 854, 63%, 72% |
  | default on heldout.py's six: tracks, finds, near | 849, 55%, 73% | 850, 54%, 72% |

  the other rows of tables 1 to 3 weren't rerun.
- about 5 of the default's 8 ms is gpu-bound (beamforming, svd-matrix update, image filter). the rest is per-call
  overhead a faster card won't shrink. a card 3 to 4 times faster lands around 4.2-4.5 ms. that's a projection,
  not a measurement.

### to run it again

the scripts are gone (reductions.py is in git history, the one for tables 2 and 3 was never committed). both
were short: for each acquisition, `their_tracks(...)` from vs_reference.py, then for each row
`p = Pipeline(**kw)`, `p.step(raw[k])` for every frame with the gpu synchronised either side for the timing,
their tracker on the detections from frame 40 on, and `near(theirs, ours)` / `near(ours, theirs)` weighted by
track points. ms/frame was the mean over frames 130+, best of the four acquisitions. table 3 is the same,
keeping only tracks of at least that many frames.

the defaults have changed since. for the tracks in these tables every row also needs `floor=None, depth_mm=None,
knee_scale=1, knee_every=1, gram_step=1, linear=True`. the ms per frame can't be had back.

## the filter's window and components, chosen again on new acquisitions (2026-12-14)

question: n=64 and c=13 were picked while looking at six acquisitions. are they right, or right for those six?

answer: they stay. nothing beats them by more than two equally good runs differ, and the one setting that looked
better on the acquisitions it was picked on lost most of that on ones it wasn't.

how: 30 acquisitions nobody had looked at, drawn at random. 20 to choose on (the pool), 10 locked away and
scored once at the end. the score is the share of their track points found once our own tracks are cut by minimum
length until 80% of our points are near theirs, so settings that find more by being less careful don't win.
frames 96+ for every setting, where the longest window is full.

### 1. the grid, on the pool

rows are the window, columns are components removed as a share of it (c = that number at 64 frames).

| window | 8 | 10 | 13 | 16 | 19 | 22 |
|---|---|---|---|---|---|---|
| 32 frames | 0% | 11% | 33% | 46% | 39% | 35% |
| 48 | 11% | 43% | 52% | 48% | 41% | 35% |
| 64 | 25% | 48% | **52%** | 47% | 42% | 33% |
| 80 | 33% | 52% | 54% | 47% | 39% | 34% |
| 96 | 42% | 57% | 52% | 46% | 41% | 33% |

- removing about 20% of the window is a flat ridge from 48 to 96 frames (52 to 54%). the default sits on it.
- removing too few falls off a cliff (tissue gets through), removing too many slides down slowly.
- the same pipeline on the neighbouring set of pixels scores +0.4 points (95% interval -1.9 to +2.8). differences
  of 2 to 3 points on 20 acquisitions aren't real.

### 2. the two candidates, on the pool and on the locked ten

difference from the default in points, 95% interval from resampling acquisitions.

| | pool, picked without the acquisition being scored | locked, frames 96+ | locked, frames 40+ |
|---|---|---|---|
| best neighbourhood: n=96, c=20 | -0.1 (-2.1 to +1.8) | +0.3 (-2.6 to +4.1) | +0.1 (-2.5 to +3.2) |
| best single cell: n=96, c=15 | +5.3 (+1.6 to +8.6) | +1.9 (-3.0 to +6.1) | -0.9 (-6.3 to +3.7) |

the rule decided beforehand was the best neighbourhood (a cell averaged with the ones next to it), and it said
keep the default. the best single cell sits next to the cliff and takes 96 frames (0.43 s) to fill. a longer
window is also more work per frame, not timed here.

### 3. what the default scores on acquisitions it wasn't chosen on

the default didn't change, so all 30 count. frames 40+, minimum track length 5, as in heldout.py.

| | acquisitions | finds their track points | its points near theirs |
|---|---|---|---|
| all | 30 | 61% | 72% |
| frame-to-frame change under 0.009 | 28 | 63% | 73% |
| high motion (23 and 25) | 2 | 25% | 50% |
| heldout.py's six, one of them high motion (37) | 6 | 54% | 72% |

- the high-motion ones are still the failure. on the one in the pool (23) the default scores 18% and the best
  setting in the grid 23%: n and c don't fix it.
- 2 of these 30 are high motion, where it was 2 of the first 10.

### caveats

- the locked ten have been looked at now. tuning anything else against them needs a new draw.
- one high-motion acquisition in the pool and one in the locked ten. nothing here says much about those.
- only n and c were swept. the detector's `knee_frames`, `min_peaks` and `alpha` never have been.
- all 216 acquisitions are in one file, presumably one session. none of this is a test on another animal or probe.
- the 30 reference files are 60 GB (fetch_reference.py, about a minute each). their side takes 30 s per
  acquisition, the sweep about half an hour on the gpu.

### to run it again

every acquisition's numbers are in sweeps/filter.csv (rerun 2026-12-29, same grid as above). to do it again, for each
acquisition and each (n, c):

    from vs_reference import *
    old = dict(floor=None, depth_mm=None, knee_scale=1, knee_every=1, gram_step=1, linear=True)
    raw, ref = f[f"acquisitions/{acq}/iq_frames"][()], after(their_tracks(f"reference_full_acq{acq}.h5")[0], 96)
    p = Pipeline(n=n, c=c, **old)
    dets = [p.step(x) for x in raw]
    ours = after(track([d if k >= 96 else d[:0] for k, d in enumerate(dets)]), 96)
    near(ref, ours), near(ours, ref)    # acquisition 80 at (64, 13): 38.9%, 63.8%

`old` is the pipeline as it was then. without it `c` does nothing, today's filter picks the number itself.
sweeps/early.csv is the first filters tried, on one plane of acquisitions 0, 40 and 80 (scored as in checks.py).

- the 30: `np.random.default_rng(2027).choice(...)` of 30 from the 216 without 0, 40, 80, 120, 160, 200 and
  heldout.py's six. that gave 2 7 16 19 23 25 28 54 59 72 81 88 92 96 103 114 117 126 129 134 140 150 152 178 183
  190 207 208 210 215. locked: 19 25 54 88 92 103 150 178 207 215 (one of every three when sorted by frame-to-frame
  change, picked with `default_rng(2028)`). the pool is the other 20.
- frame-to-frame change = mean of |coarse image k - image k-1| over mean of |image|, from the pipeline above.
- the grid: n in 32, 48, 64, 80, 96 and c = round(s * n / 64) for s in 8, 10, 13, 16, 19, 22.
- the score: for minimum track lengths 5, 6, 7, 8, 10, 12, 14, 17, 20 keep our tracks of at least that length,
  `near(theirs, ours)` and `near(ours, theirs)` weighted by track points and summed over acquisitions, then
  read off finds at 80% near by interpolating between lengths.
- best neighbourhood = the cell with the best average of itself and the cells next to it in the grid.
- intervals: resample acquisitions with replacement 2,000 times, the difference in the score each time.
- the other set of pixels is the same with `offset=1`.

## the high-motion acquisitions (looked into 2026-12-15, improved 2026-12-28: part 5)

question: on acquisitions where the tissue moves, the pipeline finds 21 to 35% of their track points where it
finds 63% elsewhere. what goes wrong?

answer: about half of it is their side, not ours. on those acquisitions their own result doesn't hold still,
and 39% of their track points sit in a thin sheet at 14 to 16 mm that has none when the tissue is calm. against
the part of their result that does hold still we find 51%, against 75% on calm ones. that remaining gap is in
the clutter filter, and none of the settings we have closes it.

four high-motion acquisitions (23, 25, 37, 80) against four calm ones (0, 7, 88, 150), frames 40+. all eight had
been looked at before. "cut 30" = their pipeline with 30 components removed where it uses 24.

### 1. their result is unstable there

| | high motion | calm |
|---|---|---|
| their cut-30 run finds their own track points | 46% | 84% |
| their detections that the cut-30 run also has | 34 to 41% | 78 to 82% |
| signal left after their filter, share of the raw | 4e-06 to 2e-05 | 1.5e-06 to 1.7e-06 |
| ... and how much of that going to cut 30 removes | about half | about a tenth |
| their track points between 14 and 16 mm deep | 39% | 0% |
| our track points between 14 and 16 mm deep | 19% | 0% |

- the sheet is at the same depth in all four (median 15.0 to 15.3 mm), across the whole width in x and y. a thin
  layer at one depth that only shows up when the tissue moves looks like a moving boundary getting through the
  filter, not vessels. that's an inference: the tracks in it are about as straight as the deep ones (0.43
  against 0.52, net over path), so their shape doesn't settle it.
- it isn't the brightest part of the image (1.05 of the mean, 20 to 24 mm is 1.35).

### 2. what's left once that is taken out

"stable" = their tracks with half their points or more also in the cut-30 run (43 to 54% of their track points
on the high-motion four, 84 to 90% on the calm four).

| ours, default | high motion | calm |
|---|---|---|
| finds their track points | 26% | 68% |
| finds their stable track points | 51% | 75% |
| the same, only tracks deeper than 20 mm | 64% | 76% |
| its points near theirs | 49% | 75% |
| its points near theirs or near the cut-30 run's | 66% | 81% |

by acquisition, finds their stable: 23 51%, 25 54%, 37 33%, 80 71%. on 37 even their stable tracks are mostly
in the sheet (median depth 15.6 mm).

### 3. what was tried on our side

| | high motion | calm |
|---|---|---|
| detector's background from this frame only, `alpha=1` | finds stable 62%, near theirs 40% | 76%, 73% |
| ... at the same share near either run (85%) | 33% where the default has 39% | 65% where it has 69% |
| detection only once the window is full, `min_hist=64`, frames 80+ | 56% where the default has 55% | 75%, 74% |
| remove 16 components, frames 96+ | 50% where 13 has 55% | 71% where 13 has 75% |
| remove 19 | 46% | 65% |
| our filter, their detector (not causal) | 39% | 72% |

- the detector goes blind after a burst: on 23, 25 and 37 the filtered image is about twice as strong in frames
  24 to 47, the running background takes that in, and frames 48 to 95 give 2 to 10 detections a frame where calm
  ones give 35. `alpha=1` fixes that stretch (64% of their stable points there, the default 28%) and lets in more
  that matches nothing everywhere else, so it loses at equal selectivity.
- that stretch isn't the gap: from frame 96 on the high-motion four are still at 55% against 75%.
- removing more components empties the sheet (our points above 16 mm: 20% at 13, 6% at 16, 0% at 22) and finds
  less.
  13 is the best in both groups.

### 4. how common it is

frame-to-frame change of the coarse image for all 216 (no reference file needed, 7 s each):

| change | under 0.006 | 0.006 to 0.009 | 0.009 to 0.012 | 0.012 and over |
|---|---|---|---|---|
| acquisitions | 127 | 71 | 8 | 10 |

- 18 of 216 are at 0.009 or over: 8 9 22 23 24 25 30 32 33 36 37 44 80 107 130 171 206 211. eleven of them are
  between 8 and 44, so it's mostly one stretch of the session.
- it's a tail, not two groups. 0.009 as the line comes from the scored ones: up to 0.0083 they score normally,
  from 0.0109 they don't, nothing scored in between.
- 14 of the 18 have never been scored (all but 23, 25, 37, 80).

### 5. what helped (2026-12-28)

the yardstick was the problem. their tracks are least reliable exactly here, so scoring against them hid what
works. instead: synthetic bubbles added to the channel data, 64 per acquisition, straight paths of 30 frames at 5 to
40 mm/s, 13 to 37 mm deep, 0.6 to 1.7 times as bright as the typical bubble both pipelines track. known paths, so
finding them is truth. score = share of their points with one of our tracks (5+ frames) within 0.5 mm in x and z,
1.4 mm in y, in the same frame. matches by chance: 0.1 to 0.4%.

two changes, both the default now:
- `floor=3`: remove every component above 3x the noise floor (the average eigenvalue below the strongest 30), not
  always 13. comes to 11 to 13 on calm acquisitions and 15 to 20 on high-motion ones: moving tissue spreads over
  more components, and what's left of it is 1.3 to 2x the usual noise.
- `depth_mm=2`: the detector's mean and spread are per depth, smoothed over 2 mm, not one per y plane. what the
  filter leaves is half as strong at 15 mm as at 30, so shallow bubbles were held to the deep ones' bar.

acquisitions never used for anything before, the 14 high-motion ones and 14 random others:

| | high motion | calm | our tracks without synthetic bubbles |
|---|---|---|---|
| before | 15.6% | 26.5% | 2,148 / 2,183 |
| background per depth only | 16.7% | 29.3% | 2,024 / 2,109 |
| noise floor only | 26.2% | 29.4% | 2,282 / 2,358 |
| **both** | **28.5%** | **33.2%** | 2,149 / 2,300 |
| both minus before, 95% interval | +8.6 to +17.9 | +4.9 to +8.1 | |

better in 14 of 14 high-motion ones and 13 of 14 calm ones. at 13 to 17 mm: 2 -> 17% and 4 -> 24%.

against their tracks it's a wash on calm ones and worse on some high-motion ones, as expected if theirs are partly
the sheet:

| | before: finds, near | now |
|---|---|---|
| the thirty | 61.7%, 71.7% | 62.5%, 71.4% |
| the four tuned on (80 is high motion) | 62.0%, 74.4% | 59.7%, 72.7% |
| heldout.py's six (37 is high motion) | 55%, 71% | 57%, 67% |
| 37 alone | 21%, 41% | 11%, 15% |

on 37 the synthetic bubbles found went from 1 to 21%.

tried on the eight acquisitions above and not worth it:
- a filter per depth band (4, 8, 16 bands): no better than one for the whole image once the number of components
  follows the noise floor (24% against 23% on high motion).
- lining frames up first by the tissue's phase, over 1, 2, 4, 8 mm or the whole image: 11 -> 12% at best. the shift
  is small, 0.1 to 0.4 rad, 0.02 mm. so it's not the shift itself, and motion correction isn't the fix.
- limiting how fast the detector's background follows a burst: no gain.
- their batch filter on the same images, our detector: 12% on high motion, 50% on calm. with 40 components instead of
  their 24: 29% and 45%. their fixed number fails there the same way ours did.

costs 0.1 to 0.2 ms per frame. with the tracker, page-locked: 4.3 ms (232 fps), holds 222 fps for 60 s (median 8.2,
worst 118 ms) and on acquisition 37 (median 9.9, worst 104). ordinary memory is now at the limit: 4.5 ms, median 55 ms
late.

still open: high motion is below calm (28 against 33%). and synthetic bubbles are perfect points in the same model the
beamformer uses, so the percentages are for comparing versions, not for how many real bubbles we find.

### caveats

- four acquisitions a side, all looked at before, and everything in table 3 was tried on them.
- "stable" is their result agreeing with itself, not truth.
- nothing here says the sheet is tissue for certain, or that our 19% in it is wrong and their 39% is.

### to run it again

sweeps/motion.csv has part 5's 28 acquisitions with today's detector: 8 to 32 components always removed
(`floor=None, c=...`) against the default ("adaptive"). "before" is `floor=None, depth_mm=None, knee_scale=1`.

the scripts are gone. a synthetic bubble: per angle and element, the first arrival at its position (as `tx_arrivals`)
plus the way back = tau, then brightness * exp(-2.896 (t - tau)^2) (t in us, the pulse length from the data's
spectrum) * exp(-2 pi i f0 tau), minus the mean over elements, upsampled, beamformed and added to the image. brightness
0.109 matches the median tracked bubble. seeds: `default_rng(4000 + acquisition)` for the table of 28, the 14 calm ones
are 10 11 38 42 63 65 90 94 111 112 132 158 162 197. their side at a cutoff: the eigenvectors of frames-against-frames over the whole
acquisition, keep all but the first 24 (or 30), then `detect_batch`, `compute_zscore_knee`,
`subpixel_localize_3d`, `track` as in `their_tracks`. frame-to-frame change: mean of |image k - image k-1| over
mean of |image| on `das_triton`'s coarse image. the rest is `Pipeline(...)` with the parameter named in the table.

## the detector's settings, against synthetic bubbles (2026-12-28)

they had never been swept. a lower threshold finds more bubbles and lets in more junk, so both are counted:
- found: share of the synthetic bubbles' points inside a track (as in the high-motion section, part 5).
- chance tracks: tracks the tracker still makes when the frames are shuffled. nothing real survives that.

chosen on 16 acquisitions (23 25 80 9 24 32 36 130 and 10 11 38 42 63 65 90 94), 64 synthetic bubbles in each. found
is at 17 chance tracks per acquisition for every row, what the detector let in before:

| | found | difference, 95% interval |
|---|---|---|
| before | 31.2% | |
| background over 1 mm of depth, not 2 | 32.8% | +1.0 to +3.3 |
| peaks at least 3 coarse pixels apart, not 2 ("reach 2") | 35.1% | +2.9 to +5.7 |
| both | 36.1% | +3.5 to +7.2 |

no gain (first 11 of the 16): background memory (`alpha` 0.02, 0.1; 0.2 and 1 are worse), threshold from 16 or 128
frames or a fixed z of 5, less smoothing. worse: more smoothing, background over 4 or 8 mm.

**reach 2 was rejected.** it looks best on lone bubbles and merges close ones. pairs side by side 1.2 mm apart: 28.7%
found before, 23.7% with it, 31.3% with what was picked. 6% of their track points and 5% of ours have another track
that close. against their tracks it lost 3.5 points on the thirty.

picked: `depth_mm=1`, `knee_scale=0.95` (threshold at 95% of the knee). tested on 20 others with new synthetic
bubbles: 12 calm ones never used before and 8 high-motion ones (there are no unused ones left):

| | found: before | now | chance tracks |
|---|---|---|---|
| high motion, 8 | 29.2% | 31.3% | 15.9 -> 15.5 |
| calm, 12 | 33.2% | 36.2% | 20.3 -> 20.9 |
| all, difference 95% | | +2.1 to +3.2, better in 20 of 20 | -0.3 to +1.0 |

against their tracks: the thirty 62.5%, 71.4% -> 63.1%, 69.5% (finds, near). heldout.py's six 57%, 67% -> 57%, 65%.
about 60 detections a frame instead of 45, so the tracker takes a little longer.

speed with this, page-locked, on a quiet machine:

| | ms per frame | at 222.43 per second: median, 99th, worst |
|---|---|---|
| tracker in the same process | 4.27 (234 fps) | |
| tracker in its own process | 4.13 (242 fps) | 60 s: 8.2, 10.9, 18 ms |
| ... for 5 minutes | | 8.2, 10.7, 32 ms |
| ... acquisition 37 | | 8.3, 12.7, 33 ms |
| ... ordinary memory | 4.3 to 5.6 | 8.7, 12.2, 19 ms |

an hour earlier the same code with the tracker inside took 4.75 ms and was up to 3 s late after a minute, and the
commit before it was slow too (4.49). so 5 to 8% to spare when nothing else runs, none when something does. the
separate process was a test then, it's `TrackerProcess` since 2026-12-30.

to run it again: plant bubbles as in the high-motion section, seeds `default_rng(5000 + acquisition)` for the 16 and
8000 for the 20. run `Pipeline(depth_mm=2, knee_scale=1)` ("before") with one setting changed, with and without the
bubbles, and keep the peaks over `threshold` x the knee for a range of thresholds. chance tracks: `track` on the frames
from 40 on in a random order. reach and smoothing aren't parameters, set `p.min_distance` and `p.smooth_wts`. per
acquisition in sweeps/detector.csv and sweeps/test.csv.

## sharing the machine with other programs (2026-12-28, nothing changed in the pipeline)

question: the bubbles are meant to feed another algorithm. what happens when that runs next to the pipeline?

answer: on this laptop it falls behind, and nothing in the code deals with falling behind. the kernels aren't the
problem any more, the cpu side is.

ms per frame, page-locked, acquisition 0 as fast as possible. the budget is 4.5. other programs are simulated:

| | now, with the tracker | leaner cpu side, tracker in its own process |
|---|---|---|
| nothing else | 4.4 | 4.0 |
| 4 of 16 cpu cores busy | 5.0 | 4.4 |
| 8 cores busy | 5.4 | 4.7 |
| a 0.5 ms gpu job every frame | 5.2 | 4.7 |
| 4 cores + a 5 ms gpu job 30 times a second | 5.8 | 5.1 |

- over budget means the delay grows without end: 2.9 s after 30 s with 4 cores busy.
- with nearly no gpu work (1 plane instead of 13, no tracker) a frame still takes 2.8 ms. that's python, small copies
  and the eigenvector step, and it's what a much faster gpu alone could get to. leaner: 2.2.
- slow frames (over 7 ms) lose their time in the tracker and the pipeline's own python, hardly ever waiting for the
  gpu. python's garbage collector pauses for up to 40 ms, but turning it off made no clear difference.
- leaner = page-locked buffers and torch views kept between frames, fewer eigenvectors. a prototype, about 0.3 ms.
  its eigenvector shortcut shifts detections slightly and was never scored.

a rule for falling behind, prototype: when more than 3 frames late, only search every 2nd frame for bubbles. every
frame still goes into the filter's history, so the filter isn't disturbed. 30 s at 222.43 per second, tracker apart:

| | delay without it, at the end | with it | frames not searched | tracks |
|---|---|---|---|---|
| 4 cores busy | 2.5 s | 20 ms | 30% | 7,884 -> 4,590 |
| 8 cores busy | 4.2 s | 216 ms | 50% | 2,077 |
| 0.5 ms gpu job every frame | 3.7 s | 405 ms | 50% | 2,046 |

so it trades tracks for being on time. fine for riding out a hiccup, not for a machine that's too slow all the time.

to do before going live:
- the rule above, and a count of how often it kicks in.
- `Tracker.done` keeps every finished track for good, in `TrackerProcess` too. a live program has to hand them on and clear it.
- run this again on the machine it will live on, with the real other algorithm.

## going through the code for speed we missed (2026-12-28)

### 1. done: 6.9 -> 5.6 ms per frame

acquisition 0, frames 100+, six passes per row taken in turn. "before" is commit c53973a.

| | ms per frame | fps | 99th pct | frame in to positions out |
|---|---|---|---|---|
| before | 6.9 | 145 | 10.5 | 6.9 ms |
| `step` | 6.1 | 164 | 7.5 | 6.1 |
| `step_ahead` | 5.6 | 179 | 6.3 | 11.2 |
| `step`, page-locked frames | 5.6 | 180 | 7.2 | 5.6 |
| `step_ahead`, page-locked frames | 5.2 | 191 | 5.8 | 10.5 |

- one blas thread for the eigenvector step: about 0.8 ms (7.3 -> 6.4 in an earlier run), same detections. far more
  than the 0.03 to 0.12 the step alone showed.
- svd matrix from every 16th point (`gram_step=16`): about 0.4 ms. moves detections a little (7,739 against 7,737,
  the count changes in three frames out of four) but not the scores:

  | | all points: finds, near, tracks | every 16th | difference in finds, 95% interval |
  |---|---|---|---|
  | the four tuned on | 61.7%, 75.1%, 741 | 61.7%, 75.4%, 740 | -0.5 to +0.4 |
  | the thirty | 60.6%, 72.4%, 4,784 | 61.0%, 72.6%, 4,847 | -0.1 to +1.0 |
  | heldout.py's six | 54%, 72%, 851 (exact products) | 54%, 73%, 853 | |

- `step_ahead`: beamforms the next frame in pieces, one queued before each wait for the gpu, so it doesn't idle
  while the cpu works. same detections as `step`. saves about 0.5 ms, not the 1 to 2 guessed: the
  gpu was already busy most of the frame. positions come out one call later.
- the gpu is now the limit. its own work, timed back to back without waits: beamforming 3.1, threshold 0.6,
  smoothing and peaks 0.2, filter 0.2, preprocessing 0.1, matrix row 0.05, about 4.3 ms before any copying.

### 2. done: a new beamforming kernel, 5.6 -> 4.4 ms per frame

`das_grid_kernel`, the default. `Pipeline(linear=True)` is the one before (and what planes without a mirror image
fall back to). same acquisition and frames as above, seven passes per row taken in turn.

| | ms per frame | fps | 99th pct | before this kernel |
|---|---|---|---|---|
| `step` | 4.75 | 211 | 6.4 | 5.8 |
| `step_ahead` | 4.40 | 227 | 5.0 | 5.6 |
| `step`, page-locked frames | 4.4 | 228 | 5.7 | |
| `step_ahead`, page-locked frames | 4.1 | 244 | 5.0 | |

frames released at the scanner's 222.43 per second for 60 s, time from a frame existing to its positions:

| | median | 99th pct | |
|---|---|---|---|
| `step` | 925 ms | 2.1 s | falls behind, 2 s late after a minute |
| `step`, page-locked | 4.2 | 114 | keeps up, with hiccups |
| `step_ahead` | 9.1 | 376 | keeps up for 40 s, then a hiccup it can't recover from |
| `step_ahead`, page-locked | 8.4 | 9.5 | keeps up, worst frame 12.5 ms |

one run each on a quiet machine, and a good one: a later run of the last row had a 99th percentile of 19 ms and a
worst of 36. section 3 has the numbers to go by.

the kernel on its own, 3.1 -> 2.0 ms:
- 2x upsampled samples, nearest one read instead of two interpolated: 3.1 -> 2.45, and 0.05 for the upsampling.
- planes y and -y worked out together: 2.45 -> 2.0. row r is as far from one as row 7 - r is from the other, so
  distance, taper and phase serve both.
- sharing them between all pairs with the same |dy| (22 different ones for 104 pairs) sounded better and was slower
  in all but one version: the running sums of 5 to 8 planes at once need too many registers. mirroring x as well
  didn't help either.
- the same thing in cuda c takes 1.7 ms. 0.3 ms to be had there.

scores, new kernel against the one before:

| | before: finds, near, tracks | new | difference, 95% interval |
|---|---|---|---|
| the thirty | 61.0%, 72.6%, 4,847 | 61.8%, 71.8%, 4,983 | finds +0.5 to +1.2, near -1.2 to -0.3 |
| the four tuned on | 61.7%, 75.4%, 740 | 61.9%, 74.4%, 751 | finds -0.6 to +0.9, near -1.7 to -0.1 |
| heldout.py's six | 54%, 73%, 853 | 56%, 71%, 905 | |
| correlation with mach's image | 0.991 | 0.989 | |

a small trade, not a gain: a few more tracks, slightly fewer of them near theirs. mach interpolates between two
samples like the old kernel, so moving away from that costs agreement with it whether or not the image is worse.

### 3. done: tracks per frame, at the scanner's rate

`tracker.py` (from the track-guided-beamforming branch) is their tracker one frame at a time, 0.3 to 0.4 ms per
frame on the cpu. 474 tracks on two acquisitions, identical to their batch tracker. with it on top, what section 2
had no longer kept up: 4.5 ms per frame, 0.2 to 0.9 s late after a minute. two changes made the room:

- threshold every 4th frame (`knee_every=4`): about 0.5 ms. it was redone every frame though 1/64 of the pool
  changes.

  | | every frame: finds, near, tracks | every 4th | difference in finds, 95% interval |
  |---|---|---|---|
  | the thirty | 61.8%, 71.8%, 4,983 | 61.7%, 71.7%, 4,983 | -0.2 to 0.0 |
  | the four tuned on | 61.9%, 74.4%, 751 | 62.0%, 74.4%, 755 | 0.0 to +0.3 |

- `step_ahead` beamforms in four pieces, not three. the last one runs while the caller tracks.

with the tracker, as fast as possible, acquisition 0: `step_ahead` 4.1 ms (243 fps), page-locked 3.8 (263), `step`
page-locked 4.4 (228).

with the tracker, frames released at 222.43 per second, ms from a frame existing to its tracks:

| | median | 99th pct | worst | |
|---|---|---|---|---|
| `step_ahead`, page-locked, 60 s, two runs | 7.9, 7.9 | 17, 27 | 34, 40 | keeps up |
| `step_ahead`, page-locked int16, 5 min, seven acquisitions | 8.3 | 179 | 459 | keeps up, catches up after hiccups |
| `step_ahead`, 60 s, two runs | 8.6, 8.4 | 206, 76 | 225, 116 | keeps up, catches up after hiccups |
| `step`, page-locked, 60 s, two runs | 481, 1618 | | | falls behind |

- only on a quiet machine. with another project's tests running on the windows side nothing kept up, seconds late
  after a minute. the runs above were thrown out and redone if other python processes showed up.
- the feed is simulated: frames already in memory, a loop over recordings.
- `step_ahead` returns None the first time. don't pass that to `Tracker.update`, it would count as a frame.

heldout.py's six with all of today's changes: finds 55%, near 71%, 911 tracks. without any of them 54%, 72%, 851.

not done: the beamforming kernel in cuda c, 0.3 ms. the eigenvector step gets the 30 strongest vectors and uses 11 to
20 of them: 0.41 ms, 0.28 for 18. at most 0.1 ms there.

### an idea for later: fourier beamforming (not tried)

what it is: delay and sum works out every image point on its own, so the cost is points x channels x angles.
fourier beamforming gets the whole image at once. take the fourier transform of the recorded echoes over time and
over the elements: each frequency in there is one plane wave arriving from one direction, and it belongs to one
spatial frequency of the image. so move every value to its place in the image's spectrum, transform back, done. the
cost is a few ffts and one interpolation, and it hardly grows with the number of points. also called f-k migration
or stolt migration, it comes from seismology.

why it's not a drop-in here (from general knowledge and our geometry, nothing tested):
- the simple version assumes a flat transmit wave. our transmit delays are curved.
- the rows are 1.66 mm apart, two wavelengths. that's coarse for a transform across y. delay and sum has the same
  problem but limits it with the f-number taper, which doesn't carry over exactly.
- the image would differ from mach's, so everything needs scoring again.
- the gain is largest for dense grids. ours is already 8x thinner than theirs and the kernel is down to 2 ms.

worth a look if we ever want the full 0.2 mm grid or all 25 planes in real time.

### 4. how good the cheaper reads are

3,000 random points of acquisition 0, correlation with a near-ideal interpolation (16x upsampled):

| | one frame | difference of two frames |
|---|---|---|
| linear between two samples (`linear=True`) | 0.9991 | 0.9984 |
| nearest sample | 0.9927 | 0.9898 |
| 2x upsampled, nearest (now) | 0.9988 | 0.9982 |
| 4x upsampled, nearest | 0.9998 | 0.9996 |

plain nearest is out: about 7 times the error.

looked at and not worth it: tighter column skipping. the old kernel's blocks visit 74% of the (point, channel) pairs, 66% is the
least possible, and single-plane tiles with a range per row came out at 77%.

## the upload: 16-bit samples and page-locked memory (waiting on a scanner feed)

getting a frame from cpu memory onto the gpu and preprocessing it takes 0.9-1.2 ms on a good run, 1.7 on a bad
one, out of about 7.4 end to end. it's the largest piece that a faster gpu won't shrink. two ways to cut it,
neither in use:

| | state | measured |
|---|---|---|
| send samples as 16-bit integers, convert on the gpu | built, optional, nothing uses it | upload stage 1.0 -> 0.6 ms |
| frames already sitting in page-locked memory | not built, timed by hand only | the copy alone 0.65 -> 0.39 ms |
| both together | not built | 0.14 ms for the copy |

- 16-bit: the samples are whole numbers from a 12-bit converter, so int16 pairs carry the same thing in half the
  bytes. `Pipeline.step` takes a frame as (A, R, E, S, 2) int16 and `as_int16` in pipeline.py makes one. every
  script still passes the file's complex64, so none of the timings anywhere include this.
- page-locked memory only helps if frames arrive in it. copying a frame into it first costs what it saves. so
  it needs the scanner (or whatever stands in for it) to write there.
- it can be simulated: fill page-locked buffers before the timed loop, as the measurements above did. that gives
  the best case for the copy. it doesn't say whether a real scanner can write into such memory.
- each number is a single measurement from 2026-12-07.

### simulated through the whole pipeline (2026-12-14)

acquisition 0, all 240 frames put in page-locked buffers (`cupyx.empty_pinned`) before the timed loop, then
`Pipeline.step` on each as usual. nothing in the pipeline had to change: `step` takes either sample format and
an array in page-locked memory is still a numpy array. four passes per row, taken in turn.

| frames arrive as | the copy alone | upload + preprocess stage | end to end, mean | fps |
|---|---|---|---|---|
| complex64, ordinary memory (every script) | 0.77 ms | 1.03 ms | 7.7 ms | 130 |
| int16, ordinary memory | 0.43 | 0.92 | 7.5 | 133 |
| complex64, page-locked | 0.35 | 0.53 | 7.0 | 142 |
| int16, page-locked | 0.21 | 0.42 | 7.1 | 140 |

- about 0.6 ms off the stage and 0.5 to 0.6 off the frame. not the 1 ms hoped for: the copy came out at 0.21 ms,
  not 0.14, and the preprocessing after it is 0.2 ms whatever the copy costs.
- page-locked memory is nearly all of it. int16 on top of it is inside the noise: passes of the same row differ
  by 0.2 to 0.4 ms (7.0 to 7.2 for the page-locked rows, 7.4 to 9.2 for the first).
- the detections are identical in all four.
- best case, as above: the frames were sitting in page-locked memory already. one acquisition.
