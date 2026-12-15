# notes

things measured and decided that the code no longer shows. numbers are from the rtx 5060 laptop gpu under wsl.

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

the script is gone (it changed nothing). what it did:

- the 30: `np.random.default_rng(2027).choice(...)` of 30 from the 216 without 0, 40, 80, 120, 160, 200 and
  heldout.py's six. that gave 2 7 16 19 23 25 28 54 59 72 81 88 92 96 103 114 117 126 129 134 140 150 152 178 183
  190 207 208 210 215. locked: 19 25 54 88 92 103 150 178 207 215 (one of every three when sorted by frame-to-frame
  change, picked with `default_rng(2028)`). the pool is the other 20.
- frame-to-frame change = mean of |coarse image k - image k-1| over mean of |image|, from the default pipeline.
- the grid: n in 32, 48, 64, 80, 96 and c = round(s * n / 64) for s in 8, 10, 13, 16, 19, 22.
- per setting and acquisition: `Pipeline(n=n, c=c)`, `p.step` on every frame, `track` on the detections from
  frame 96 on, `their_tracks` cut at the same frame with `after` (all three from vs_reference.py).
- the score: for minimum track lengths 5, 6, 7, 8, 10, 12, 14, 17, 20 keep our tracks of at least that length,
  `near(theirs, ours)` and `near(ours, theirs)` weighted by track points and summed over acquisitions, then
  read off finds at 80% near by interpolating between lengths.
- best neighbourhood = the cell with the best average of itself and the cells next to it in the grid.
- intervals: resample acquisitions with replacement 2,000 times, the difference in the score each time.
- the other set of pixels is `Pipeline(offset=1)`.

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
