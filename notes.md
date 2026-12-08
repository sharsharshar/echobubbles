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

- tables 2 and 3 are on the acquisitions the settings were chosen on. on six held-out ones the default finds 55%,
  not 62% (heldout.py). the reduced variants were never run on held-out acquisitions.
- every track count here used their tracker with `max_cost=10` (an int) where their own command line uses `10.0`.
  that drops about 3% of tracks, on both sides of every comparison.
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
