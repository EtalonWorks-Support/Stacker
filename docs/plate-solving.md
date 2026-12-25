# Plate solving and its accuracy

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

The masters get sky coordinates from a plate solution of the reference frame. It does not align frames: see [How SubExpert aligns frames](frame-alignment.md).

Plate solving needs 20 matched stars, and takes the pointing and scale from the headers (there is no blind solving).

## Two ways a solution can be wrong

Neither touches the pixels, only the coordinates in the header.

- **A false match**: catalogue stars are paired to the wrong stars and the field is placed somewhere else. None was seen in 1,836 solutions accepted on simulated frames (at least 95% of the paired stars were the right ones in each). That is a measurement, not a guarantee.
- **A right match placed less precisely than hoped.** The pass mark set for testing was an error of at most 0.2 pixel in the median and 1 pixel anywhere. With detection noise like that of real frames (0.4 pixel), some solutions miss it, mostly because few or badly spread stars cannot hold the fit more closely.

On simulated frames with 20 or more stars in common with the table:

| Simulated frames | Outside the mark | Median error of those (px) | Largest error of those (px): typical (worst) | Of those, warned |
| :-- | --: | --: | --: | --: |
| ordinary | 49 of 825 (6%) | 0.23 | 0.5 (0.7) | 84% |
| stars only in the middle | 74 of 458 (16%) | 0.24 | 0.5 (0.9) | 50% |
| lens distortion, up to 20 pixels at the corners | 56 of 553 (10%) | 0.26 | 1.1 (4.0) | 41% |

## The warning

The tool prints a warning, and records it in the report (`astrometry.warning`), when fewer than 35 stars matched or the fit is loose. It also marked 6% of the solutions inside the mark, and one of 24 real raw frames. **No warning is no guarantee**, and noisier frames than these may fare worse.

## Pass marks

**The plate solver fails three of the four pass marks** set for it before it was tested, at that noise:

| Pass mark | Result |
| :-- | :-- |
| No solution outside the limit above, in any test | **failed**: 49 on the ordinary frames, 43 on the frames with wrong header values (3 of them where the errors are small) |
| Every real frame with 20 or more catalogue stars solves | passed, after the solver's acceptance limits were loosened once on seeing those frames |
| At least 99% of simulated frames with 20 or more stars in common solve | **failed**: 93.2% |
| At least 99% solve where the header errors are small (pointing within a tenth of the frame, scale 2%, angle 5°) | **failed**: 94.5% (52 of 55) |

With the 0.2 pixel noise the test design assumed, all three failed marks were passed; real frames are noisier than that. The other figures here are measurements, with no pass or fail attached.

[All documentation](README.md)
