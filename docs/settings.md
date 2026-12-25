# Settings

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

The tuning inputs have a flag each and can be kept in a JSON file given with `--config`; a flag wins over the file, and the report records the values used.

| Setting (config key) | Flag | Default | What it does |
| :-- | :-- | :-- | :-- |
| `mask_trails` | `--mask-trails` | false | leave the satellite trails found in each frame out of the combine |
| `local_normalization` | `--local-normalization` | off | `off`, `plane` or `quadratic`: level each frame's sky to the cleanest night's (below) |
| `reference_filter` | `--reference-filter` | auto | filter whose sharpest frame everything registers to |
| `rejection` | `--rejection` | `noise-model` | `noise-model`, `winsorized` (winsorized sigma clipping) or `none` |
| `reject_sigma` | `--reject-sigma` | 4 | rejection threshold in standard deviations |
| `signal_term` | `--signal-term` | 0.5 | `noise-model`: tolerated change of bright signal, as a fraction of it |
| `protect_peak_sigma` | `--protect-peak-sigma` | 50 | `noise-model`: stars this many sky σ high are never clipped |
| `protect_radius_fwhm` | `--protect-radius-fwhm` | 2 | `noise-model`: radius protected around such a star, in FWHM |
| `scale_darks` | `--scale-darks` | false | where no dark has a light's exposure or temperature, scale another ([darks](calibration.md#darks-of-another-exposure-or-temperature)) |
| `hot_sigma` | `--hot-sigma` | 5 | master dark pixels this far above its median are replaced |
| `temperature_tolerance` | `--temperature-tolerance` | 2 | degrees C a light or the bias may differ from the darks |
| `sharpness` | `--sharpness` | 0 | 0 to 1: how much narrower stars raise a frame's weight |
| `filter_sharpness` | `--filter-sharpness` | none | `NAME=F`: one filter's own sharpness factor |
| `match_star_sizes` | `--match-star-sizes` | false | choose each filter's factor to bring star sizes together |
| `nightly_flats` | `--nightly-flats` | false | each light takes its own night's flat |
| `flats_for` | `--flats-for` | none | `[FILTER:]NIGHT=SET[+SET]`: the flats a night's lights take |
| `autocrop` | `--autocrop` | false | also write each master cut to the covered rectangle |
| `drizzle` | `--drizzle` | off | `off`, `auto` or a scale from 1 to 3: also write a drizzled master |
| `drizzle_pixfrac` | `--drizzle-pixfrac` | 0 | drop size as a part of an input pixel, up to 1; 0: chosen from the dither |
| `flag_outliers` | `--no-flag-outliers` | true | list what differs between frames |
| `flag_sigma` | `--flag-sigma` | 5 | sigma above the noise for an item to be listed |
| `min_trail_length` | `--min-trail-length` | 90 | arcsec from which a trail is a satellite's; 0: every trail found is |
| `keep_flagged` | `--keep-flagged` | false | leave every listed item in |
| `keep_outliers` | `--keep-outlier` | none | ids of listed items that rejection leaves in |
| `remove_outliers` | `--remove-outlier` | none | ids of listed items left out |
| `min_weight` | `--min-weight` | 0.05 | leave out a frame weighing under this part of the best frame in its filter |
| `max_fwhm` | `--max-fwhm` | 0 | leave out a frame with stars wider than this times its filter's median; 0: no limit |
| `max_eccentricity` | `--max-eccentricity` | 0 | leave out a frame with stars longer than this eccentricity; 0: no limit |

```json
{"rejection": "noise-model", "signal_term": 0.25}
```

A run first prints each setting's current value beside its default.

## Rejection

With the default `noise-model`, rejection does not touch the cores of bright stars, and on bright signal it removes only large excesses, so a trail crossing a galaxy or star can remain unless you use `--mask-trails` ([satellite trails](trails-and-differences.md)).

`noise-model` allows for seeing that changes from frame to frame: from each frame's measured star width, a sharper frame may stand higher at a star's peak and a broader one in a star's wings before it counts as an outlier.

`winsorized` takes each pixel's spread from its own frames, so it uses no signal term, star protection or growth. On the data tested so far `noise-model` did better, so it is the one to use. `none` rejects nothing, which shows what rejection changes (listed items are still removed unless `--keep-flagged`).

## Frame weights and frame limits

A frame's weight is `1 / noise²`, from its sky noise on the common flux scale, which gives the deepest master. With `sharpness` above 0 it is also multiplied by `(best width / width)^(2 × sharpness)`, where width is the frame's star width measured on bright stars it shares with the filter's best frame: at 1 the weight is in proportion to `1 / (noise × width)²`, which favours a sharper master over a deeper one. The report gives each frame's weight and star width, and the master's header the factor (`SHARPWT`).

The report gives for every frame its star width (`fwhm_px`), `eccentricity` (the median over bright stars, 0 for round) and `relative_snr` (1 for the filter's best). A frame left out by `min_weight`, `max_fwhm` or `max_eccentricity` is listed under `excluded` with the reason and its figures, which compare it with the frames there were before any was left out. Noise makes a faint frame's stars read somewhat longer than they are, so read a few reports before choosing `max_eccentricity`.

## Star sizes across filters

Stars that come out wider through one filter than another leave coloured rims when the masters are combined. `--filter-sharpness NAME=F` gives one filter its own factor, and `--match-star-sizes` chooses every filter's factor to bring the masters' star widths as close as weighting can: no master gets narrower than its sharpest weighting allows, and none is weighted to be wider. A filter set with `--filter-sharpness` keeps its factor and the others aim at its width; for the rest, matching replaces `sharpness`. With one filter there is nothing to match. For each filter the report gives `star_size` (the factor, the width predicted at 0 and at the factor, the width measured on the master, and the noise against factor 0), and `star_size_ratio`, the widest over the narrowest. On real frames of four filters this closed about a third of the gap.

## Autocrop

Registered frames leave uneven edges, with `NaN` where no frame has data. With `autocrop`, each filter also gets `{object}_{filter}_autocrop.fits`: the largest upright rectangle that at least half the frames of every filter cover, the same one for all filters (found to 4 px), with the sky coordinates moved to match and `CROPX0`, `CROPY0` saying where it starts in the full master, counted from 0. The full master, and its variance, coverage and mask, are written as before.

## Drizzle

With `drizzle`, each filter also gets `{object}_{filter}_drizzle.fits` on a finer grid, built from the calibrated frames' own pixels (with the [drizzle](https://github.com/spacetelescope/drizzle) library), and `_drizzle_weight.fits`, how much data reached each output pixel. Pixels keep the level of the input's (surface brightness), so a star's summed flux is `scale²` times as large. Hot pixels, rejected pixels and masked trails are left out. `--drizzle 2` (any scale 1 to 3) asks for one; `--drizzle auto` follows the advice below and writes none where that is scale 1 (a dry run lists the files all the same). `--drizzle-pixfrac` sets the drop size; at 0 the smallest of 0.6 to 1 that leaves the weight even enough is chosen, or 1 if none does. A drizzled master whose weight is uneven is written with a warning, on screen and in the report.

Every run's report gives `drizzle_advice` per filter, whether or not you drizzle: scale 1 when stars are 3 px wide or more, with fewer than 15 frames, when the frames are not dithered by sub-pixel amounts, or cover the finer grid too unevenly; else 1.5, or 2 for stars narrower than 2 px. **Expect a small gain.** On simulated stars 1.5 px wide in 30 dithered frames, 2x drizzle gave 1.75 px against 1.78 px for the ordinary master and 1.90 px for drizzle at scale 1. Flux and sky level were kept.

## Gradients that differ between nights

`--local-normalization plane` (or `quadratic`; default off) brings each frame's sky to a reference by a smooth surface, before rejection and the combine. The reference is the mean of up to 20 of the quietest frames of the quietest night. The surface is fitted to the difference between a frame and the reference, so stars and nebulae that both hold are not taken for sky. A frame that overlaps the reference only in a narrow strip gets a simpler surface, down to one constant. The master keeps the reference's own gradient: removing that is left to you. Flux scales stay one number per frame. The report lists the reference frames and each frame's surface.

[All documentation](README.md)
