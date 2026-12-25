# EtalonWorks™ SubExpert: an agent-first calibration and stacking tool

> **Work in progress.** This is not released yet. Commands, settings, output formats and results may still change.

`subexpert` turns one target's raw frames into linear, calibrated masters, one per filter, from the command line. The
design goal is to be **filter agnostic**: broadband, narrowband or any other filter. It is meant to be a tool that an AI agent can run
unattended as well as a person can: efficient to call, cheap to read, and safe to retry.

**This is an early version.** The stacking works, but it has been tested on one telescope and camera only, and there is
no release yet. The agent-first interface is partly built. Read the [limits](#limits-today) before relying on it.

## Why

- **Agents do unattended work.** Stacking is a long, repeatable job with a few real decisions. A tool driven by flags
  and files, with no windows to click, lets an agent do it, check the result and try again.
- **Fine control over stacking.** When masters feed measurements or training data, every setting that shaped a pixel
  should be chosen on purpose and recorded.
- **Linear output.** Masters stay linear, with their noise measured, for work that reads pixel values.

## Filter agnostic

Any filter a capture program names stacks the same way: there is no list of filter names and no filter that must be
present, and each filter may have its own exposure length. Every filter is registered to one reference frame, the
sharpest of the filter that shows the most stars; `--reference-filter` chooses another.

The rejection defaults were set on broadband data. Real narrowband sets have not yet been measured.

## What it does today

- Master bias, dark and flats; calibration; hot-pixel correction; dark scaling when asked (below).
- Star detection and registration to one reference frame for all filters, meridian flips included.
- Flux and sky matching, a choice of rejection (`noise-model`, `winsorized`, `none`), weighted combination.
- A WCS fitted to a local star table: 2MASS, UCAC4 or Gaia DR3. The header's pointing and pixel scale need only be
  roughly right; a solution the stars do not firmly support is refused.
- Darks and bias checked against the lights: gain, offset, binning, readout mode and sensor temperature.
- Frames and calibration masters are read as FITS or XISF; masters can also be written as XISF ([below](#xisf)).
- For each filter a master, a variance map, a coverage map and a pixel mask (FITS), and one JSON report with the inputs, the settings,
  each frame's weight and rejected fraction, and the frames left out and why.
- Settings from flags or a JSON file (`--config`); each run states every setting beside its default.
- Stacking makes no network call; nothing is overwritten; a run that fails leaves no outputs (masters kept
  with `--cache` stay).
- An exit status of its own for each kind of failure ([below](#for-agents)).

### Limits today

- Monochrome cameras only: lights with a `BAYERPAT` header are refused.
- Developed and tested on Linux. It has not been run on macOS or Windows.
- Raw frames of unsigned 16-bit counts; floating point frames, such as processed masters, are refused.
- Raw FITS or XISF frames with the headers the capture software wrote (`IMAGETYP`, `OBJECT`, `FILTER`, `EXPOSURE`, `EGAIN`,
  and the pointing: `RA`, `DEC`, `SCALE`, `ANGLE`). One exposure length per filter.
- Tested on one telescope and camera only. Plate solving has also been tested on simulated frames.
- Plate solving needs 20 matched stars, and takes the pointing and scale from the headers (there is no blind solving).
- **A plate solution can be wrong in two ways**, and neither touches the pixels, only the coordinates in the header.
  - *A false match*, with catalogue stars paired to the wrong stars and the field placed somewhere else. None was seen
    in 1,836 solutions accepted on simulated frames (at least 95% of the paired stars were the right ones in each). That
    is a measurement, not a guarantee.
  - *A right match placed less precisely than hoped.* The limit we hold a solution to is 0.2 pixel in the median and
    1 pixel anywhere. With detection noise like that of real frames (0.4 pixel), some solutions miss it, mostly because
    few or badly spread stars cannot hold the fit more closely. On simulated frames with 20 or more stars in common with
    the table:

    | Simulated frames | outside the mark | their typical error over the frame: median; largest point | of these, warned |
    | :-- | --: | :-- | --: |
    | ordinary | 49 of 825 (6%) | 0.23; 0.5 pixel (worst 0.7) | 84% |
    | stars only in the middle | 74 of 458 (16%) | 0.24; 0.5 pixel (worst 0.9) | 50% |
    | lens distortion, up to 20 pixels at the corners | 56 of 553 (10%) | 0.26; 1.1 pixel (worst 4.0) | 41% |

  The tool prints a warning, and records it in the report (`astrometry.warning`), when fewer than 35 stars matched or the
  fit is loose. It also marked 6% of the solutions inside the mark, and one of 24 real raw frames. **No warning is no
  guarantee**, and noisier frames than these may fare worse.
- **The plate solver fails three of the four pass marks set for it** before it was tested, at that noise:

  | Pass mark | Result |
  | :-- | :-- |
  | No solution outside the limit above, in any test | **failed**: 49 on the ordinary frames, 43 on the frames with wrong header values (3 of them where the errors are small) |
  | Every real frame with 20 or more catalogue stars solves | passed, after the solver's acceptance limits were loosened once on seeing those frames |
  | At least 99% of simulated frames with 20 or more stars in common solve | **failed**: 93.2% |
  | At least 99% solve where the header errors are small (pointing within a tenth of the frame, scale 2%, angle 5°) | **failed**: 94.5% (52 of 55) |

  With the 0.2 pixel noise the test design assumed, the three passed; real frames are noisier than that. The other
  figures here are measurements, with no pass or fail attached.
- **The satellite trail check is not reliable yet.** On test data it reports "fail" for roughly a third to a half of the
  trails that are in fact gone. A "fail" means: look there.
- Memory and temporary disk grow with the frame size: for 26 megapixel frames, expect about 5 GB of memory, which
  grows little with more frames, and about 14 GB of temporary disk for four filters of 50 lights. `--dry-run` states
  both.

## Install

Python 3.11 or later. From a clone of this repository:

    git clone https://github.com/EtalonWorks-Support/Stacker
    cd Stacker
    pip install .

or `uv tool install .`. Without cloning:
`uv tool install git+https://github.com/EtalonWorks-Support/Stacker`. It needs NumPy, SciPy, Astropy, drizzle, and lz4 and zstandard for compressed XISF.

## Usage

`subexpert` calibrates one target's raw monochrome lights and stacks them into one linear master
per filter, all on one common grid. It needs flats for each
filter, darks of each exposure the lights use, bias frames, and a table of the field's stars (below). It makes no network call:

```bash
# field-2mass.ecsv: the 2MASS stars of the field
subexpert --lights raw/light --object "My target" --flats raw/flat --darks raw/dark --bias raw/bias \
    --catalogue field-2mass.ecsv --out masters/
```

The star table is any table Astropy reads. The one meant for use is the [2MASS Point Source
Catalog](https://irsa.ipac.caltech.edu/Missions/2mass.html) (`ra`, `dec`, `j_m` from IRSA, or `RAJ2000`, `DEJ2000`,
`Jmag` as VizieR serves it); UCAC4 and Gaia DR3 columns are read too. Take a cone a little wider than the frame around
the target. Or give `--catalogue` a folder of the all-sky bands (next), laid out as
[`catalogue.py`](src/subexpert/catalogue.py) describes: only the stars around the pointing are read from them.

The all-sky table comes in six bands of declination, each 30 degrees tall, because your latitude decides which of
them you can ever image. Give the command your latitude (south negative) and it takes the bands that hold sky rising at
least 20 degrees there (`--min-altitude` changes that), or name bands, or take the whole sky:

```bash
subexpert-fetch --out stars/ --latitude 45
subexpert-fetch --out stars/ --bands n00 n30
subexpert-fetch --out stars/ --all
subexpert ... --catalogue stars/
```

| Band | Declination | Size |
| :-- | :-- | --: |
| `s90` | -90 to -60 | 0.08 GB |
| `s60` | -60 to -30 | 0.20 GB |
| `s30` | -30 to 0 | 0.26 GB |
| `n00` | 0 to 30 | 0.25 GB |
| `n30` | 30 to 60 | 0.19 GB |
| `n60` | 60 to 90 | 0.07 GB |

SubExpert reads every band the field reaches into, and names any that is missing, with the command that gets it (a
dry run does this before any work). `subexpert-fetch` downloads from the
[star catalogue release](https://github.com/EtalonWorks-Support/Stacker/releases/tag/star-catalog-v1) (version 1.0,
about 1 GB for the whole sky, 3,000 stars per square degree at most), or from another list of bands given with `--url`
and `--sha256`. The catalogue has its own version, which the run report records; SubExpert reads catalogue format 1 and
says so plainly of any other. It keeps a file only if its SHA-256 matches, overwrites nothing, leaves
no part file behind, and skips what is already there. A run that fails part way keeps the bands already checked, so that
running it again takes only the rest. It takes `--json`, and exits 0, 5 (no usable address, checksum or
place) or 7 (a download or a file). It is the only part of the package that uses the network.

Give the flats of as many nights as you have. By default each filter gets one flat, combined from all of them.
`--nightly-flats` divides each light by its own night's flat instead; a night without flats of its own takes the
combined flat, and a warning (also `flat_warning` in the report) names those nights. A night runs from noon to noon by
`DATE-LOC`, or by `DATE-OBS` (UTC) without it. A night with fewer than three flats counts as having none while another
has three. A light with no readable time, and every light of a filter that has a flat without one, takes the combined
flat. The report gives each frame's `flat_night` (none: the combined flat); with `--nightly-flats`, a dry run says which
flat each night takes.

**Matching flats to lights.** A dry run with `--json` reports what there is to match them by. `flat_sets` lists every
set of flats: the night it was taken, its folders, the first and last file of each filter, and the focus position,
temperatures and camera settings from the headers. A night's flats are one set, named by its date, unless their file
names tell two sets of one filter apart, and each is then named by the date and the name (`2026-09-09/M 31`). Each
filter's `light_ranges` gives for every night of lights the first and last file, the camera's angle and focus, and the
files of the flats it would take. `not_taken` names files that lie inside a range (by capture time) without being part
of it, and `missing_numbers` the frame numbers no file has. `--flats-for 2026-09-07=2026-10-14` gives the lights of one
night the flats of a set you name, whether or not they share a night; `SET+SET` combines sets, `Ha:NIGHT=SET` speaks
for one filter, and the flag may be given again. A night not named takes what it would have without it. The report
keeps the `light_ranges` of the run.

For each filter it writes the
master (FITS, 0 to 1 scale, TAN WCS (with SIP distortion terms where the field is found curved), NaN where no frame covers), a `_variance.fits`, a `_coverage.fits` (frames
surviving per pixel) and a `_mask.fits`, and one `_report.json` with each frame's weight and rejected fraction, the frames left out and why,
and the astrometric residual. Nothing is overwritten.

The headers give the units (`BUNIT`), the summed exposure of the frames combined (`TOTALEXP`) and the software version
(`SWCREATE`). The mask holds bits: 1, saturated in a frame covering the pixel; 2, replaced as a hot pixel in more than
half of those frames; 4, masked as a satellite trail in a frame; 8, no frame left.

With `--cache folder` the master bias, darks and flats are kept there, and a later run reads them in place of building
them, which with tens of calibration frames saves a minute or more. A master is
rebuilt when any of its frames differs in path, size or time of change, or when the code that builds it or NumPy changes.
The folder is never cleared by the tool.

A run is refused when the darks or bias differ from the lights in gain, offset, binning or readout mode. A light whose
sensor temperature is more than `temperature_tolerance` from the darks' is left out, with the reason in the report, and
a run that loses every light of a filter this way is refused. A camera header that no frame carries is not checked; one
that only some frames carry counts as a difference. The temperature is listed as not checked when the darks or any light
lack it. The report says which headers were checked. A run also needs a dark of the lights' exposure, unless it may
[scale one](#darks-of-another-exposure-or-temperature).

Rejection never touches the cores of bright stars, and on bright
signal it removes only large excesses, so a trail crossing a galaxy or star can remain unless it is masked (below).

The tuning inputs have a flag each and can be kept in a JSON file given with `--config`; a flag wins over the file, and
the report records the values used.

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
| `scale_darks` | `--scale-darks` | false | where no dark has a light's exposure or temperature, scale another (below) |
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

A frame's weight is `1 / noise²`, from its sky noise on the common flux scale, which gives the deepest master. With
`sharpness` above 0 it is also multiplied by `(best width / width)^(2 × sharpness)`, where width is the frame's star
width measured on bright stars it shares with the filter's best frame: at 1 the weight is in proportion to `1 / (noise × width)²`, which favours a sharper master over a deeper one.
The report gives each frame's weight and star width, and the master's header the factor (`SHARPWT`).

The report gives for every frame its star width (`fwhm_px`), `eccentricity` (the median over bright stars, 0 for round)
and `relative_snr` (1 for the filter's best). A frame left out by `min_weight`, `max_fwhm` or `max_eccentricity` is
listed under `excluded` with the reason and its figures, which compare it with the frames there were before any was left
out. Noise makes a faint frame's stars read somewhat longer than
they are, so read a few reports before choosing `max_eccentricity`.

Registered frames leave uneven edges, with `NaN` where no frame has data. With `autocrop`, each filter also gets
`{object}_{filter}_autocrop.fits`: the largest upright rectangle that at least half the frames of every filter cover, the
same one for all filters (found to 4 px), with the sky coordinates moved to match and `CROPX0`, `CROPY0` saying where it
starts in the full master, counted from 0. The full
master, and its variance, coverage and mask, are written as before.

With `drizzle`, each filter also gets `{object}_{filter}_drizzle.fits` on a finer grid, built from the calibrated frames'
own pixels (with the [drizzle](https://github.com/spacetelescope/drizzle) library), and `_drizzle_weight.fits`, how
much data reached each output pixel. Pixels keep the level of the input's (surface brightness), so a star's summed flux
is `scale²` times as large. Hot pixels, rejected pixels and masked trails are left out. `--drizzle 2` (any scale 1 to 3)
asks for one; `--drizzle auto` follows the advice below and writes
none where that is scale 1 (a dry run lists the files all the same). `--drizzle-pixfrac` sets the drop size; at 0 the smallest of
0.6 to 1 that leaves the weight even enough is chosen, or 1 if none does. A drizzled master whose weight is uneven is
written with a warning, on screen and in the report.

Every run's report gives `drizzle_advice` per filter, whether or not you drizzle: scale 1 when stars are 3 px wide or
more, with fewer than 15 frames, when the frames are not dithered by sub-pixel amounts, or cover the finer grid too unevenly; else 1.5, or 2 for stars
narrower than 2 px. **Expect a small gain.** On simulated stars 1.5 px wide in 30 dithered frames, 2x drizzle gave
1.75 px against 1.78 px for the ordinary master and 1.90 px for drizzle at scale 1. Flux and sky level were kept.

Stars that come out wider through one filter than another leave coloured rims when the masters are combined.
`--filter-sharpness NAME=F` gives one filter its own factor, and `--match-star-sizes` chooses every filter's factor to
bring the masters' star widths as close as weighting can: no master gets narrower than its sharpest weighting allows, and
none is weighted to be wider. Matching replaces `sharpness` for every filter it does not find set by
`--filter-sharpness`; a filter set that way keeps its factor and the others aim at its width. With one filter there is
nothing to match. For each filter the report gives `star_size` (the factor, the width predicted at 0 and at
the factor, the width measured on the master, and the noise against factor 0), and `star_size_ratio`, the widest over
the narrowest. On real frames of four filters this closed about a third of the gap.

`noise-model` allows for seeing that changes from frame to frame: from each frame's measured star width, a sharper
frame may stand higher at a star's peak and a broader one in a star's wings before it counts as an outlier.

`winsorized` takes each pixel's spread from its own frames, so it uses no signal term, star protection or growth. On the
data tested so far `noise-model` did better, so it is the one to use.
`none` rejects nothing, which shows what rejection changes (listed items are still removed unless `--keep-flagged`).

## XISF

Lights, flats, darks, bias and ready-made calibration masters may be `.xisf` files wherever FITS files may be; their
FITS keywords are read as a FITS header's are. A calibration master made by other software has to carry the camera
headers the lights carry, as one in FITS does. Only single-file (monolithic) XISF with one monochrome image to a file
is used: the first image, compressed or not. In a folder, an `.xisf` file beside a FITS file of the same name is taken
to be its copy and is passed over.

`--xisf`, on `subexpert` and `subexpert-masters`, also writes each master as XISF beside the FITS file, for further
processing elsewhere. It does this for the master and its autocrop and drizzle images, and for calibration masters; the
variance, coverage, mask and weight files stay FITS. The copy is linear, 32-bit float, unscaled, with the same
keywords. Where no frame covers, it holds 0 in place of NaN. It states its range as 0 to 1; a few bright star cores of
a master can be above 1, and they are written as they are. The copy of a master flat is scaled to lie within 0 to 1, and
an XISF master flat given to a run is brought to a mean of 1.

`subexpert-stretch` reads XISF images too. `subexpert-match` and `subexpert-region` read FITS.

## The project's history

Every command that works on your frames or masters records what it did in `subexpert-history.jsonl`, one line when it starts and one when it ends, and only
ever adds to it: you can go back and see how a dataset was processed. An entry holds the time, the tool's version, the
command line, the settings with their default or chosen values, the frames used, the lights left out and why, which flats
went with which night's lights, the files written, the warnings, and whether it finished, failed or was stopped. A
command that was killed shows as one that did not finish. `--note TEXT` (again for more) keeps why something was done:
that the images are for measurement, or why flats of another night were taken.

The history of a command is the nearest one in its output folder or above it, or a new one in the output folder. For a
project with several output folders, give `--project FOLDER` the first time; later commands writing inside it find it.
`--dry-run` changes nothing and records nothing, and neither does fetching the star catalogue. A history in your home
folder is not taken up by the folders below it.

```bash
subexpert-history my-project                 # every entry, oldest first
subexpert-history my-project --show ID       # one entry in full
subexpert-history my-project --json          # all of them, for a program
subexpert-history my-project --add-note "Flats of 2026-10-02: the nearest set."
```

## Calibration masters

`subexpert-masters` builds the master bias, darks and flats on their own, without any lights, to stack with later:

```bash
subexpert-masters --bias raw/bias --darks raw/dark --flats raw/flat --out calibration/
subexpert --lights raw/light --object "My target" --flats calibration --darks calibration --bias calibration \
    --catalogue stars/ --out masters/
```

It writes `master_bias.fits`, one `master_dark_{exposure}s.fits` for each exposure and one `master_flat_{filter}.fits`
for each filter (with `--nightly-flats`, one for each filter and night). Each records the camera settings, temperature,
exposure, filter and date of its frames, so a later run checks them against the lights as it checks raw frames. A run
takes a master wherever it takes the raw frames of one set, and gives the same pixels; it refuses a set given both
ways. With master flats and darks, `--bias` is not needed. Flats need the bias, raw or master. `--describe` prints the
interface and `--json` the result.

## Darks of another exposure or temperature

Without a dark of the lights' exposure a run stops, and a light whose sensor was at another temperature than the darks
is left out. `--scale-darks` calibrates such lights anyway: the dark's current, what it holds above the bias, is
multiplied by one factor for each light and subtracted along with the bias. Scaling needs the bias, raw or master,
taken at a dark's temperature. Gain,
offset, binning and readout mode must still match.

- A dark of the light's own exposure and temperature is always used as it is.
- Otherwise a dark at the light's temperature comes before one that is not; then one of the light's exposure, else the
  nearest longer one, else the longest.
- The factor is measured on the light itself, on the sensor's hot pixels against their neighbours, so it takes in
  exposure and temperature together. A sensor with too few hot pixels gives no measurement: the ratio of the exposures
  is used, and a light at another temperature than the dark stops the run.
- A light more than 10 °C from every dark is left out.

The report records each frame's `dark_exposure_s`, `dark_factor` and `dark_factor_from` (`hot pixels`, `exposure
ratio` or `not scaled`), and the master's header `DARKSCL` (the median factor), `DARKSRC` (the exposure of most of the
darks scaled) and `DARKHOW` (where the factors came from). A `dark_warning`, also printed, says when darks were scaled
up from a shorter exposure, the factor fell outside 0.5 to 2, a light was more than 5 °C from its dark, or the factor
could not be measured.

What has been checked: on one cooled monochrome camera, darks of 120, 150, 240 and 300 s scaled to 180 s came within
0.05 ADU of the real 180 s dark at the median. Temperature differences have been checked only on simulated darks. Scaling
does not account for amplifier glow, which need not grow as the hot pixels do, and it adds the scaled dark's noise;
darks of the lights' own exposure and temperature remain the better choice, above all for measurement work.

## Gradients that differ between nights

`--local-normalization plane` (or `quadratic`; default off) brings each frame's sky to a reference by a smooth
surface, before rejection and the combine. The reference is the mean of up to 20 of the quietest frames of the
quietest night. The surface is fitted to the difference between a frame and the reference, so stars and nebulae that
both hold are not taken for sky. A frame that overlaps the reference only in a narrow strip gets a simpler surface,
down to one constant. The master keeps the reference's own gradient: removing that is left to you. Flux scales stay
one number per frame. The report lists the reference frames and each frame's surface.

## Matching star sizes between filters

For colour pictures, `subexpert-match` blurs the masters of the filters you choose until their stars have one shape, so
that combined colours have no rims. Nothing runs it unless you do, and it changes no master: it writes new files.

```bash
subexpert-match --report masters/M_74_report.json --filters Red Green Blue --out matched/
```

Leave luminance out of `--filters` to keep it sharp. **Matched files are for pictures, not for measurement or science:**
blurring loses detail, correlates the noise of neighbouring pixels and changes the point spread function, so do not do
photometry on them or model a point spread function from them. Their headers carry `PSFMATCH = T` and a comment saying
so, and matched files are refused as input.

The filter with the widest stars is matched to (`--target` names another). The whole point spread function is matched,
wings and elongation with it, not the width alone: each other master is convolved with a kernel fitted to the two
filters' stars. A kernel is never negative and sums to 1, so it cannot sharpen or ring, and it keeps flux. Where another
filter cannot be brought to the target by blurring alone, as when two filters are elongated differently, the target
is blurred a little too, and the run says by how much. Where one kernel per filter does not match every part of the
field, several are used and blended (`--grid` sets how many each way).

Blurring cannot take wings away. If a sharper filter has wider wings than the target (a halo from its optics or filter,
say), the report gives `matched: false` with the reason, and the screen says so too. Saturated star cores are clipped
before matching, so their colours are not matched.

For each filter it writes `{master}_matched.fits`, `_matched_variance.fits`, `_matched_mask.fits` (the last two where
the master has its own variance and mask; it says where not) and `_matched_kernels.fits`, and one `{object}_match_report.json` with each filter's star width and elongation before and
after. The variance is carried through the kernels, for each pixel on its own; because neighbouring pixels are now
correlated, a sum over many pixels has more noise than those variances add up to, by up to `noise_area_factor` in the
report. No coverage map is written: a count of frames does not describe a blurred pixel. In the mask, bits 1, 2 and 4
spread with the blur and bit 16 marks pixels whose kernel reached where there is no data. It needs at least five bright,
unsaturated stars standing alone. `--describe` prints the interface, and `--json` the report.

## Looking at a piece of an image

Agents cannot read FITS. `subexpert-region` hands a square of a frame or master back as a PNG picture, with statistics:

```bash
subexpert-region --image masters/M_74_Lum.fits --radec 24.174 15.784 --size 128 --out look --json
subexpert-region --report masters/M_74_report.json --item Lum-3-3833-2661 --compare --out look --json
```

The place is `--pixel X Y`, `--radec RA DEC`, or `--item` (a listed outlier). `--compare` adds one picture of the same
sky from every frame of the filter beside the master, on one stretch; `--cutout` adds the pixels as FITS with their sky
coordinates. The statistics are of the unstretched pixels, in two blocks of the same fields: **`region`** is of the
extracted pixels only, **`whole_image`** of the whole image they came from. Each gives the pixel counts, minimum,
maximum, mean, median, standard and robust deviation, percentiles, the background and its gradient, and the stars with
their width, elongation and angle (with uncertainties; none where fewer than three stars can be measured, with the
reason; a caution where the stars are few or disagree). The angle is of the long axis, from +x towards +y of the
array. The scatter figures include structure; on a subexpert master, `noise_from_variance` is the predicted noise. The frames of a comparison are raw, not calibrated, resampled to the master's grid, and say so. `--describe`
prints the interface.

## Stretched (nonlinear) copies

A master is linear: it looks almost black until it is stretched. `subexpert-stretch` writes a stretched copy to look at,
share or work on, and never changes the linear file:

```bash
subexpert-stretch --image masters/My_target_Ha.fits --out stretched/
```

For each image it writes a 32-bit float FITS from 0 to 1 (`_stretched.fits`, which keeps the sky coordinates), a 16-bit
grey PNG (first row is image row 0) and a `_stretched.json` with the values and checks. Black and the curve are worked
out from the image: black is `--shadows` noise levels (default 2.8) below the darkest sky, and the sky comes out at the
`--target` grey (default 0.25). `--curve mtf` (default, the midtones transfer function) shows faint signal most;
`--curve asinh` keeps bright cores and star shapes better. Each file is stretched on its own; `--link` gives all the
files one curve, which keeps their relative brightness (no colour combination is done). Gradients are not removed, and
a stretched image is not for measurement.

The report passes or fails four checks: at most 0.5% of covered pixels clipped to black, at most 0.01% made pure white
that were not the brightest, the sky within 0.005 of the target, and every value from 0 to 1. A failed check is a
warning; the files are written. It also gives `black_clipped_fraction`, `bright_fraction`, `bright_tail` (how far the
brightest pixels stand above the bright ones: 3 or more means a compact bright core) and the star width before and after.

## Satellite trails

Trails are a common problem, and the aim is to remove them completely, with no artifacts.

- **Found.** In each filter, every registered frame is compared with the median of the frames, where stars and the target
  largely cancel, and straight lines in the difference are measured.
- **Recorded.** The report gives each frame's trails: end points in the master's pixels and in the frame's own, length,
  width and peak brightness (in units of the frame's noise).
- **Masked.** With `--mask-trails` a trail's pixels are left out of the combine, around bright stars too. The mask file
  marks them (bit 4). Without it, rejection alone removes trails, and on bright signal a trail can survive.
- **Checked.** The recorded positions are compared with each master: in every 256 px of a trail, the level and noise
  along it against the two sides. The report says pass or fail for each trail, masked or not. Stars and structure in the
  sky along a trail can fail it although the trail is gone: a fail means "look here", not proof of residue.

With only a handful of frames the noise part of the check can fail although the trail is gone: leaving a frame out
raises the noise along the trail.

A trail must be a few times the frame's noise, about 200 px long to be found by the trail search, and at least
`min_trail_length` long to count as a satellite's. A fainter one is left to rejection.

## Differences between frames, and small stacks

A few frames are enough: a filter needs three. Where `min_weight` alone would leave fewer, the heaviest of the light
frames stay, with a warning.

A satellite trail is told from a moving object's by its length. A trail of at least `min_trail_length` (90 arcsec; the
run prints it in pixels) is a satellite's. Everything else that stands above the other frames by `flag_sigma` and is not
clearly a cosmic ray (too sharp to be starlight) or a hot pixel is listed in `{object}_outliers.json`, strongest first,
for you or your agent to judge. The tool does not say what an item is. Each has:

- an `id`, the frame, the mid-exposure time, its place on the master and on the frame, and RA and Dec;
- size, length, elongation, angle, brightness, significance and likeness to a star;
- the distance to the nearest star of the field, and `near_star`: within three star widths of a star, or of a place that
  is saturated or stands far above the sky in most frames (a bright galaxy or nebula), or at a star or knot of most
  frames that is at least a fifth as high as the item: seeing changes show in all these places
  and whether it touches the edge of the data (its length is then only the part seen);
- `lineup`: items of other frames of the same filter that sit where one object at a steady rate would be, with the rate and direction (three
  frames or more; only each filter's 300 strongest items away from stars are tried, and the list says how many were not);
- `in_stack`: `yes`, `no` or `partly`, whether its pixels are in the master.

**A listed item away from stars is removed from the master by default**: its pixels in that frame are left out, and the
rest of the frame counts as usual. An item seen in one frame is usually not what a picture or a measurement is after.
Removal never takes a pixel's last frame, and where it leaves two frames or fewer, rejection leaves them in. A streak
long enough to count as a satellite that the trail search did not find is removed the same way; it is not a list item, but `long_streaks` gives its
id, which `--keep-outlier` takes. Items near a star (mostly seeing changes) are left to rejection. `--keep-flagged` leaves
every listed item in; `--keep-outlier ID` keeps one and `--remove-outlier ID` takes one out (also near a star). Both can
be given more than once, or as `keep_outliers` and `remove_outliers` lists in the config file; write the rerun to a new
folder. Each item says `removed` and `in_stack`. To measure a mover, use the single frames.

Objects fainter than the noise, or moving less than about a star width between frames, can be missed. There is no track
and stack. `--no-flag-outliers` turns the list off.

## For agents

```bash
subexpert --describe             # inputs, settings, outputs and exit statuses as JSON; no other argument needed
subexpert ... --dry-run --json   # the checks a run makes, what it would write, the temporary disk it needs
subexpert ... --json             # one JSON object on standard output; progress on standard error
```

With `--json` a success is `{"status": "ok", ...}`: for each filter the master's path, the frames used, the mean
rejected fraction, the master's median noise (0 to 1 scale) and its satellite trail counts, and then the astrometry
(with its `warning`), the lights left out and the report's path. A dry run adds `"dry_run": true` and lists frames,
outputs, `temporary_disk_bytes` and `peak_memory_bytes` instead. The memory is an estimate fitted to measured runs.
A failure is `{"status": "error", "code": ..., "message": ...}`, and the
exit status says which kind it was, with or without `--json`:

| Exit status | Code | Meaning |
| --: | :-- | :-- |
| 0 | | done |
| 1 | `internal` | anything unforeseen, such as running out of memory or a frame cut short; a traceback is on standard error |
| 2 | | the command line cannot be read; usage is printed, never JSON |
| 3 | `inputs` | the frames cannot be stacked: missing or mismatched calibration frames, too few usable lights, or an output that exists already |
| 4 | `astrometry` | the star table cannot be used, or no plate solution is firmly supported |
| 5 | `settings` | a tuning input or the `--config` file cannot be used |
| 6 | `header` | a FITS header that is needed is missing |
| 7 | `io` | a file or folder cannot be read or written, or is not a FITS or XISF file |

A dry run writes nothing, not even the output folder, and does not look at pixels, so it cannot say
whether frames will register or the field will plate-solve.

## Acknowledgement

This tool can use the 2MASS Point Source Catalog. This publication makes use of data products from the Two Micron All Sky
Survey, which is a joint project of the University of Massachusetts and the Infrared Processing and Analysis
Center/California Institute of Technology, funded by the National Aeronautics and Space Administration and the National
Science Foundation. (Skrutskie et al. 2006, AJ 131, 1163.)

Thank you to Pleiades Astrophoto S.L. for creating the
[XISF specification](https://pixinsight.com/doc/docs/XISF-1.0-spec/XISF-1.0-spec.html) and making it publicly
available. SubExpert's XISF support is its own, written from that specification; Pleiades Astrophoto has not reviewed or
endorsed it.

## Using it from an AI agent

[`plugin/skills/subexpert/SKILL.md`](plugin/skills/subexpert/SKILL.md) is a skill file that tells an AI agent how to use
these tools: the calibration masters, what to ask you first, when scaled darks deserve a warning, and how to read the
result. It is a work in progress, as the tools are.

## Feedback, bugs and feature requests

[Open a GitHub issue](https://github.com/EtalonWorks-Support/Stacker/issues/new/choose): there is a short form for each.

## Open source

`subexpert` is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 EtalonWorks LLC (see [NOTICE](NOTICE)).
The licence does not grant any right to the EtalonWorks name or logos. Contributions are accepted under the same licence.

**No software release yet.** There are no version tags or packages of SubExpert; install from a checkout.

**Which licence covers what.** The code in this repository is under Apache 2.0. The star catalogue files published as
the separate `star-catalog-v1` release are dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); they come from the public-domain 2MASS All-Sky Point
Source Catalog, selected and repackaged by EtalonWorks LLC without endorsement by NASA or Caltech.

The tool needs no Gaia data. The table meant for use is the 2MASS Point Source Catalog. The package imports nothing outside itself but NumPy, SciPy,
Astropy, drizzle, zstandard (all BSD-3) and lz4 (BSD).
