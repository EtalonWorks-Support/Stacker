---
name: subexpert
description: Calibrate and stack raw monochrome astronomy frames (FITS or XISF lights, flats, darks, bias) into linear master images with the EtalonWorks™ SubExpert command-line tool (subexpert). Use when asked to stack, integrate or calibrate astrophotography or telescope frames, or to make masters from a night's lights.
license: Apache-2.0
---

# Stacking with EtalonWorks™ SubExpert

`subexpert` turns one target's raw monochrome lights into one linear master per filter, with variance, coverage and mask
files and a JSON report. Stacking itself makes no network call and overwrites nothing.

> This skill and the tool are a work in progress. Where this file and the tool's `--describe` or `--help` differ, trust
> the tool.

Work in this order: get the tool; find the frames; **ask what the images are for**; get the calibration masters; get a
star table; dry run; **show the user the flats table and wait for their go-ahead**; run; read the result.

**Two things to do every time:**

1. **Before stacking**, end your turn with the flats table (step 6) and the question whether to go ahead. Stack after
   the user answers. This holds also when there is only one possible choice. (Told to go ahead without checking, or
   nobody there to ask: save the table and carry on, as step 6 says.)
2. **When the user asks what was done**, run `subexpert-history PROJECT` first and answer from what it prints.

## 1. Get the tool

```bash
subexpert --describe     # inputs, settings, outputs and exit statuses as JSON; trust it over this file
```

If the command is missing, ask the user before installing it (Python 3.11 or later):

```bash
uv tool install git+https://github.com/EtalonWorks-Support/Stacker    # or: pipx install git+https://...
```

To update an install, ask first, then run `uv tool install --reinstall git+https://github.com/EtalonWorks-Support/Stacker`
(with pipx: `pipx install --force git+https://github.com/EtalonWorks-Support/Stacker`).
An install made before XISF support was added needs this to get lz4 and zstandard.

## 2. Find the inputs

- Lights, flats, darks and bias are FITS or XISF files. Read their headers to sort them; do not guess from file names. For
  one line per FITS file, which needs nothing installed (an XISF file has an XML header near its start, holding the keywords as
  `FITSKeyword` elements; some software states a value only as a `Property`):

  ```bash
  for f in FOLDER/*.fit*; do
    printf '%s: ' "$f"
    head -c 28800 "$f" | fold -w 80 | grep -aE "^(IMAGETYP|OBJECT|FILTER|EXPOSURE|CCD-TEMP|GAIN|OFFSET|XBINNING|YBINNING|READOUTM|DATE-OBS) *=" | cut -d/ -f1 | tr -s ' ' | tr '\n' ' '
    echo
  done
  ```

  Lights also need `RA`, `DEC`, `SCALE` (arcsec per pixel), `ANGLE`, `EGAIN` and `DATE-OBS`.
- `IMAGETYP` must read `LIGHT`, `FLAT`, `DARK` or `BIAS` (any case), or `MASTER FLAT` and so on for a master. A folder is
  searched itself, not its subfolders: name every folder that holds frames.
- One run stacks one `OBJECT`. Run again for each target.
- Never change the raw frames. If a header is wrong or missing, tell the user; with their agreement, edit copies in a new
  folder and stack those.
  That covers removing a header so that a run goes through. Being told to go ahead without checking is not that
  agreement: stop and say what is wrong.

## 3. Ask what the images are for

Unless the user has already said, ask once, before choosing settings:

> Are these images for scientific work (measurements, discovery, training data), or for pleasing pictures you will
> process further?

You may fetch the star table and make a dry run first, so that the question rests on what is there.

Then say which settings you will use and why. Where nothing below says otherwise, leave the default: nobody has shown
another value to be better.

| | Scientific | Pleasing pictures |
| :-- | :-- | :-- |
| `--sharpness` (narrower stars against noise) | 0, the default: the deepest master | 0.5. On one field it narrowed stars 5 to 10 % for 3 to 6 % more noise; 1 gave 8 to 18 % for 10 to 20 % more |
| Star sizes between filters | leave alone | `--match-star-sizes` (closes about a third of the gap), then `subexpert-match` for colour (below) |
| `--autocrop` | only if a tool downstream needs no empty edges | yes |
| `--drizzle` | only if `drizzle_advice` is above 1 (below) | the same; the gain is small |
| `--local-normalization plane` | when the sky's gradient differs between nights (moonlight, another part of the sky) | the same. It is off by default; on one field without such trouble it changed almost nothing |
| Listed outliers | review them before accepting the removals; they may be what the user is looking for | the default removal is usually right |
| Darks of another exposure or temperature | prefer to get matching darks; if scaling, say so with the results | scaling is usually good enough within the limits below |

For pleasing pictures, pass `--sharpness 0.5 --autocrop`, and `--match-star-sizes` when there is more than one filter (matching then sets each filter's sharpness in place of the 0.5).

Colour matching, for pictures only. It blurs, so its files are not for measurement; leave luminance out to keep it
sharp:

```bash
subexpert-match --report masters/M_74_report.json --filters Red Green Blue --out matched
```

### Keep the project's history

Every command that works on frames or masters records itself in `subexpert-history.jsonl`, which only grows. Choose one project folder, put the outputs
inside it, and give `--project FOLDER` on the first command. Say why you chose as you did with `--note` on the command
that acts on the choice: scientific or pleasing and the user's words for it, flats from another night or target, frames
left in or out, a setting changed from its default. To add a note on its own, or to review what was done before (do this
first in a project that has one):

```bash
subexpert-history PROJECT
subexpert-history PROJECT --show ID
subexpert-history PROJECT --add-note "The user asked for pleasing images: sharpness 0.5."
```

## 4. Calibration masters

Master bias, darks and flats are the starting point. If the user has them, give their folders. If there are only raw
calibration frames, build the masters once and use them for every target:

```bash
subexpert-masters --bias raw/bias --darks raw/dark --flats raw/flat --out calibration --json
```

It writes `master_bias.fits`, a `master_dark_{exposure}s.fits` for each exposure and a `master_flat_{filter}.fits` for
each filter; add `--nightly-flats` for one flat per filter and night. Then give `--flats calibration
--darks calibration --bias calibration`. A master made by other software may lack headers the checks need: prefer to
build from raw frames. (`--cache FOLDER` on `subexpert` is another way: it keeps the masters a run builds.)

- **Darks** should match the lights' exposure and temperature, and darks and bias the lights' gain, offset, binning and
  readout mode.
- **Flats.** Each filter gets one flat combined from all the nights' flats. `--nightly-flats` gives each light its own
  night's flat, and the combined flat to a night without its own (`flat_warning` names such nights; `flat_nights` in a
  dry run says which flat each takes, and is empty without the option). With flats of one night only the pixels are the same either way. A night is named by the date of its evening, which may
  differ from the date in `DATE-OBS`.
  Use it when dust or the camera's angle changed between nights. Which flats fit which lights is for you to choose, from
  the dry run (step 6).

### Darks of another exposure or temperature

A run stops when no dark has the lights' exposure, and leaves out a light whose sensor temperature is more than 2 °C
from the darks'. Tell the user first, and ask whether matching darks exist or can be taken. If not, `--scale-darks`
scales another dark's current by a factor measured on the sensor's hot pixels. It needs the bias; gain, offset, binning
and readout mode must still match; a matching dark is always used as it is; lights more than 10 °C from every dark are
left out. Scaling up and down both work, and a longer dark is the better source.

After the run, read each filter's `dark_factor` (lowest, median and highest) and `dark_warning`, and **warn the user**:

- whenever darks were scaled at all, if the images are for scientific work: say from which exposure or temperature, and
  by what factor;
- whenever there is a `dark_warning`: a factor outside 0.5 to 2, a dark scaled up from a shorter one (its noise is
  scaled up too), a light more than 5 °C from its dark (checked only on simulated darks), or a factor taken from the
  exposure ratio because there were too few hot pixels;
- if a factor is below 0.6 or above 1.5, warned about or not: that is beyond what has been checked;
- if the camera has amplifier glow (a bright patch at an edge or corner of the darks): scaling does not correct it.

What has been checked: one cooled camera, darks of 120 to 300 s scaled to 180 s, factors 0.6 to 1.5, where the result
matched the real dark closely. Anything beyond that is untested.

## 5. Get a star table

The plate solve needs the positions of stars around the target.

**The all-sky bands** (the published star catalogue). Ask for the user's latitude (south is negative), or, without it,
take the band the target's `DEC` falls in (`s90`, `s60`, `s30`, `n00`, `n30`, `n60`, each 30 degrees up from the name):

```bash
subexpert-fetch --out stars --latitude 45 --json
subexpert-fetch --out stars --bands n30 --json
```

Then give `--catalogue stars`. All-sky use takes all six bands; the four a mid-latitude site can see are about 0.8 GB,
kept in the `--out` folder and reused for every target. If the field reaches a band that is not there, the dry run names it. If the download cannot be
made, make a table of the field instead.

**A table of one field**, from the 2MASS catalogue at IRSA. This sends the target's coordinates to IRSA: tell the user.
Take `RA` and `DEC` (degrees) from a light's header, and a radius in arcsec of 0.75 times the frame's diagonal in pixels
(from `NAXIS1`, `NAXIS2`) times `SCALE`, at most 3600 (IRSA's limit: for a field wider than that allows, say that the sky coordinates may be less
precise towards the edges). In `objstr` the `+` between the two numbers is a space; a southern declination
keeps its minus sign, as in `objstr=83.82+-5.39`:

```bash
curl -fsS -o field-TARGET.tbl "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query?catalog=fp_psc&spatial=cone&objstr=RA+DEC&radius=RADIUS&radunits=arcsec&outfmt=1&selcols=ra,dec,j_m"
```

Name the file for the target and do not write over one that exists. A good file starts with `\` lines and a column
header; IRSA reports an error, such as too large a radius, as text in the file while `curl` still succeeds.

## 6. Dry run

```bash
subexpert --lights LIGHTS --object "NAME" --flats FLATS --darks DARKS --bias BIAS \
    --catalogue stars --out masters --dry-run --json
```

With a field table, give its file to `--catalogue` in place of `stars`. It reads headers, writes nothing, and gives for each filter the number of lights, flats and darks that would be used, the
lights left out and why, the temporary disk the run needs and what is free in `--out`, and the memory. Check that the frame counts are what you expect and that the machine has the memory
(`free` says what there is). A `disk_warning` means the disk looks short: tell the user, and free space or give another `--out`; the run is not refused, and one that does fill the disk stops
and says so. The temporary files go in a `.stack-*` folder inside `--out`, removed when the run ends; a run that is killed
outright can leave one behind, which later runs name in `leftover_temporary` and never delete: ask the user before removing it, once no run is using it. The masters take 4 bytes a pixel
each.

It also gives `calibration_dates`: the first and last evening of the lights, bias, darks and each filter's flats, and the nearest and farthest number of days between them and the lights. Show the user
these dates. There is no age at which calibration frames stop being good; the user knows what has changed since. A master carries the date of one of its frames only, and `first` is null where no date
can be read.

Where it says `temperature_left_out`, some lights are not at the darks' temperature. Say how many, how many `--scale-darks` could try and whether there are bias frames, and that scaling across
temperatures has been tested only on simulated darks. Do not say scaling would recover them; it is the user's choice.

 It does not look at pixels, so it cannot say whether frames will
register or the field will solve.

### Choose the flats and show them, before stacking

This is a step of its own, finished before the run command: choose the flats of every range of lights, then write the
table below in a message to the user. A table given with the results comes too late, because the user can no longer
change the choice without stacking again. Flats are often combined or
taken on another night, so a light need not have flats of its own night.

The dry run's `flat_sets` lists what there is, and each filter's `light_ranges` what would be taken. Judge a set by:

- **What it was taken for.** A set's name, folders and file names often say the target or session it goes with. Flats
  of another target that share a folder are a separate set; do not mix them in without a reason.
- **The camera.** The same gain, offset, binning and readout mode, and a close `focus_position`. A very different one,
  or a focus temperature far from the lights', suggests the optical train changed.
- **Time.** The nearest set in date, and one taken after the lights of a session as readily as before. Flats headers
  often give no camera angle: ask the user if the camera, filters or focuser may have been taken off or turned in
  between.

Give your choice with `--flats-for NIGHT=SET` for each night that should not take the default, run the dry run again,
and make one table for each filter from that dry run's `light_ranges`:

| Lights (first to last file) | Dates | Count | Flats (first to last file) | Flat date | Count |
|---|---|---|---|---|---|

One row for each night of lights (nights in a row that take the same flats may share one), and one for each set of
flats it takes. Under the table, list every range's `not_taken` files and `missing_numbers`, so that no range reads as
whole when it is not. A run can leave out more frames than the dry run knew of (no registration, `max_fwhm`,
`min_weight`): afterwards, check `excluded` and the report's `light_ranges`, and give the table again if it changed. Say why you chose each set, and what you could not tell.

**Then stop.** End your turn with the tables, those notes, the settings you will use, and "Shall I stack with these?"
(with the question of step 3 too, if it is still open). The user checks the flats now, while a change costs nothing;
after the run a change means stacking again. Do not start the run in the same turn.

**Where the user has already said to go ahead without checking with them, or cannot be asked** (a scheduled or batch
job), do not stop. Save the tables and notes as `flats-table.md` in the project folder before the run command, then
run, and give the same tables again in your summary of the result. The file is what shows the user afterwards which
flats you meant to use before you used them.

## 7. Run

Run once the user has seen the flats table and said to go ahead (or, where step 6 says not to stop, once
`flats-table.md` is saved), with the same `--flats-for` flags as the dry run it came from.

```bash
subexpert --lights LIGHTS --object "NAME" --flats FLATS --darks DARKS --bias BIAS \
    --catalogue stars --out masters --json
```

Allow about 10 to 15 seconds a light for a 26-megapixel camera (some 25 minutes for 120 lights): use a long timeout or
run it in the background. Progress and the settings go to standard error with `--json`. Settings besides those chosen
in step 3:

- Satellite trails are looked for in every run. Where they matter, as in most work, add `--mask-trails` from the first
  run: it leaves out only the pixels of the trails found. (Without it, run again into a new `--out` folder and deliver
  that set.) `trails_passing` often fails a trail that is gone, because stars and
  structure lie along it: look at one or two with `subexpert-region` rather than rerunning to make them pass.
- Leave the rejection settings at their defaults unless the user asks; `--describe` lists them all.
- Each frame's `fwhm_px`, `eccentricity`, `relative_snr` and alignment `residual_px` are in the report. To leave bad frames out, set
  `--max-fwhm` or `--max-eccentricity`; `excluded` then says which and why.
- Undersampled stars (under 3 px wide) with 15 or more dithered frames may gain a little from drizzle: read
  `drizzle_advice` in the summary, and rerun with `--drizzle auto` (or a scale) if it advises more than 1.

## 8. Read the result

Standard output is one JSON object. Before saying the run went well, check:

- `astrometry.warning`: not null means the masters' sky coordinates need checking. The pixels are unaffected.
  `astrometry.n_matched` and `median_residual_arcsec` say how good the solve was.
- `excluded`: lights left out, with the reason. Report them.
- `outliers`: how many differences were listed and how many were `removed` from the masters. Report both (below).
- For each filter: `frames_used`; `rejected_fraction`, the share of pixels rejected; `median_noise`, on the masters' 0 to
  1 scale (times 65535 for ADU), which has no good or bad value by itself; `trails`, the trails found, and
  `trails_passing`, those shown to be gone from the master. A trail that does not pass means "look there", not proof that
  some is left, and none found does not prove there is none.
- `dark_warning` and `flat_warning`, where present (step 4).
- Star widths come in three measures that do not agree with each other: each frame's `fwhm_px` (in the report),
  `star_size.fwhm_px` (stars on the finished master) and `drizzle_advice.fwhm_px` (the typical frame). Compare only like
  with like. `subexpert-match` reports a fourth, on the masters it reads. The noise figures of matched files are lower
  because blurring correlates neighbouring pixels, not because anything was gained: do not quote them as depth.

Tell the user where the masters and the report are, and what was left out.

If you did not stop for a go-ahead, your summary contains the flats table itself; naming `flats-table.md` is not enough.

## 9. When the user asks what was done

Run the history first, even when you did the work yourself a moment ago, and answer from what it prints:

```bash
subexpert-history PROJECT            # every command, its settings, frames left out, warnings and notes
subexpert-history PROJECT --show ID  # one entry in full, for a detail the list does not show
```

It is the record of what ran. Your memory of the session does not hold earlier sessions, and can differ from what the
tool did (frames it left out, settings at their defaults). Say which parts of your answer are not in the history, such
as your reasons where no note was kept.

## Feedback

When the tool fails in a way that looks like its own fault, or the user wants something it does not do, offer to draft a
GitHub issue for them: <https://github.com/EtalonWorks-Support/Stacker/issues/new/choose> has a short form for a bug, a feature request and other feedback. Do not file one
without their word, and put no file paths, places or names of theirs in it that they have not agreed to.

## XISF

`subexpert`, `subexpert-masters` and `subexpert-stretch` read `.xisf` files; `subexpert-match` and `subexpert-region` do not. Add `--xisf` to `subexpert` or
`subexpert-masters` when the user will process the masters further in software that wants XISF: each master (and its
autocrop and drizzle images) is then also written as `.xisf` beside the FITS file, still linear, with 0 where no frame
covers. The variance, coverage and mask files stay FITS.

## A stretched copy to look at

When the images are for looking at, or the user wants to see a result, make a stretched copy. The linear masters stay as
they are, and everything measured is measured on them.

```bash
subexpert-stretch --image PROJECT/masters/NAME_Ha.fits --out PROJECT/stretched --json
```

Settings are worked out from the image, so run the defaults first and read the JSON:

- `black_clipped` fails: raise `--shadows` by 0.7, at most to 5.
- `bright_fraction` above 0.01, or the target's core is the subject: try `--curve asinh`. `bright_tail` of 3 or more says
  there are compact bright things, which stars alone can cause.
- A calmer background: `--target 0.125`; faint signal shows less.
- Several filters of one target whose relative brightness matters: give them together with `--link`; a faint filter may
  then look nearly empty.

## Exit statuses

| Status | Code | What to do |
| --: | :-- | :-- |
| 0 | `ok` | Read the result. |
| 1 | `internal` | Read the traceback on standard error; out of memory and cut-short files land here. |
| 2 | `usage` | Fix the command line. |
| 3 | `inputs` | The message names the problem: missing or mismatched calibration frames, too few lights, or an output that exists. |
| 4 | `astrometry` | Check the star table covers the field (a missing band is named with the command to get it) and that `RA`, `DEC`, `SCALE` are right. |
| 5 | `settings` | Fix the setting or the `--config` file. |
| 6 | `header` | A frame lacks a header; the message names both. Do not invent values without the user's say. |
| 7 | `io` | A file or folder cannot be read or written; check the path named. |

If an output exists, choose a new `--out` folder; delete old results only if the user asks.

## Limits to tell the user about

Monochrome cameras only; no blind solving; tested on one telescope and camera; see
<https://github.com/EtalonWorks-Support/Stacker/blob/main/docs/plate-solving.md> for how precise the sky coordinates can be expected to be.

## Listed outliers

A run writes `{object}_outliers.json`: what differs between frames and is not clearly a satellite trail, cosmic ray or
hot pixel. The `--json` summary gives the counts and the strongest five; read the file for the rest. The tool does not
identify anything: you decide. Look at `lineup` (a steady mover over three or more frames), `length_arcsec` and
`angle_deg` (a short streak), `near_star` (often only a seeing change), `significance`, `removed` and `in_stack`. By
default a listed item away from stars is removed from the master (that frame's pixels only). To change that, rerun into a
new `--out` with `--keep-flagged` (keep all), or `--keep-outlier ID` / `--remove-outlier ID`, once per item, or many at once as `{"keep_outliers": [...]}` in a `--config` file. A `lineup` is only a suggestion: a
group that stays at one place, or lies along the frame's edge, is usually a star. Ids under `long_streaks` are not in
`items`. `--flag-sigma` sets the sensitivity (higher lists fewer);
`--min-trail-length` (arcsec) sets from which length a trail is taken as a satellite's.

## Looking at a piece of an image

You cannot read FITS directly, and `subexpert-region` and `subexpert-match` read FITS only, so `subexpert-region --compare` does not work where the lights are XISF. `subexpert-region` writes a square of a frame or master as a PNG you can view, with
statistics as JSON. The square is 16 to 1024 px: there is no preview of a whole frame. Use it to check a master, or to look into a listed outlier before deciding about it:

```bash
subexpert-region --image masters/M_74_Lum.fits --pixel 2000 1500 --size 128 --out look --json
subexpert-region --report masters/M_74_report.json --item Lum-3-3833-2661 --compare --out look --json
```

- View the `picture` file (and `comparison`, the same sky from every frame; its panels are listed in order, the master
  first).
- **`region` statistics are of the extracted pixels only. `whole_image` statistics are of the whole image.** Never report
  one as the other; say which you are quoting.
- A `psf` with `fwhm_px` null means too few stars there; read its `reason`. Do not fill it from `whole_image`.
- Frame panels of a comparison are raw frames (ADU, not calibrated) resampled to the master's grid; the master is in
  ADU/65535.
- Write each look to a new `--out` folder, or to one that does not hold its files; nothing is overwritten.
- `std` and `robust_sigma` include galaxies, nebulae and stars. For noise quote `noise_from_variance` (a subexpert
  master), of the same block; the report's `median_noise` is a whole-image figure.
- A `psf` with a `caution` rests on few or disagreeing stars: say so, or take a larger `--size`. The default 64 px often
  holds too few stars; 512 or more usually holds enough.
- To compare a region with the image, use this tool's `region` and `whole_image`: the run report's own widths are measured
  differently.
- With `--item`, `region` is the box around the item, not the item: the item's own numbers are in `item`.

