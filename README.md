# EtalonWorks™ SubExpert: an agent-first calibration and stacking tool

> **Work in progress.** This is not released yet. Commands, settings, output formats and results may still change.

`subexpert` turns one target's raw frames into linear, calibrated masters, one per filter, from the command line. The design goal is to be **filter agnostic**: broadband, narrowband or any other filter. It is meant to be a tool that an AI agent can run unattended as well as a person can: efficient to call, cheap to read, and safe to retry.

**This is an early version.** The stacking works, but it has been tested on one telescope and camera only. The agent-first interface is partly built. Read the [limits](#limits-today) before relying on it.

## Why

- **Agents do unattended work.** Stacking is a long, repeatable job with a few real decisions. A tool driven by flags and files, with no windows to click, lets an agent do it, check the result and try again.
- **Fine control over stacking.** When masters feed measurements or training data, every setting that shaped a pixel should be chosen on purpose and recorded.
- **Linear output.** Masters stay linear, with their noise measured, for work that reads pixel values.

## Filter agnostic

Any filter a capture program names stacks the same way: there is no list of filter names and no filter that must be present, and each filter may have its own exposure length. Every filter is registered to one reference frame, the sharpest of the filter that shows the most stars; `--reference-filter` chooses another.

The rejection defaults were set on broadband data. Real narrowband sets have not yet been measured.

## What it does today

- Frames and calibration masters are read as FITS or XISF; masters can also be written as XISF ([XISF](docs/usage.md#xisf)).
- Master bias, dark and flats; calibration; hot-pixel correction; dark scaling when asked ([calibration](docs/calibration.md)).
- Star detection and registration to one reference frame for all filters, meridian flips included.
- Satellite trails recorded (masked with `--mask-trails`); differences between frames listed, and by default those away from stars left out of the master.
- Flux and sky matching, a choice of rejection (`noise-model`, `winsorized`, `none`), weighted combination.
- A WCS fitted to a local star table: 2MASS, UCAC4 or Gaia DR3. The header's pointing and pixel scale need only be roughly right; a solution the stars do not firmly support is refused.
- Darks and bias checked against the lights: gain, offset, binning, readout mode and sensor temperature.
- For each filter a master, a variance map, a coverage map and a pixel mask (FITS), and one JSON report with the inputs, the settings, each frame's weight and rejected fraction, and the frames left out and why.
- Settings from flags or a JSON file (`--config`); each run states every setting beside its default.
- Stacking makes no network call; nothing is overwritten; a run that fails leaves no image or report files (its history entry, and masters kept with `--cache`, stay).
- An exit status of its own for each kind of failure ([exit statuses](docs/agents.md)).

### Limits today

- Monochrome cameras only: lights with a `BAYERPAT` header are refused.
- Developed and tested on Linux. It has not been run on macOS or Windows.
- Raw frames of unsigned 16-bit counts; floating point frames, such as processed masters, are refused.
- Raw FITS or XISF frames with the headers the capture software wrote (`IMAGETYP`, `OBJECT`, `EXPOSURE`, `DATE-OBS`, `EGAIN`, and the pointing: `RA`, `DEC`, `SCALE`, `ANGLE`; `FILTER` where there is one). One exposure length per filter.
- Tested on one telescope and camera only. Plate solving has also been tested on simulated frames.
- Plate solving needs 20 matched stars, takes the pointing and scale from the headers (there is no blind solving), and **failed three of the four pass marks set for it**. A wrong solution affects the sky coordinates only, not the pixels. See [plate solving](docs/plate-solving.md).
- **The satellite trail check is not reliable yet.** On test data it reports "fail" for roughly a third to a half of the trails that are in fact gone. A "fail" means: look there.
- Memory and temporary disk can be large. With the default settings, 26 megapixel frames and four filters of 50 lights each need about 5 GB of memory and about 16 GB of temporary disk. That is one example, not a ceiling: disk use grows with the frame size, the number of filters and above all the number of lights in the largest filter, and much more with `--drizzle` or `--match-star-sizes`. Memory grows little with more frames. `--dry-run` estimates both for your data: have at least the estimated disk space free. On two large runs, of about 300 and 400 lights, we saw about 26 and 31 GB in use, less than the dry run's estimates of about 61 and 48 GB. Those were spot checks during the runs, not measured peaks, so plan by the estimate.

## Install

Python 3.11 or later. From a clone of this repository:

```bash
git clone https://github.com/EtalonWorks-Support/Stacker
cd Stacker
pip install .
```

or `uv tool install .`. Without cloning: `uv tool install git+https://github.com/EtalonWorks-Support/Stacker`. It needs NumPy, SciPy, Astropy, drizzle, and lz4 and zstandard for compressed XISF.

To update, run `git pull` in your clone, then `pip install .` or `uv tool install --reinstall .`, whichever you used. Without a clone:

```bash
uv tool install --reinstall git+https://github.com/EtalonWorks-Support/Stacker
```

An install made before XISF support was added needs to be updated this way to get lz4 and zstandard.

## First run

`subexpert` calibrates one target's raw monochrome lights and stacks them into one linear master per filter, all on one common grid. It needs flats for each filter, darks of each exposure the lights use, bias frames (or [masters](docs/calibration.md#calibration-masters) of them), and a table of the field's stars. It makes no network call:

```bash
# field-2mass.ecsv: the 2MASS stars of the field
subexpert --lights raw/light --object "My target" --flats raw/flat --darks raw/dark --bias raw/bias \
    --catalogue field-2mass.ecsv --out masters/
```

The star table is described in [Running a stack](docs/usage.md).

## Documentation

Start at the [documentation index](docs/README.md).

## Acknowledgement

This tool can use the 2MASS Point Source Catalog. This publication makes use of data products from the Two Micron All Sky Survey, which is a joint project of the University of Massachusetts and the Infrared Processing and Analysis Center/California Institute of Technology, funded by the National Aeronautics and Space Administration and the National Science Foundation. (Skrutskie et al. 2006, AJ 131, 1163.)

Thank you to Pleiades Astrophoto S.L. for creating the [XISF specification](https://pixinsight.com/doc/docs/XISF-1.0-spec/XISF-1.0-spec.html) and making it publicly available. SubExpert's XISF support is its own, written from that specification; Pleiades Astrophoto has not reviewed or endorsed it.

## Feedback, bugs and feature requests

[Open a GitHub issue](https://github.com/EtalonWorks-Support/Stacker/issues/new/choose): there is a short form for each.

## Open source

`subexpert` is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 EtalonWorks LLC (see [NOTICE](NOTICE)). The licence does not grant any right to the EtalonWorks name or logos. Contributions are accepted under the same licence.

**No software release yet.** There are no version tags or packages of SubExpert; install from the repository.

**Which licence covers what.** The code in this repository is under Apache 2.0. The star catalogue files published as the separate `star-catalog-v1` release are dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); they come from the public-domain 2MASS All-Sky Point Source Catalog, selected and repackaged by EtalonWorks LLC without endorsement by NASA or Caltech.

The tool needs no Gaia data. The table meant for use is the 2MASS Point Source Catalog. Apart from the Python standard library, the package imports only NumPy, SciPy, Astropy, drizzle, zstandard (all BSD-3) and lz4 (BSD).
