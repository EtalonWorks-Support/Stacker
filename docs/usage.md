# Running a stack

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

`subexpert` calibrates one target's raw monochrome lights and stacks them into one linear master per filter, all on one common grid. It needs flats for each filter, darks of each exposure the lights use, bias frames (or [masters](calibration.md#calibration-masters) of them), and a table of the field's stars (below). It makes no network call:

```bash
# field-2mass.ecsv: the 2MASS stars of the field
subexpert --lights raw/light --object "My target" --flats raw/flat --darks raw/dark --bias raw/bias \
    --catalogue field-2mass.ecsv --out masters/
```

The star table is any table Astropy reads. The one meant for use is the [2MASS Point Source Catalog](https://irsa.ipac.caltech.edu/Missions/2mass.html) (`ra`, `dec`, `j_m` from IRSA, or `RAJ2000`, `DEJ2000`, `Jmag` as VizieR serves it); UCAC4 and Gaia DR3 columns are read too. Take a cone a little wider than the frame around the target. Or give `--catalogue` a folder of the all-sky bands (next), laid out as [`catalogue.py`](../src/subexpert/catalogue.py) describes: only the stars around the pointing are read from them.

## The star catalogue

The all-sky table comes in six bands of declination, each 30 degrees tall, because your latitude decides which of them you can ever image. Give the command your latitude (south negative) and it takes the bands that hold sky rising at least 20 degrees there (`--min-altitude` changes that), or name bands, or take the whole sky:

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

SubExpert reads every band the field reaches into, and names any that is missing, with the command that gets it (a dry run does this before any work). `subexpert-fetch` downloads from the [star catalogue release](https://github.com/EtalonWorks-Support/Stacker/releases/tag/star-catalog-v1) (version 1.0, about 1 GB for the whole sky, 3,000 stars per square degree at most), or from another list of bands given with `--url` and `--sha256`. The catalogue has its own version, which the run report records; SubExpert reads catalogue format 1 and says so plainly of any other. It keeps a file only if its SHA-256 matches, overwrites nothing, leaves no part file behind, and skips what is already there. A run that fails part way keeps the bands already checked, so that running it again takes only the rest. It takes `--json`, and exits 0, 5 (no usable address, checksum or place), 7 (a download or a file), 1 (anything unforeseen) or 2 (a bad command line). It is the only part of the package that uses the network.

## What a run writes

For each filter it writes the master (FITS, 0 to 1 scale, TAN WCS (with SIP distortion terms where the field is found curved), NaN where no frame covers), a `_variance.fits`, a `_coverage.fits` (frames surviving per pixel) and a `_mask.fits`, and one `_report.json` with each frame's weight and rejected fraction, the frames left out and why, and the astrometric residual. Nothing is overwritten.

The headers give the units (`BUNIT`), the summed exposure of the frames combined (`TOTALEXP`) and the software version (`SWCREATE`). The mask holds bits: 1, saturated in a frame covering the pixel; 2, replaced as a hot pixel in more than half of those frames; 4, masked as a satellite trail in a frame; 8, no frame left.

It also writes `{object}_outliers.json` ([differences between frames](trails-and-differences.md)) and adds to the [history](history.md).

## XISF

Lights, flats, darks, bias and ready-made calibration masters may be `.xisf` files wherever FITS files may be; their FITS keywords are read as a FITS header's are. A calibration master made by other software has to carry the camera headers the lights carry, as one in FITS does. Only single-file (monolithic) XISF is read, and of it only the first image, compressed or not, which must be monochrome. An `.xisf` file beside a FITS file of the same name (apart from the extension), whether found in a folder or named on the command line with it, is taken to be its copy and is passed over.

`--xisf`, on `subexpert` and `subexpert-masters`, also writes each master as XISF beside the FITS file, for further processing elsewhere. It does this for the master and its autocrop and drizzle images, and for calibration masters; the variance, coverage, mask and weight files stay FITS. The copy is linear, 32-bit float, unscaled, with the same keywords. Where no frame covers, it holds 0 in place of NaN. It states its range as 0 to 1; a few bright star cores of a master can be above 1, and they are written as they are. The copy of a master flat is scaled to lie within 0 to 1, and an XISF master flat given to a run is brought to a mean of 1.

`subexpert-stretch` reads XISF images too ([after stacking](after-stacking.md)). `subexpert-match` and `subexpert-region` read FITS only, so `subexpert-region --compare` does not work where the lights are XISF.

[All documentation](README.md)
