# Calibration

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

## Flats

Give the flats of as many nights as you have. By default each filter gets one flat, combined from all of them. `--nightly-flats` divides each light by its own night's flat instead; a night without flats of its own takes the combined flat, and a warning (also `flat_warning` in the report) names those nights. A night runs from noon to noon by `DATE-LOC`, or by `DATE-OBS` (UTC) without it. A night with fewer than three flats counts as having none while another has three. A light with no readable time, and every light of a filter that has a flat without one, takes the combined flat. The report gives each frame's `flat_night` (none: the combined flat); with `--nightly-flats`, a dry run says which flat each night takes.

**Matching flats to lights.** A dry run with `--json` reports what there is to match them by. `flat_sets` lists every set of flats: the night it was taken, its folders, the first and last file of each filter, and the focus position, temperatures and camera settings from the headers. A night's flats are one set, named by its date, unless their file names tell two sets of one filter apart, and each is then named by the date and the name (`2026-09-09/M 31`). Each filter's `light_ranges` gives for every night of lights the first and last file, the camera's angle and focus, and the files of the flats it would take. `not_taken` names files that lie inside a range (by capture time) without being part of it, and `missing_numbers` the frame numbers no file has. `--flats-for 2026-09-07=2026-10-14` gives the lights of one night the flats of a set you name, whether or not they share a night; `SET+SET` combines sets, `Ha:NIGHT=SET` speaks for one filter, and the flag may be given again. A night not named takes what it would have without it. The report keeps the `light_ranges` of the run.

**When the frames were taken.** The dry run, the report and the project history give `calibration_dates`: the first and last evening of the lights, the bias, the darks and each filter's flats, and for each kind of calibration the nearest and farthest number of days from the lights. No age is called too old. A frame without a readable date is counted as `undated`, and a master carries the date of one of its frames only (`from_master`). A filter with no flats stops the run, and the message lists the flat sets there are; another filter's flats are never taken in their place.

## Master cache and camera checks

With `--cache folder` the master bias, darks and flats are kept there, and a later run reads them in place of building them, which with tens of calibration frames saves a minute or more. A master is rebuilt when any of its frames differs in path, size or time of change, or when the code that builds it or NumPy changes. The folder is never cleared by the tool.

A run is refused when the darks or bias differ from the lights in gain, offset, binning or readout mode. A light whose sensor temperature is more than `temperature_tolerance` from the darks' is left out, with the reason in the report, and a run that loses every light of a filter this way is refused. A camera header that no frame carries is not checked; one that only some frames carry counts as a difference. The temperature is listed as not checked when the darks or any light lack it. The report says which headers were checked. A run also needs a dark of the lights' exposure, unless it may [scale one](#darks-of-another-exposure-or-temperature). Where lights are left out for their temperature, the run says how many [dark scaling](#darks-of-another-exposure-or-temperature) could try (those within 10 C of the darks) and whether it has the bias frames that needs (`temperature_left_out`). Scaling across temperatures has been tested only on simulated darks.

## Calibration masters

`subexpert-masters` builds the master bias, darks and flats on their own, without any lights, to stack with later:

```bash
subexpert-masters --bias raw/bias --darks raw/dark --flats raw/flat --out calibration/
subexpert --lights raw/light --object "My target" --flats calibration --darks calibration --bias calibration \
    --catalogue stars/ --out masters/
```

It writes `master_bias.fits`, one `master_dark_{exposure}s.fits` for each exposure and one `master_flat_{filter}.fits` for each filter (with `--nightly-flats`, one for each filter and night). Each records the camera settings, temperature, exposure, filter and date of its frames, so a later run checks them against the lights as it checks raw frames. A run takes a master wherever it takes the raw frames of one set, and gives the same pixels; it refuses a set given both ways. With master flats and darks, `--bias` is not needed, unless darks are scaled. Flats need the bias, raw or master. `--describe` prints the interface and `--json` the result.

## Darks of another exposure or temperature

Without a dark of the lights' exposure a run stops, and a light whose sensor was at another temperature than the darks is left out. `--scale-darks` calibrates such lights anyway: the dark's current, what it holds above the bias, is multiplied by one factor for each light and subtracted along with the bias. Scaling needs the bias, raw or master, taken at a dark's temperature. Gain, offset, binning and readout mode must still match.

- A dark of the light's own exposure and temperature is always used as it is.
- Otherwise a dark at the light's temperature comes before one that is not; then one of the light's exposure, else the nearest longer one, else the longest.
- The factor is measured on the light itself, on the sensor's hot pixels against their neighbours, so it takes in exposure and temperature together. A sensor with too few hot pixels gives no measurement: the ratio of the exposures is used, and a light at another temperature than the dark stops the run.
- A light more than 10 °C from every dark is left out.

The report records each frame's `dark_exposure_s`, `dark_factor` and `dark_factor_from` (`hot pixels`, `exposure ratio` or `not scaled`), and the master's header `DARKSCL` (the median factor), `DARKSRC` (the exposure of most of the darks scaled) and `DARKHOW` (where the factors came from). A `dark_warning`, also printed, says when darks were scaled up from a shorter exposure, the factor fell outside 0.5 to 2, a light was more than 5 °C from its dark, or the factor could not be measured.

What has been checked: on one cooled monochrome camera, darks of 120, 150, 240 and 300 s scaled to 180 s came within 0.05 ADU of the real 180 s dark at the median. Temperature differences have been checked only on simulated darks. Scaling does not account for amplifier glow, which need not grow as the hot pixels do, and it adds the scaled dark's noise; darks of the lights' own exposure and temperature remain the better choice, above all for measurement work.

[All documentation](README.md)
