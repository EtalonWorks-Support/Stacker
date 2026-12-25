# Satellite trails and differences between frames

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

## Satellite trails

Trails are a common problem, and the aim is to remove them completely, with no artifacts.

- **Found.** In each filter, every registered frame is compared with the median of the frames, where stars and the target largely cancel, and straight lines in the difference are measured.
- **Recorded.** The report gives each frame's trails: end points in the master's pixels and in the frame's own, length, width and peak brightness (in units of the frame's noise).
- **Masked.** With `--mask-trails` a trail's pixels are left out of the combine, around bright stars too. The mask file marks them (bit 4). Without it, rejection alone removes trails, and on bright signal a trail can survive.
- **Checked.** The recorded positions are compared with each master: in every 256 px of a trail, the level and noise along it against the two sides. The report says pass or fail for each trail, masked or not. Stars and structure in the sky along a trail can fail it although the trail is gone: a fail means "look here", not proof of residue.

With only a handful of frames the noise part of the check can fail although the trail is gone: leaving a frame out raises the noise along the trail.

A trail must be a few times the frame's noise, about 200 px long to be found by the trail search, and at least `min_trail_length` long to count as a satellite's. A fainter one is left to rejection.

## Differences between frames, and small stacks

A few frames are enough: a filter needs three. Where `min_weight` alone would leave fewer, the heaviest of the light frames stay, with a warning.

A satellite trail is told from a moving object's by its length. A trail of at least `min_trail_length` (90 arcsec; the run prints it in pixels) is a satellite's. Everything else that stands above the other frames by `flag_sigma` and is not clearly a cosmic ray (too sharp to be starlight) or a hot pixel is listed in `{object}_outliers.json`, strongest first, for you or your agent to judge. The tool does not say what an item is. Each has:

- an `id`, the frame, the mid-exposure time, its place on the master and on the frame, and RA and Dec;
- size, length, elongation, angle, brightness, significance and likeness to a star;
- the distance to the nearest star of the field, and `near_star`: within three star widths of a star, or of a place that is saturated or stands far above the sky in most frames (a bright galaxy or nebula), or at a star or knot of most frames that is at least a fifth as high as the item: seeing changes show in all these places and whether it touches the edge of the data (its length is then only the part seen);
- `lineup`: items of other frames of the same filter that sit where one object at a steady rate would be, with the rate and direction (three frames or more; only each filter's 300 strongest items away from stars are tried, and the list says how many were not);
- `in_stack`: `yes`, `no` or `partly`, whether its pixels are in the master.

**A listed item away from stars is removed from the master by default**: its pixels in that frame are left out, and the rest of the frame counts as usual. An item seen in one frame is usually not what a picture or a measurement is after. Removal never takes a pixel's last frame, and where it leaves two frames or fewer, rejection leaves them in. A streak long enough to count as a satellite that the trail search did not find is removed the same way; it is not a list item, but `long_streaks` gives its id, which `--keep-outlier` takes. Items near a star (mostly seeing changes) are left to rejection. `--keep-flagged` leaves every listed item in; `--keep-outlier ID` keeps one and `--remove-outlier ID` takes one out (also near a star). Both can be given more than once, or as `keep_outliers` and `remove_outliers` lists in the config file; write the rerun to a new folder. Each item says `removed` and `in_stack`. To measure a mover, use the single frames.

Objects fainter than the noise, or moving less than about a star width between frames, can be missed. There is no track and stack. `--no-flag-outliers` turns the list off.

[All documentation](index.md)
