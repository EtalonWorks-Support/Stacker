# How SubExpert aligns frames

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

Before frames can be combined, each star has to land on the same pixel in every one of them. This page says how SubExpert does that, and where the method stops.

## In short

- One frame is chosen as the reference, and **every frame of every filter is matched to it**, so the masters of all filters share one pixel grid.
- Frames are matched **by the stars in them**, not by plate solving each frame.
- Each frame gets its own fit, **projective** when at least 20 stars match, which covers more than an affine one.
- Each frame is **resampled once**, straight onto the reference grid.
- A frame whose stars cannot be matched well enough is **left out**, and the report says why.

## 1. Finding the stars

Stars are found on calibrated frames, so after bias, dark, flat and hot pixel correction.

- The sky background is measured over a coarse mesh and subtracted.
- A lightly smoothed copy of the frame is searched for connected groups of pixels well above its noise.
- Each star's position is its **weighted centre**: the average position of the light around it, weighted by a soft circular window that is recentred and resized a few times. This places a star to a fraction of a pixel.
- Saturated stars are not used to align: a clipped, flat-topped star has a poorly defined centre.
- Detections much narrower than the frame's stars, such as cosmic rays and remaining hot pixels, are dropped.

Up to 2,000 of the brightest usable stars are kept from each frame.

## 2. Choosing the reference frame

SubExpert first finds the filter that shows the most stars, judging by a few frames of each. In that filter it takes the frame with the narrowest stars among those that show nearly as many stars as the richest one.

`--reference-filter NAME` picks the filter yourself. The frame is still chosen as above. The report names the reference filter and frame.

## 3. Matching a frame to the reference

First, a rough position:

- The camera angle in the two frames' `ANGLE` headers gives the rotation between them, so frames taken after a meridian flip match like any others. Both directions of rotation are tried.
- The shift is found by voting: every pairing of the brightest stars suggests an offset, and the offset suggested most often wins. This copes with large dithers and with pointing that drifted between nights.

Then the fit is refined in steps. In each step every reference star is paired with the nearest star in the frame, pairs that are too far apart are dropped, and the fit is calculated again from the rest. The allowed distance tightens from 12 pixels to 2. The first steps use an affine fit, and the later ones a projective fit when at least 20 stars match.

## 4. Affine and projective fits

An **affine** transformation can shift, rotate, scale and shear. Straight lines stay straight and parallel lines stay parallel.

A **projective** transformation does all of that and also allows the slight keystone shape you get when one image plane is tilted against another: parallel lines may converge. SubExpert uses it for the final match when at least 20 stars match, and an affine fit otherwise.

Each frame has its own fit, so a small difference in scale between filters, or between frames, is taken up too.

## 5. Resampling

The fit says where each pixel of the reference grid falls in the frame. The value there is interpolated from the surrounding frame pixels with a Lanczos-3 kernel.

- Each frame is resampled **once**, directly from its calibrated pixels. There is no intermediate rotated or shifted copy.
- A sharp kernel like this can leave dark rings around stars. Where its negative side would take away a large part of the value, SubExpert uses only the positive side instead.
- Where a frame does not cover the reference grid, it contributes nothing.
- Interpolation makes neighbouring pixels share some of their noise. This is true of any stacker that resamples.

With `--drizzle`, the drizzled master is built from the frames' own pixels using the same fits, instead of from the resampled frames.

## 6. When a frame does not fit

A frame is left out if it or the reference has too few stars, if fewer than 10 stars can be matched, or if the matched stars remain more than 1 pixel apart on average (root mean square). The report lists each such frame under `excluded` with the reason. A filter needs at least three frames that match, or the run stops.

For the frames that are used, the report records each fit as a 3 by 3 matrix (`transform`) that takes reference pixel positions to frame pixel positions, and its leftover error (`residual_px`): the root mean square distance, in pixels, between the matched stars after the fit. The project history keeps the same figure for every frame, and `subexpert-history` shows the range for each filter. The reference frame is fitted to itself, so its figure is 0 and it is left out of the range.

Most of this figure is usually the uncertainty of each star's measured centre, not a poor fit, so a frame of faint or bloated stars reads higher. Compare frames of the same filter. The figure changes no weight, limit or rejection.

## 7. Where plate solving comes in

Plate solving does **not** align the frames. It is used once, on the reference frame: its stars are matched to a star catalogue, so that the masters carry sky coordinates (WCS) in their headers. Where the field is found to be curved, the coordinates include distortion terms (SIP). A plate solution that is off affects those coordinates only, not the pixels.

## Limits

- **Curved distortion is not corrected between frames.** A projective fit keeps straight lines straight. Optical distortion curves them. It largely cancels when two frames point almost the same way, but less so after a large dither, a change of framing between nights or a meridian flip. Stars near the corners can then be matched less well than stars near the centre. We measured this on five targets taken with one telescope and camera: the error that a curved correction could have removed widened stars by less than 0.1 % in every part of the frame, so none is applied. Another telescope, a wider field or a much larger change of framing may behave differently.
- **The 1 pixel limit is an average** over the matched stars. It does not promise that every corner fits that well.
- **The masters keep the reference frame's distortion.** Distortion terms in the header describe it; the pixels are not straightened.
- Every light needs an `ANGLE` header, and all frames in a run must be the same size.
- SubExpert has been tested on one telescope and camera only.

[All documentation](README.md)
