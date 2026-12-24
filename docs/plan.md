# psf-stack: project plan

The goal is an open-source, agent-first, filter-agnostic tool that turns raw frames into linear masters with their noise
measured and every setting recorded. `../README.md` describes what it does today.

## Order of work

1. **Additions from a survey of space-agency stacking tools.** Check that darks and bias match the lights in gain, offset
   and temperature; a per-pixel mask output for saturated and repaired pixels; standard header details (units, total
   exposure, software version).
2. **Satellite trails** (below).
3. **Plate solving without Gaia.** The released tool must not depend on Gaia data. 2MASS is the star table meant for
   use (UCAC4 tables are read too) and the tool's own matcher is kept: the header pointing is enough, so no solver dependency is added. Frames without a pointing
   are not solved.
4. **Filter agnostic.** No built-in list of filter names, no filter that must be present, and settings that do not assume
   broadband signal or a star-rich reference.
5. **Agent-first interface** (the principles in `../README.md`), then what a release needs.

## Satellite trails

The tool should remove trails completely, by outlier rejection where there are enough frames, or by masking them.

1. **Detect** trails in each registered frame, against the median of its filter's frames, and record per trail: end
   points, brightness, length and width.
2. **Mask** them with `--mask-trails`: a masked pixel takes no part in the combine.
3. **Verify** the stack: compare the pixels along every input's trails with those on both sides, in level and noise, for
   bright and dark residue, and report pass or fail per trail.

Pass marks for all three are set before results are seen. Open: trails shorter than about 200 px or fainter than the
frame's noise; a pixel that every frame has masked stays `NaN` with coverage 0.

## Known limitations for a release

- **No blind solving.** A run needs the pointing and pixel scale from the frame headers (`RA`, `DEC`, `SCALE`), to
  within about a quarter of the frame's width and 25 %, and `ANGLE` to register frames to one another. Frames without
  them fail. Any later blind solving is our own code or a
  permissively licensed library whose star data does not come from Gaia.
