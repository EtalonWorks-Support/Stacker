# The history of your processing

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

Every command that works on your frames or masters records what it did in `subexpert-history.jsonl`, one line when it starts and one when it ends, and only ever adds to it: you can go back and see how a dataset was processed. An entry holds the time, the tool's version, the command line, the settings with their default or chosen values, the frames used, the alignment residual of each light stacked, the lights left out and why, which flats went with which night's lights, the files written, the warnings, and whether it finished, failed or was stopped. A command that was killed shows as one that did not finish. `--note TEXT` (again for more) keeps why something was done: that the images are for measurement, or why flats of another night were taken.

The history of a command is the nearest one in its output folder or above it, or a new one in the output folder. For a project with several output folders, give `--project FOLDER` the first time; later commands writing inside it find it. `--dry-run` changes nothing and records nothing, and neither does fetching the star catalogue. A history in your home folder is not taken up by the folders below it.

```bash
subexpert-history my-project                 # every entry, oldest first
subexpert-history my-project --show ID       # one entry in full
subexpert-history my-project --json          # all of them, for a program
subexpert-history my-project --add-note "Flats of 2026-10-02: the nearest set."
```

[All documentation](README.md)
