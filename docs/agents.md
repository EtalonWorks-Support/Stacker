# Using SubExpert from an AI agent

> **Work in progress.** SubExpert is not released yet. Commands, settings, output formats and results may still change.

```bash
subexpert --describe             # inputs, settings, outputs and exit statuses as JSON; no other argument needed
subexpert ... --dry-run --json   # the checks a run makes, what it would write, the temporary disk it needs
subexpert ... --json             # one JSON object on standard output; progress on standard error
```

With `--json` a success is `{"status": "ok", ...}`: for each filter the master's path, the frames used, the mean rejected fraction, the master's median noise (0 to 1 scale) and its satellite trail counts, then the listed differences between frames (`outliers`: counts, how many were removed, and the five strongest), then the astrometry (with its `warning`), the lights left out and the report's path. With `--xisf`, each filter also has `xisf`, the paths of the XISF copies. A dry run adds `"dry_run": true` and lists frames, outputs, `temporary_disk_bytes`, `free_disk_bytes` (what is free in `--out`) and `peak_memory_bytes` instead, with `disk_warning` when the disk looks short (a warning only; a run that fills the disk stops with an `io` error saying what was needed and free) and `leftover_temporary` when a killed run left a `.stack-*` folder there (never deleted). The memory is an estimate fitted to measured runs. A failure is `{"status": "error", "code": ..., "message": ...}`, and the exit status says which kind it was, with or without `--json`:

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

A dry run writes nothing, not even the output folder, and does not look at pixels, so it cannot say whether frames will register or the field will plate-solve.

## The skill file

[`plugin/skills/subexpert/SKILL.md`](../plugin/skills/subexpert/SKILL.md) is a skill file that tells an AI agent how to use these tools: the calibration masters, what to ask you first, when scaled darks deserve a warning, and how to read the result. It is a work in progress, as the tools are.

[All documentation](README.md)
