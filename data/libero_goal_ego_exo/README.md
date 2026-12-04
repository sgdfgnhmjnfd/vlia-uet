# Ego–Exo LIBERO-Goal Human Video Dataset

Synchronized top-down (`exo`, file column `file_front`) and chest-mounted (`ego`, `file_chest`) recordings of people performing the 10 LIBERO-Goal manipulation tasks (`G01`–`G10`) on one shared tabletop. Every clip starts from the same object placement, so the first frame carries no goal information.

## Summary

- **Clips:** 160 dual-view recordings, 4 sessions × 40 clips (16 per goal), all `valid = 1`.
  - `s1`–`s3` (120 clips): one person, order randomized per session (`seed = 20261127`). These are the clips used by Stage 21A, Stage 22 and Stage 28.
  - `s4` (40 clips, filmed 03/12/2026): a different person (code `p4`). Filmed in **blocks** (each goal 4 times in a row: G01, G02, G04, G05, G06, G07, then G08, G09, G10, G03), not in shuffled order. Intended as a held-out person test, not yet used in any reported number.
- **Timing (all 160 clips, medians):** hands still before reaching (`tay_nghi_s`) 2.5 s; first contact (`t_on_s`) 3.0 s; disambiguation lag (`t_disamb_s − t_on_s`) 1.0 s, and 0 s on 70/160 clips (the 5 goals that are clear at first contact: `G01`, `G02`, `G06`, `G09`, `G10`). Bowl goals (`G03`–`G05`) and bottle goals (`G07`–`G08`) share their first contact and differ only by where the object goes.
- **Labels:** one annotator, 0.5 s grid, about ±0.5 s. Exo clips are cut from one long top-down file per session using the ego clip's file time, so the two views can differ by about ±1 s (s4 block 2: exo lags ego by 0.5–1 s).
- **Camera orientation differs between sessions** (rotate so the person is at the bottom): exo s1 180°, s2 none, s3 90° CW, s4 clips 01–24 90° CW and 25–40 none; ego s1 90° CCW, s2/s3 none, s4 clips 01–23 180°, s4_24 none, s4_25 90° CCW, s4_26–40 none. Retakes s2_20 and s3_26 have their own format (see `notes`).

## Columns in `labels.csv`

| Column | Description |
|---|---|
| `clip_id` | `{session}_{idx}_{goal}` |
| `session` | `s1`–`s4` |
| `goal` | LIBERO-Goal task id (`G01`–`G10`): the task the person does |
| `order_idx` | Index within the session |
| `file_front` | Top-down (`exo`) source file and time range |
| `file_chest` | Chest-mounted (`ego`) source file |
| `t_gaze_s` | Unused (empty) |
| `t_on_s` | First hand–object contact (s from clip start) |
| `t_disamb_s` | Time the goal becomes unambiguous |
| `t_end_s` | Task completed |
| `valid` | 1 for all released clips |
| `notes` | Free-text remarks (hesitations, retakes, camera format) |
| `tay_nghi_s` | Time the hands start to move (end of rest) |
| `cat_tu_s` | Cut point in the original ego file |
| `support_goal` | **Draft, pending supervisor approval.** LIBERO-Goal task a robot would do next to *help* (`ngoai_bo` = no matching task) |
| `support_action` | LIBERO-style instruction for `support_goal` |
| `support_chay_duoc_libero` | Can the support task run in simulation: `co` / `co_gan_dung` / `khong` |
| `support_tu_s` | When the robot may start helping (= `t_disamb_s`) |

The support columns are derived from the goal by the table in [`SUPPORT_ACTIONS.md`](SUPPORT_ACTIONS.md), not labelled per clip. `goal` keeps the original "robot does the same task as the person" label.

Raw videos are not in this repository (about 0.8 GB); ask the author for access.
