# Stage 22 — DATA_AUDIT

**Audit date:** 2026-12-02
**Status:** PASS for offline video recognition audit
**Canonical dataset root:** `/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/own_libero_goal`

## Label and archive provenance

- Label file: `labels_all.csv`
- Label SHA-256: `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747`
- Label rows: 120 unique clip IDs.
- Source archive: `/home/dhqg/Downloads/full-20261202T053038Z-1-001.zip`
- Session reports are in `s1/BAO_CAO_S1_QUAY_LAI.md`, `s2/BAO_CAO_S2.md`, and `s3/BAO_CAO_S3.md` inside the canonical root.
- `file_front` and `file_chest` contain source MOV names or source-time strings rather than final MP4 names. The labels are joined to final MP4 units by canonical `clip_id` and `<clip_id>_<view>.mp4`.

## Dataset counts

- 120 labeled clip IDs.
- 240 final MP4 files: 120 tren and 120 ego.
- 10 goal classes; 12 labeled clips per goal.
- 3 sessions; 40 labeled clips per session.
- 4 clips per goal per session.
- 29.97 fps for all 240 files.
- H.264/yuv420p encoding confirmed; no unreadable file was found.
- 240/240 SHA-256 MP4 hashes are unique.
- First and midpoint frame reads succeeded for every MP4.
- All `valid` fields equal `1`.
- Duration range: 7.007–17.251 s.
- `t_on_s` range: 1.0–5.5 s; median 3.0 s.
- `t_end_s` range: 3.5–12.0 s; median 6.0 s.

## Session/view inventory

| Session | Clips | Tren | Ego | MP4 |
|---|---:|---:|---:|---:|
| s1 | 40 | 40 | 40 | 80 |
| s2 | 40 | 40 | 40 | 80 |
| s3 | 40 | 40 | 40 | 80 |

Representations:
- s1 ego: 608×1080
- s1 tren: 1920×1080
- s2 ego: 1920×1080
- s2 tren: 1920×1080 except s2_20 1080×1920
- s3 ego: 1920×1080 except s3_26 608×1080
- s3 tren: 1080×1920 except s3_26 1920×1080

## Goal mapping verification

The locally loaded LIBERO-Goal benchmark sentences match the candidate mapping. No label was relabeled.

| Human label | LIBERO task ID | Sentence |
|---|---:|---|
| G01 | 0 | open the middle drawer of the cabinet |
| G02 | 3 | open the top drawer and put the bowl inside |
| G03 | 8 | put the bowl on the plate |
| G04 | 1 | put the bowl on the stove |
| G05 | 4 | put the bowl on top of the cabinet |
| G06 | 6 | put the cream cheese in the bowl |
| G07 | 9 | put the wine bottle on the rack |
| G08 | 2 | put the wine bottle on top of the cabinet |
| G09 | 5 | push the plate to the front of the stove |
| G10 | 7 | turn on the stove |

## Integrity conclusion

**PASS.** The canonical 120-label/240-MP4 dataset is complete, balanced, readable and backed by one verified label hash. The offline experiment can proceed without relabeling or excluding clips.
