# Release necessity matrix

| Asset group | Main branch/LFS state | Needed for Phase B/0/1 | Decision |
|---|---|---:|---|
| Active source and task registration | present in main | yes | use main branch |
| PhysicalSafeLower USD | restored from main LFS | yes | restored |
| Stability reference checkpoint | restored from main LFS | yes | restored |
| Historical CSV/debug logs | present in main | yes | use main branch |
| Real-grasp calibration and old server archive | not needed for Phase B/0/1 | no | defer to Phase 2; do not download now |
| ATEC/external reference material | not needed for Phase B/0/1 | no | defer to Phase 3 |

The Release server-snapshot-202608180818 is therefore not required for the current migration and is intentionally not downloaded or extracted.
