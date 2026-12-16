# Manual Polling CSV Import

Drop any `.csv` file in this directory to include custom polling data alongside the bundled and scraped polls.

## Required Columns

| Column | Example | Notes |
| --- | --- | --- |
| `election` | `presidential_r1` | One of `presidential_r1`, `presidential_r2`, `legislative_r1` |
| `pollster` | `Ifop` | Pollster name (aliases like `Ifop-Fiducial` are normalized automatically) |
| `fieldwork_start` | `2026-11-10` | ISO `YYYY-MM-DD` |
| `fieldwork_end` | `2026-11-12` | ISO `YYYY-MM-DD` |
| `sample_size` | `1200` | Integer sample size (`>= 200`) |
| `EXG`, `LFI`, `SOC_ECO`, `CEN`, `LR`, `RN`, `REC`, `DIV` | `14.5` or `0.145` | Percentages (`0-100`) or proportions (`0-1`); automatically normalized to sum to 1.0 |

Optional columns: `poll_id`, `methodology` (e.g. `online`, `phone`), `source`, `notes`.
