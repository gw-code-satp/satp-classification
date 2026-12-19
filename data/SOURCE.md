# Data sources

Frozen copies of the SATP coded data this paper's models read, as they were when the paper's results were computed. Source: <!-- commit -->satp-data `0d5214dd`<!-- /commit -->. These three files are the same in [satp-data](https://github.com/gw-code-satp/satp-data) today.

| File | Contents |
|---|---|
| `perpetrator.csv` | Incident number, coded perpetrator and incident summary |
| `action_type.csv` | Incident number, coded action types and incident summary |
| `target_type.csv` | Incident number, coded target types (with civilian subtypes) and incident summary |

The living version of the data is `satp-data`. To move this paper to newer data, run `python data/refresh_data.py` with a `satp-data` clone beside this repository, commit, and rerun what needs rerunning.

## Changes

- **satp-data `9ce4e074` (December 2026).** Fixed three bugs in the civilian-subtype columns of `target_type.csv` (high-caste/landowner 12 → 25 incidents, other civilian 947 → 857; issue #5), and brought in two corrected summaries (code-satp #10) in all three files. Both summaries are training rows in every task. The learning curves (issue #4) were run on the earlier copy, code-satp `b6611e6c`; they use none of the subtype columns, so the only difference for them is those two training texts. The split files' row numbers are unchanged.
- **satp-data `0d5214dd` (December 2026).** Each file now starts with `incident_number`, which joins to satp-data's `satp_clean.csv`. Nothing else changes; the models read only the summary and label columns, and the split files' row numbers are unchanged.
