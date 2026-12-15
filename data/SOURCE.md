# Data sources

Frozen copies of the SATP coded data this paper's models read, as they were when the paper's results were computed. Source: <!-- commit -->code-satp `b6611e6c` (main)<!-- /commit -->. These three files are the same in [satp-data](https://github.com/gw-code-satp/satp-data) today.

| File | Contents |
|---|---|
| `perpetrator.csv` | Incident summaries with the coded perpetrator |
| `action_type.csv` | Incident summaries with the coded action types |
| `target_type.csv` | Incident summaries with the coded target types |

The living version of the data is `satp-data`. To move this paper to newer data, run `python data/refresh_data.py` with a `satp-data` clone beside this repository, commit, and rerun what needs rerunning.
