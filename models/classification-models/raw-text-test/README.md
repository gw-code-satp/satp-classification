# Raw SATP text vs. the coders' summaries

Do the classifiers, trained on the coders' summaries, lose accuracy or confidence on SATP's full entries? `raw_text_test.py` codes the same held-out test incidents three ways (the coders' summary, SATP's full entry, and the entry trimmed by Llama-3.3-70B with eight example pairs of entry and coder summary from training incidents) through the Maoist Conflict Monitor's server, and compares scores, low-confidence flags and a continuous confidence measure (actor: top probability; action and target: distance of the label closest to its threshold).

Run on 14 December 2026 with the production models (`gw-code-satp/satp-conflibert-*`): 449 test incidents with a linked SATP entry that covers only that incident (197 actor, 192 action, 190 target), from the links made for location labeling in `satp-geocoding`.

| | Summary | Raw entry | Llama-trimmed |
|---|---|---|---|
| Actor, weighted F1 | 0.935 | 0.925 | 0.932 |
| Action, micro F1 | 0.938 | 0.921 | 0.914 |
| Target, micro F1 | 0.854 | 0.831 | 0.843 |
| Actor / action / target flagged | 3.6% / 6.8% / 14.7% | 5.6% / 6.8% / 21.1% | 5.6% / 7.8% / 19.5% |
| Median characters | 319 | 596 | 321 |

Raw text costs one to two points of F1 and raises the target flags; trimming recovers little. On the 2017–2026 scraped entries, the much lower confidence comes mostly from entries that are not incidents (no action label passes for 16%; the rest are flagged at about test-set rates). See `gw-code-satp/satp-data` issue #7 on a relevance filter.

Results: `results/raw_text_test.csv` (scores by task and condition) and `results/raw_text_test_reports.csv` (one row per report: confidence and flag, with the full test sets and the 2017–2026 batch as references). SATP's text, the trims and the few-shot examples are cached outside the repository (`--out`) and not published.
