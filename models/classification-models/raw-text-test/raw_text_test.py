"""Do the classifiers lose accuracy and confidence on SATP's full entries instead of the coders' summaries?

The classifiers were trained on the coders' summaries, which are trimmed copies of SATP's entries
(source lines, dates, spelled-out names and background sentences dropped). New SATP reports arrive as
full entries. This test codes the same held-out test incidents three ways and compares:

  summary   the coders' summary, as in training and the paper's test sets
  raw       SATP's full entry for the incident
  trimmed   SATP's entry trimmed by an LLM (Llama-3.3-70B), shown example pairs of entry and coder
            summary from training incidents and told to cut, not reword

Test incidents come from the production models' test splits (split_indices.json). Raw entries come from
the links between coded incidents and SATP entries made for the location labeling (satp-geocoding:
location-labeling/data/satp_links.csv and satp_entries.csv). Entries that hold more than one coded
incident are left out, since a full entry then describes more than the label covers.

    python raw_text_test.py --geocoding ~/Documents/gw-code-satp/satp-geocoding \
        --splits ~/Documents/gw-code-satp/data/satp-production-models/classifiers \
        --out ~/Documents/gw-code-satp/data/satp-raw-text-test [--server http://localhost:8000]

Needs the app's server running (maoist-conflict-monitor) and HF_TOKEN for the LLM. SATP's text and the
LLM's trims are cached in --out, outside the repository; only scores are written here (results/).
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import InferenceClient

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"
TASKS = {"perpetrator": ("perpetrator.csv", "perpetrator-2ep"),
         "action_type": ("action_type.csv", "action-type-2ep"),
         "target_type": ("target_type.csv", "target-type-2ep")}
LLM, PROVIDER = "meta-llama/Llama-3.3-70B-Instruct", "deepinfra"
N_EXAMPLES = 8
INSTRUCTIONS = (
    "You prepare reports from the South Asia Terrorism Portal (SATP) for coding, the way the project's "
    "coders did. Trim the report to the incident itself: keep the sentences that say who did what to whom, "
    "where, and with what result. Drop the news source (\"reports The Hindu\"), dates, spelled-out names "
    "where an abbreviation follows (keep the abbreviation), and background that is not about this incident. "
    "Cut, do not reword: every word you keep must come from the report. Answer with the trimmed report only.")


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def load_links(geocoding, clean):
    d = geocoding.expanduser() / "location-labeling" / "data"
    links = pd.read_csv(d / "satp_links.csv", keep_default_na=False)
    links = links[(links.entry_id != "") & (links.shared_entry.astype(str) != "True")]
    entries = pd.read_csv(d / "satp_entries.csv", keep_default_na=False).drop_duplicates(["month", "entry_id"])
    m = links.merge(entries, left_on=["entry_month", "entry_id"], right_on=["month", "entry_id"])
    m = m.drop_duplicates("incident_number").merge(clean[["incident_number", "incident_summary"]], on="incident_number")
    return m[["incident_number", "text", "incident_summary"]].rename(columns={"text": "raw"})


def test_incidents(splits, clean):
    """incident_number -> labels, for every task's test split, matched by summary text."""
    key = dict(zip(clean.incident_summary.map(norm), clean.incident_number))  # later rows win; same numbers
    out, test_ids = {}, set()
    for task, (f, folder) in TASKS.items():
        d = pd.read_csv(DATA / f)
        sp = json.loads((splits.expanduser() / folder / "split_indices.json").read_text())
        t = d.iloc[sp["test"]].copy()
        t["incident_number"] = t.incident_summary.map(norm).map(key)
        assert t.incident_number.notna().all(), task
        out[task] = t.set_index("incident_number")
        test_ids |= set(t.incident_number)
    return out, test_ids


def trim(client, examples, raw):
    msgs = [{"role": "system", "content": INSTRUCTIONS}]
    for r, s in examples:
        msgs += [{"role": "user", "content": r}, {"role": "assistant", "content": s}]
    msgs.append({"role": "user", "content": raw})
    out = client.chat_completion(messages=msgs, model=LLM, max_tokens=600, temperature=0)
    return out.choices[0].message.content.strip()


def classify(server, texts):
    res = []
    for i in range(0, len(texts), 50):
        r = requests.post(f"{server}/classify", json={"reports": texts[i:i + 50]}, timeout=900)
        r.raise_for_status()
        res += r.json()["results"]
    return res


THRESHOLDS = {"action_type": 0.5, "target_type": 0.4}  # the served models' (inference_config.json)


def confidence(task, probs):
    """Continuous confidence: actor, the top probability; action and target, the margin of the label
    closest to its threshold (the flag fires under 0.2, or when no label passes)."""
    if task == "perpetrator":
        return max(probs.values())
    t = THRESHOLDS[task]
    return min(abs(p - t) for p in probs.values())


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def score(task, truth, coded):
    """truth: DataFrame of test rows; coded: list of server codings, same order."""
    flags = sum(c[task]["low_confidence"] for c in coded) / len(coded)
    if task == "perpetrator":
        y, p = truth.perpetrator.tolist(), [c[task]["label"] for c in coded]
        per = {lab: f1(sum(a == lab == b for a, b in zip(y, p)), sum(b == lab != a for a, b in zip(y, p)),
                       sum(a == lab != b for a, b in zip(y, p))) for lab in set(y)}
        weighted = sum(per[lab] * y.count(lab) for lab in per) / len(y)
        return {"headline": weighted, "headline_name": "weighted F1", "macro_f1": sum(per.values()) / len(per),
                "all_right": sum(a == b for a, b in zip(y, p)) / len(y), "low_confidence": flags}
    labels = list(coded[0][task]["probabilities"])
    tp = fp = fn = 0
    per, right = [], 0
    for lab in labels:
        y = truth[lab].astype(int).tolist()
        p = [int(lab in c[task]["labels"]) for c in coded]
        t_, f_, n_ = (sum(a & b for a, b in zip(y, p)), sum((1 - a) & b for a, b in zip(y, p)),
                      sum(a & (1 - b) for a, b in zip(y, p)))
        tp, fp, fn = tp + t_, fp + f_, fn + n_
        if sum(y):
            per.append(f1(t_, f_, n_))
    for i, c in enumerate(coded):
        right += all(int(truth[lab].iloc[i]) == int(lab in c[task]["labels"]) for lab in labels)
    return {"headline": f1(tp, fp, fn), "headline_name": "micro F1", "macro_f1": sum(per) / len(per),
            "all_right": right / len(coded), "low_confidence": flags}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geocoding", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--batch", type=Path, help="coded.jsonl from the app's batch, as a reference (optional)")
    a = ap.parse_args()
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    # incident numbers are the same in every version; summaries differ in two incidents (code-satp #10), so
    # test rows are matched against both the frozen copy here (as trained) and the corrected one
    frozen = pd.read_csv(a.geocoding.expanduser().parent / "satp-death-counts" / "data" / "satp_clean.csv",
                         low_memory=False)
    clean = pd.read_csv(a.geocoding.expanduser() / "data" / "satp_clean.csv", low_memory=False)
    linked = load_links(a.geocoding, clean)
    tests, test_ids = test_incidents(a.splits, pd.concat([frozen, clean]))

    # few-shot examples: linked training incidents only (in no task's test split), one per length band
    pool = linked[~linked.incident_number.isin(test_ids)].copy()
    pool["n"] = pool.raw.str.len()
    pool = pool[pool.n.between(200, 1500)].sort_values("n")
    rng = random.Random(2026)
    bands = [b for b in (pool.iloc[i::N_EXAMPLES] for i in range(N_EXAMPLES))]
    examples = [tuple(b.iloc[rng.randrange(len(b))][["raw", "incident_summary"]]) for b in bands]
    (out / "examples.json").write_text(json.dumps([{"raw": r, "summary": s} for r, s in examples], indent=1))

    use = linked[linked.incident_number.isin(test_ids)].reset_index(drop=True)
    seen = pd.concat([t.incident_summary for t in tests.values()])
    seen = seen[~seen.index.duplicated()]
    use["incident_summary"] = use.incident_number.map(seen)
    print(f"linked test incidents: {len(use)}; few-shot examples: {len(examples)}")

    cache = out / "trimmed.json"
    trimmed = json.loads(cache.read_text()) if cache.exists() else {}
    client = InferenceClient(provider=PROVIDER, token=os.environ.get("HF_TOKEN"))
    for _, r in use.iterrows():
        k = str(r.incident_number)
        if k not in trimmed:
            trimmed[k] = trim(client, examples, r.raw)
            cache.write_text(json.dumps(trimmed, indent=1))
    use["trimmed"] = use.incident_number.astype(str).map(trimmed)

    coded = {}
    for cond in ("summary", "raw", "trimmed"):
        texts = (use.incident_summary if cond == "summary" else use[cond]).str.strip().tolist()
        coded[cond] = classify(a.server, texts)
    (out / "coded.json").write_text(json.dumps({c: dict(zip(use.incident_number.astype(str), v))
                                                for c, v in coded.items()}))

    rows, reports = [], []
    for task in TASKS:
        keep = use.incident_number.isin(tests[task].index)
        truth = tests[task].loc[use.incident_number[keep]]
        for cond in coded:
            c = [x for x, k in zip(coded[cond], keep) if k]
            rows.append({"task": task, "condition": cond, "incidents": int(keep.sum()), **score(task, truth, c)})
            conf = [confidence(task, x[task]["probabilities"]) for x in c]
            rows[-1].update({"confidence_mean": sum(conf) / len(conf),
                             "confidence_median": float(pd.Series(conf).median())})
            for n, x, v in zip(use.incident_number[keep], c, conf):
                reports.append({"task": task, "condition": cond, "incident_number": n, "confidence": round(v, 4),
                                "low_confidence": x[task]["low_confidence"]})
    # references: the full test sets (saved test predictions) and the 2017-2026 batch, same measures
    for task, (f, folder) in TASKS.items():
        tp = pd.read_csv(a.splits.expanduser() / folder / "test_predictions.csv")
        cols = [c for c in tp.columns if c.startswith("prob_")]
        for _, r in tp.iterrows():
            reports.append({"task": task, "condition": "full test set", "incident_number": None,
                            "confidence": round(confidence(task, {c[5:]: r[c] for c in cols}), 4)})
    if a.batch:
        for line in a.batch.expanduser().read_text().splitlines():
            c = json.loads(line)["coding"]
            for task in TASKS:
                reports.append({"task": task, "condition": "2017-2026 batch", "incident_number": None,
                                "confidence": round(confidence(task, c[task]["probabilities"]), 4),
                                "low_confidence": c[task]["low_confidence"]})
    res = pd.DataFrame(rows)
    lengths = {c: (use.incident_summary if c == "summary" else use[c]).str.len().median() for c in coded}
    res["median_chars"] = res.condition.map(lengths)
    (HERE / "results").mkdir(exist_ok=True)
    res.to_csv(HERE / "results" / "raw_text_test.csv", index=False)
    rep_df = pd.DataFrame(reports)
    rep_df.to_csv(HERE / "results" / "raw_text_test_reports.csv", index=False)
    print(rep_df.groupby(["task", "condition"]).confidence.describe(percentiles=[.1, .25, .5, .75])
          .round(3).to_string(), "\n")
    pd.set_option("display.width", 160)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
