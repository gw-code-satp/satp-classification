"""Make and store the augmentation copies for the rare-category runs (issue #6), once, for every incident.

Two methods (action_type.csv and target_type.csv hold the same 9,921 summaries in the same order):

  backtranslation   one copy per incident: English -> Hindi, Urdu or Bengali (one language per incident, drawn
                    with a fixed seed) -> English, with NLLB-200 (600M), an open model pinned to one version,
                    sentence by sentence, beam search (deterministic). The SSRN runs used Google Translate's free
                    web service, which cannot be rerun; this replaces it (decided 19 Dec).
  paraphrase        five candidates per incident (CHANGED from one: in a 20-incident check only about 1 in 5
                    Flan-T5 paraphrases passed the SSRN similarity filter, 8 of 20 being word-for-word copies),
                    from Flan-T5-large with the SSRN prompt and sampling settings (temperature 0.7, top-p 0.9),
                    seeded per batch. CHANGED: the SSRN runs capped a paraphrase at 64 new tokens, which cut off
                    about half of them (summaries average about 65 tokens); here a paraphrase may run to 1.5 times
                    the original's length plus 20 tokens, at most 512. Can be split across GPUs with --shard.

Each copy is stored with its cosine similarity to the original (all-MiniLM-L6-v2 embeddings, mean-pooled, as the
SSRN filter used). experiments.rare_categories picks copies in each round from that round's training incidents only
(so no held-out incident's text reaches training); for paraphrases it takes an incident's first candidate with
similarity between 0.85 and 0.98 (the SSRN filter).

Output: data/augmented/<method>.csv (or <method>-<shard>.csv) with row, candidate, incident_number, source_sha1 (of
the original summary, checked when the copies are used), language (back-translation only), copy, similarity.
Written in chunks; a rerun continues where the last one stopped.

Run from models/classification-models/ (a GPU is advisable: about half an hour each on a V100):
  python -m experiments.augment --method backtranslation
  python -m experiments.augment --method paraphrase --shard 0 --shards 3     # and shards 1 and 2, on other GPUs
  python -m experiments.augment --method backtranslation --limit 20 --out /tmp/aug    # check on a few rows
"""

import argparse
import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

from .common import DATA, TEXT

TRANSLATOR = ("facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d")
PARAPHRASER = ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a")
EMBEDDER = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
LANGUAGES = {"hi": "hin_Deva", "ur": "urd_Arab", "bn": "ben_Beng"}   # NLLB's codes
ENGLISH = "eng_Latn"
SEED = 42
CHUNK = 256
CANDIDATES = {"backtranslation": 1, "paraphrase": 5}
PROMPT = ("Paraphrase the following incident summary without changing meaning, entities, actors, or event type. "
          "Use a neutral, report-like tone and do not add or remove facts.\n\nText: {text}\n\nParaphrase:")

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sentences(text):
    """Split a summary into sentences for translation (NLLB is trained on sentences). Splits after . ! or ?
    followed by a space and a capital letter or quote, except after common abbreviations and initials."""
    parts = re.split(r'(?<!\b[A-Z])(?<!\bNo)(?<!\bDr)(?<!\bMr)(?<!\bSt)(?<!\bvs)(?<=[.!?])\s+(?=["“A-Z])', text.strip())
    return [p for p in parts if p]


# --- models ----------------------------------------------------------------------------------------------------

def load_seq2seq(model_id, **tok_kwargs):
    repo, revision = model_id
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, **tok_kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo, revision=revision).to(DEVICE).eval()
    return tok, model


class Embedder:
    """all-MiniLM-L6-v2 as sentence-transformers uses it: mean of the token embeddings, normalised."""

    def __init__(self):
        repo, revision = EMBEDDER
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModel.from_pretrained(repo, revision=revision).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, texts):
        enc = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        out = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        v = (out * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(v, dim=1).cpu().numpy()

    def similarity(self, a, b):
        return (self(a) * self(b)).sum(axis=1)


@torch.no_grad()
def translate(tok, model, texts, source, target, batch=32):
    tok.src_lang = source
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=400).to(DEVICE)
        gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(target), num_beams=4,
                             max_new_tokens=int(enc["input_ids"].shape[1] * 2 + 20))
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def backtranslate(tok, model, texts, languages):
    """Each text through its own language and back, sentence by sentence; sentences of all texts that share a
    language are batched together."""
    result = [None] * len(texts)
    for lang in sorted(set(languages)):
        idx = [i for i, l in enumerate(languages) if l == lang]
        split = [sentences(texts[i]) for i in idx]
        flat = [s for parts in split for s in parts]
        there = translate(tok, model, flat, ENGLISH, LANGUAGES[lang])
        back = translate(tok, model, there, LANGUAGES[lang], ENGLISH)
        pos = 0
        for i, parts in zip(idx, split):
            result[i] = " ".join(back[pos:pos + len(parts)])
            pos += len(parts)
    return result


@torch.no_grad()
def paraphrase(tok, model, texts, rows, n, batch=8):
    """n sampled paraphrases per text, as a list of n-item lists. A batch that runs out of GPU memory is split in
    two and retried (down to one text). Each batch is seeded from its first row, so a rerun with the same shards
    makes the same batches and the same draws (on the same hardware and library versions). A split changes the
    draws for that batch, so it is logged; it should not happen at batch 8 on a 16 GB GPU."""
    out = []
    for i in range(0, len(texts), batch):
        out += _paraphrase_batch(tok, model, texts[i:i + batch], rows[i:i + batch], n)
    return out


def _paraphrase_batch(tok, model, chunk, rows, n):
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in chunk]
    prompts = [PROMPT.format(text=tok.decode(tok(t, add_special_tokens=False, truncation=True,
                                                   max_length=480)["input_ids"])) for t in chunk]
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        torch.manual_seed(SEED + int(rows[0]))
        gen = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.9, num_return_sequences=n,
                             max_new_tokens=min(512, int(1.5 * max(lengths)) + 20))
        flat = tok.batch_decode(gen, skip_special_tokens=True)
        return [flat[j:j + n] for j in range(0, len(flat), n)]
    except torch.OutOfMemoryError:
        if len(chunk) == 1:
            raise
        print(f"  out of memory on rows {rows[0]}-{rows[-1]}; splitting the batch", flush=True)
    # Retry outside the except block: inside it, the traceback keeps the failed attempt's tensors on the GPU.
    enc = gen = None
    torch.cuda.empty_cache()
    half = len(chunk) // 2
    return (_paraphrase_batch(tok, model, chunk[:half], rows[:half], n)
            + _paraphrase_batch(tok, model, chunk[half:], rows[half:], n))


# --- main ------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--method", choices=["backtranslation", "paraphrase"], required=True)
    ap.add_argument("--out", default=str(DATA / "augmented"), help="folder for <method>.csv (default data/augmented)")
    ap.add_argument("--limit", type=int, help="only the first N incidents (a check)")
    ap.add_argument("--shard", type=int, default=0, help="this job's share of the incidents (with --shards)")
    ap.add_argument("--shards", type=int, default=1, help="split the incidents into this many shares")
    a = ap.parse_args()
    n = CANDIDATES[a.method]

    source = pd.read_csv(DATA / "target_type.csv", usecols=["incident_number", TEXT])
    if a.limit:
        source = source.head(a.limit)
    rng = np.random.default_rng(SEED)
    languages = rng.choice(sorted(LANGUAGES), size=len(source))   # drawn for all rows, so --limit keeps them

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"{a.method}.csv" if a.shards == 1 else f"{a.method}-{a.shard}.csv")
    done = set(pd.read_csv(path)["row"]) if path.exists() else set()
    todo = [i for i in range(len(source)) if i % a.shards == a.shard and i not in done]
    print(f"{a.method}: {len(done)} done, {len(todo)} to go, on {DEVICE}", flush=True)
    if not todo:
        return

    if a.method == "backtranslation":
        tok, model = load_seq2seq(TRANSLATOR, src_lang=ENGLISH)
    else:
        tok, model = load_seq2seq(PARAPHRASER)
    embed = Embedder()

    start = time.time()
    for c in range(0, len(todo), CHUNK):
        rows = todo[c:c + CHUNK]
        texts = [str(source[TEXT].iloc[i]).strip() for i in rows]
        if a.method == "backtranslation":
            copies = [[c] for c in backtranslate(tok, model, texts, [languages[i] for i in rows])]
        else:
            copies = paraphrase(tok, model, texts, rows, n)
        long = [(r, j, t, c) for r, t, cs in zip(rows, texts, copies) for j, c in enumerate(cs)]
        table = pd.DataFrame({"row": [x[0] for x in long], "candidate": [x[1] for x in long],
                              "incident_number": source["incident_number"].iloc[[x[0] for x in long]]
                              .astype("Int64").values,
                              "source_sha1": [sha1(x[2]) for x in long],
                              "language": [languages[x[0]] for x in long] if a.method == "backtranslation" else "",
                              "copy": [x[3] for x in long],
                              "similarity": embed.similarity([x[2] for x in long], [x[3] for x in long]).round(4)})
        table.to_csv(path, mode="a", header=not path.exists(), index=False)
        finished = c + len(rows)   # not n, which is the number of candidates
        rate = finished / (time.time() - start)
        print(f"  {finished}/{len(todo)} ({rate:.1f} per second; about {(len(todo) - finished) / rate / 60:.0f} min left)",
              flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
