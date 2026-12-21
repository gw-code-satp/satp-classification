"""Shared settings and helpers for the reruns (issues #1, #4 and #6 in gw-code-satp/satp-classification).

One place for: the tasks and their labels, the models, the frozen splits in data/splits/, and one training
function that every rerun uses. Settings that differ from the January 2026 (SSRN) runs are marked CHANGED.
"""

import gc
import hashlib
import json
import math
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report, f1_score,
                             hamming_loss)
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, PrinterCallback,
                          PreTrainedTokenizerFast, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)

CODE = Path(__file__).resolve().parents[1]   # models/classification-models
ROOT = CODE.parents[1]                       # the repository
DATA = ROOT / "data"
SPLITS = DATA / "splits"
PAPER_RESULTS = ROOT / "papers" / "classification" / "results"

TEXT = "incident_summary"

# --- tasks -----------------------------------------------------------------------------------------------------

TASKS = {
    "perpetrator": {
        "file": "perpetrator.csv",
        "kind": "single",                    # one class per incident
        "labels": ["Maoist", "Security", "Unknown"],
        "label_column": "perpetrator",
        "select_on": "f1_weighted",          # validation metric that picks the best epoch (as in the paper)
    },
    "action-type": {
        "file": "action_type.csv",
        "kind": "multi",                     # any number of labels per incident
        "labels": ["armed_assault", "arrest", "bombing", "infrastructure", "surrender", "seizure", "abduction"],
        "select_on": "micro_f1",
        "exclusive_label": None,
    },
    "target-type": {
        "file": "target_type.csv",
        "kind": "multi",
        # NGOs (7 incidents) were dropped from the models in the paper
        "labels": ["civilians", "maoist", "government_officials", "security", "private_property", "mining_company",
                   "government_infrastructure", "non_maoist_armed_group", "no_target"],
        "select_on": "micro_f1",
        # The paper's target-type learning curves switched "no target" off whenever another target was predicted
        "exclusive_label": "no_target",
    },
    # Rare categories (#6): the nine target types plus the seven civilian subtypes (#5) in one model, the main
    # specification; trained and scored only by cross-validation (experiments/rare_categories.py)
    "target-type-16": {
        "file": "target_type.csv",
        "kind": "multi",
        "labels": ["civilians", "maoist", "government_officials", "security", "private_property", "mining_company",
                   "government_infrastructure", "non_maoist_armed_group", "no_target",
                   "former_maoist", "high_caste_landowner", "police_informer", "businessman", "aspiring_politician",
                   "other_elite", "other_civilian"],
        "select_on": "ap_macro",
        "exclusive_label": "no_target",
    },
    # The comparison specification: the seven subtypes only, trained and scored on incidents coded with a
    # civilian target (the "rows" rule is applied by experiments/rare_categories.py)
    "civilian-subtypes": {
        "file": "target_type.csv",
        "kind": "multi",
        "labels": ["former_maoist", "high_caste_landowner", "police_informer", "businessman", "aspiring_politician",
                   "other_elite", "other_civilian"],
        "select_on": "ap_macro",
        "exclusive_label": None,
        "rows": ("civilians", 1),
    },
}

# --- models ----------------------------------------------------------------------------------------------------

# Short name -> (Hugging Face repository, exact version). Pinning the version means a later upload to a
# repository cannot change the results. BERT and DistilBERT have moved to these names since the paper's runs
# ("bert-base-cased", "distilbert-base-cased"); the old names point to the same repositories.
MODELS = {
    "bert": ("google-bert/bert-base-cased", "cd5ef92a9fb2f889e972770a36d4ed042daf221e"),
    # ConfliBERT pretrained from scratch with its own vocabulary: the paper's and the Monitor's model
    "conflibert": ("snowood1/ConfliBERT-scr-cased", "ee6f9a95eddb30b375d79855bbe6a75262973a84"),
    # ConfliBERT as BERT-base-cased further pretrained on conflict text: the like-for-like partner of
    # BERT, as ConfliBERT-2 is of ModernBERT (there is no from-scratch ConfliBERT-2)
    "conflibert-cont": ("snowood1/ConfliBERT-cont-cased", "403596ab1f479c6d2a226015904dc1e65ce2df02"),
    "modernbert": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"),
    # ModernBERT further pretrained on conflict text; same tokenizer as ModernBERT
    "conflibert2": ("eventdata-utd/ConfliBERT-2-base", "2587ab0befc30333d49d6249bb34a2674de1a442"),
    "roberta": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
    "distilbert": ("distilbert/distilbert-base-cased", "6ea81172465e8b0ad3fddeed32b986cdcdcffcf0"),
    # The main branch has only an old-format weights file that current PyTorch refuses to open; Hugging Face's
    # conversion bot posted the same weights in safetensors format as pull request 1, which we load.
    "xlnet": ("xlnet/xlnet-base-cased", "364e6ee6c9d8bd3b6f63a852cfd4fdc1d22d3674"),
    # Added December 2026 at a reviewer-style suggestion: disentangled attention and ELECTRA-style pretraining make
    # it the usual strongest base-size encoder for fine-tuned classification. Base size, like the others
    "deberta": ("microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"),
}
SMOKE_MODEL = ("prajjwal1/bert-tiny", None)   # a 4M-parameter BERT for checking the code on a laptop

# --- training settings -----------------------------------------------------------------------------------------

TRAINING = {
    "epochs": 5,             # CHANGED from 2; the learning rate decays linearly to 0 over all 5
    "patience": 2,           # NEW: stop after 2 epochs without a better validation score
    "min_epochs": 5,         # NEW: never stop before epoch 5. Small multi-label runs can sit at a micro F1 of
                             # exactly 0 for a few epochs (no label's probability above 0.5 yet) while still
                             # learning; without this, patience ended 15 of 80 such runs at epoch 3
    "learning_rate": 2e-5,   # CHANGED for perpetrator only (its notebook used the 5e-5 default)
    "weight_decay": 0.01,    # CHANGED for perpetrator only (its notebook used 0)
    "batch_size": 16,        # CHANGED for perpetrator only (32)
    "accumulation": 1,       # if a run runs out of GPU memory it is retried with 2: half-size batches whose
                             # gradients are added in pairs, so each update still sees 16 incidents
    "max_length": 512,       # CHANGED for perpetrator only (128, which cut 11% of summaries short)
    "threshold": 0.5,        # multi-label: a label is predicted when its probability is above this
}


# --- data and splits -------------------------------------------------------------------------------------------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_task(task):
    """The task's data file, indexed by row number in that file. Perpetrator rows are cleaned as in the paper:
    rows missing text or label and exact duplicates (same text and label) are dropped; text is stripped."""
    t = TASKS[task]
    df = pd.read_csv(DATA / t["file"])
    if t["kind"] == "single":
        df = df[[TEXT, t["label_column"]]].dropna()
        df = df.drop_duplicates(subset=[TEXT, t["label_column"]])
        df[TEXT] = df[TEXT].str.strip()
    else:
        df = df[[TEXT] + t["labels"]]
    return df


def load_split(task):
    """Rows of the task's data file in train, validation and test (data/splits/<task>.json, made by splits.py).
    Stops if the data file has changed since the split was made, since the row numbers would then be wrong."""
    split = json.loads((SPLITS / f"{task}.json").read_text())
    if sha256(DATA / TASKS[task]["file"]) != split["data_sha256"]:
        raise SystemExit(f"data/{TASKS[task]['file']} has changed since data/splits/{task}.json was made; "
                         "the stored row numbers no longer match. Stopping.")
    return split


@contextmanager
def numpy_seed(seed):
    """Seed NumPy's global generator for the block, then restore it. Needed because scikit-multilearn's
    IterativeStratification ignores its random_state argument and draws from the global generator."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


# --- datasets --------------------------------------------------------------------------------------------------

class TextDataset(Dataset):
    """Texts tokenized once, without padding. Each batch is padded to its longest text by the collator
    (CHANGED: the paper's runs padded every text to the maximum length)."""

    def __init__(self, texts, targets, tokenizer, max_length, kind):
        self.encodings = tokenizer(list(texts), truncation=True, max_length=max_length)
        # Plain Python numbers: the collator turns them into a tensor (integers for single-label classes,
        # floats for multi-label 0/1 vectors, as each loss expects)
        self.targets = [int(y) for y in targets] if kind == "single" else [[float(v) for v in y] for y in targets]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = self.targets[i]
        return item


def targets(df, task):
    t = TASKS[task]
    if t["kind"] == "single":
        index = {l: i for i, l in enumerate(t["labels"])}
        return df[t["label_column"]].map(index).to_numpy()
    return df[t["labels"]].to_numpy().astype(np.float32)


# --- probabilities, decisions and metrics ----------------------------------------------------------------------

def probabilities(logits, task):
    if isinstance(logits, tuple):   # some models return extra outputs after the logits
        logits = logits[0]
    logits = torch.tensor(logits, dtype=torch.float32)
    if TASKS[task]["kind"] == "single":
        return torch.softmax(logits, dim=1).numpy()
    return torch.sigmoid(logits).numpy()


def decide(probs, task, threshold=TRAINING["threshold"]):
    """Predicted labels from probabilities: the most probable class (single), or every label above the
    threshold (multi), with the task's exclusive label switched off when any other label is on."""
    t = TASKS[task]
    if t["kind"] == "single":
        return probs.argmax(axis=1)
    pred = (probs > threshold).astype(int)
    if t.get("exclusive_label"):
        j = t["labels"].index(t["exclusive_label"])
        others = np.delete(pred, j, axis=1).sum(axis=1) > 0
        pred[others, j] = 0
    return pred


def scores(y, probs, task):
    """Test or validation scores. Threshold-free average precision is included for every label."""
    t, labels = TASKS[task], TASKS[task]["labels"]
    pred = decide(probs, task)
    if t["kind"] == "single":
        onehot = np.eye(len(labels))[y]
        out = {"accuracy": accuracy_score(y, pred),
               "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
               "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0)}
        report = classification_report(y, pred, labels=range(len(labels)), target_names=labels,
                                       output_dict=True, zero_division=0)
    else:
        onehot = y.astype(int)
        out = {"micro_f1": f1_score(onehot, pred, average="micro", zero_division=0),
               "macro_f1": f1_score(onehot, pred, average="macro", zero_division=0),
               "weighted_f1": f1_score(onehot, pred, average="weighted", zero_division=0),
               "subset_accuracy": accuracy_score(onehot, pred),
               "hamming_loss": hamming_loss(onehot, pred)}
        report = classification_report(onehot, pred, target_names=labels, output_dict=True, zero_division=0)
    ap = {}
    for i, l in enumerate(labels):
        ap[l] = float(average_precision_score(onehot[:, i], probs[:, i])) if onehot[:, i].any() else None
    present = [v for v in ap.values() if v is not None]
    out["ap_macro"] = float(np.mean(present)) if present else None
    out = {k: (None if v is None else float(v)) for k, v in out.items()}
    out["per_label"] = {l: {**{k: float(v) for k, v in report[l].items()}, "average_precision": ap[l]}
                        for l in labels}
    return out


def prediction_table(rows, y, probs, task):
    """One row per incident: its row number in the data file, the hand codes and the model's probabilities.
    No text, so the tables can be committed."""
    labels = TASKS[task]["labels"]
    table = pd.DataFrame({"row": rows})
    if TASKS[task]["kind"] == "single":
        table["true"] = [labels[i] for i in y]
        for i, l in enumerate(labels):
            table[f"prob_{l}"] = probs[:, i]
    else:
        for i, l in enumerate(labels):
            table[f"true_{l}"] = y[:, i].astype(int)
            table[f"prob_{l}"] = probs[:, i]
    return table


# --- training --------------------------------------------------------------------------------------------------

class KeepBest(TrainerCallback):
    """Keep the weights of the best epoch in memory, and stop early.

    After each epoch's validation, if the score beats every earlier epoch the weights are copied to CPU memory;
    after `patience` epochs without a better score, training stops, but never before epoch `min_epochs`. Nothing is written to disk, so no
    checkpoints pile up (CHANGED: the paper's runs saved a checkpoint every epoch)."""

    def __init__(self, metric, patience, min_epochs=0):
        self.metric, self.patience, self.min_epochs = f"eval_{metric}", patience, min_epochs
        self.best, self.best_epoch, self.weights, self.waited, self.history = -math.inf, None, None, 0, []

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        epoch = int(round(state.epoch))
        self.history.append({"epoch": epoch, **{k.removeprefix("eval_"): float(v) for k, v in metrics.items()
                                                 if isinstance(v, (int, float))}})
        score = metrics[self.metric]
        if score > self.best:
            self.best, self.best_epoch, self.waited = score, epoch, 0
            self.weights = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            self.waited += 1
            if self.patience and self.waited >= self.patience and epoch >= self.min_epochs:
                control.should_training_stop = True
        print(f"  epoch {epoch}: validation {self.metric.removeprefix('eval_')} {score:.4f}"
              f"{'  (best so far)' if self.best_epoch == epoch else ''}", flush=True)


def load_tokenizer(repo, revision):
    """The model's tokenizer. ConfliBERT-2 was saved with transformers 5, whose tokenizer_config.json names a
    class ("TokenizersBackend") that transformers 4 lacks; its tokenizer.json loads directly and gives the same
    tokens as ModernBERT's tokenizer (checked)."""
    try:
        return AutoTokenizer.from_pretrained(repo, revision=revision)
    except ValueError as e:
        if "TokenizersBackend" not in str(e):
            raise
        return PreTrainedTokenizerFast.from_pretrained(repo, revision=revision)


class StrategyTrainer(Trainer):
    """Trainer with two optional changes for the imbalance strategies (#6): a loss of its own, loss(logits, labels),
    in place of the model's binary cross-entropy; and a sampler that draws training incidents with replacement in
    proportion to sample_weights. With neither it is the ordinary Trainer."""

    def __init__(self, *args, loss=None, sample_weights=None, sampler_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_loss, self.sample_weights, self.sampler_seed = loss, sample_weights, sampler_seed
        if loss is not None:
            self.model_accepts_loss_kwargs = False   # the loss is a mean over the batch, as the default is

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.custom_loss is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.custom_loss(outputs.logits, labels.to(outputs.logits.dtype))
        return (loss, outputs) if return_outputs else loss

    def _get_train_sampler(self, train_dataset=None):
        if self.sample_weights is None:
            return super()._get_train_sampler(train_dataset)
        weights = torch.as_tensor(self.sample_weights, dtype=torch.double)
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True,
                                     generator=torch.Generator().manual_seed(self.sampler_seed))


class EpochPredict(TrainerCallback):
    """Predict some frames at the end of every epoch and keep the probabilities: record["per_epoch"][name] is an
    array of epochs x incidents x labels (classes). Used by the budget runs (#11) to read off a fixed number of
    epochs, or the epoch chosen by cross-validation, from one training run. Training is unaffected: the Trainer
    puts the model back in training mode at its next step."""

    def __init__(self, datasets, task):
        self.datasets, self.task, self.trainer, self.probs = datasets, task, None, {n: [] for n in datasets}

    def on_epoch_end(self, args, state, control, **kwargs):
        for name, data in self.datasets.items():
            self.probs[name].append(probabilities(self.trainer.predict(data).predictions, self.task))


def train_and_predict(task, model_id, train_df, val_df, predict_dfs, seed, work_dir, settings=None, loss=None,
                      sample_weights=None, keep_logits=False, epoch_predict=None):
    """Fine-tune model_id, a (repository, version) pair, on train_df, pick the best epoch on val_df, and return probabilities for val_df
    and for each frame in predict_dfs (a dict such as {"test": test_df}).

    The seed sets the classifier head's starting weights, dropout and the order of training batches.
    Optional, for the imbalance strategies (#6): settings["select_on"] replaces the task's epoch-choosing metric;
    loss and sample_weights go to StrategyTrainer; keep_logits adds the raw scores (before the sigmoid or softmax)
    to the record as record["logits"], a dict of arrays like probs, which the caller removes before saving JSON.
    For the budget runs (#11): val_df may be None (no validation: train for settings["epochs"] and keep the last
    epoch's weights); epoch_predict, a dict of frames, adds record["per_epoch"] (see EpochPredict), which the
    caller also removes before saving JSON."""
    s = {**TRAINING, **(settings or {})}
    t = {**TASKS[task], **({"select_on": s["select_on"]} if "select_on" in s else {})}
    set_seed(seed)   # Python, NumPy and PyTorch (CPU and GPU)

    repo, revision = model_id
    tokenizer = load_tokenizer(repo, revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        repo, revision=revision, num_labels=len(t["labels"]),
        problem_type="single_label_classification" if t["kind"] == "single" else "multi_label_classification",
        id2label=dict(enumerate(t["labels"])), label2id={l: i for i, l in enumerate(t["labels"])})

    def dataset(df):
        return TextDataset(df[TEXT], targets(df, task), tokenizer, s["max_length"], t["kind"])

    def metrics(eval_pred):
        logits, y = eval_pred
        out = scores(y.astype(int) if t["kind"] == "single" else y, probabilities(logits, task), task)
        return {k: v for k, v in out.items() if k != "per_label" and v is not None}

    keeper = KeepBest(t["select_on"], s["patience"], s.get("min_epochs", 0)) if val_df is not None else None
    per_epoch = EpochPredict({n: dataset(df) for n, df in epoch_predict.items()}, task) if epoch_predict else None
    args = TrainingArguments(
        output_dir=str(work_dir), num_train_epochs=s["epochs"], learning_rate=s["learning_rate"],
        weight_decay=s["weight_decay"], per_device_train_batch_size=s["batch_size"] // s["accumulation"],
        gradient_accumulation_steps=s["accumulation"],
        per_device_eval_batch_size=2 * s["batch_size"] // s["accumulation"], eval_strategy="epoch" if keeper else "no", save_strategy="no",
        logging_strategy="no", report_to="none", disable_tqdm=True, seed=seed, data_seed=seed,
        dataloader_num_workers=2 if torch.cuda.is_available() else 0)
    trainer = StrategyTrainer(model=model, args=args, train_dataset=dataset(train_df),
                              eval_dataset=dataset(val_df) if keeper else None,
                              data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics,
                              callbacks=[c for c in (keeper, per_epoch) if c], loss=loss,
                              sample_weights=sample_weights, sampler_seed=seed)
    if per_epoch:
        per_epoch.trainer = trainer
    trainer.remove_callback(PrinterCallback)   # KeepBest prints one line per epoch instead
    meter = GpuMeter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start, energy = time.time(), meter.joules()
    trainer.train()
    train_minutes = (time.time() - start) / 60
    train_kwh = meter.kwh_since(energy)
    if keeper:
        model.load_state_dict(keeper.weights)

    probs, logits, speed = {}, {}, {}
    for name, df in (({"validation": val_df} if keeper else {}) | predict_dfs).items():
        data = dataset(df)   # tokenized before timing, so speed covers the model only
        start, energy = time.time(), meter.joules()
        out = trainer.predict(data)
        seconds = time.time() - start
        probs[name] = probabilities(out.predictions, task)
        if keep_logits:
            raw = out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions
            logits[name] = np.asarray(raw, dtype=np.float32)
        speed[name] = {"incidents": len(df), "seconds": round(seconds, 2),
                       "incidents_per_second": round(len(df) / seconds, 1), "gpu_kwh": meter.kwh_since(energy)}

    record = {"settings": s, "best_epoch": keeper.best_epoch if keeper else None,
              "epochs_run": len(keeper.history) if keeper else int(round(trainer.state.epoch)),
              "validation_history": keeper.history if keeper else [], "train_minutes": round(train_minutes, 2),
              "train_gpu_kwh": train_kwh, "prediction": speed,
              "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
              if torch.cuda.is_available() else None,
              "loaded_version": getattr(model.config, "_commit_hash", None)}
    if keep_logits:
        record["logits"] = logits
    if per_epoch:
        record["per_epoch"] = {n: np.stack(v) for n, v in per_epoch.probs.items()}
    return probs, record, trainer, tokenizer


class GpuMeter:
    """The GPU's own cumulative energy counter (NVIDIA's management library, NVML), read before and after a step.
    Counts the whole card, which a job has to itself on Pegasus. Returns None if the library or the counter is
    unavailable (no GPU, or nvidia-ml-py not installed), so a run never fails for want of a reading."""

    def __init__(self):
        self.handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            uuid = str(torch.cuda.get_device_properties(0).uuid)   # the job's GPU, not the node's first one
            self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
            self.read = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000   # mJ -> J
            self.read()
        except Exception:
            self.handle = None

    def joules(self):
        return self.read() if self.handle else None

    def kwh_since(self, start):
        if start is None or not self.handle:
            return None
        return round((self.read() - start) / 3.6e6, 8)   # 1e-8 kWh is about 0.04 joules


def free_gpu():
    """Release GPU memory held by finished runs (several seeds run in one process)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- provenance ------------------------------------------------------------------------------------------------

def environment():
    import transformers
    try:
        git = ["git", "-C", str(ROOT)]
        commit = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        changed = subprocess.run(git + ["status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                 text=True, check=True).stdout.strip()
        if changed:
            commit += " (with uncommitted changes)"
    except Exception:
        commit = None
    return {"code_commit": commit, "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "date": time.strftime("%Y-%m-%d %H:%M")}
