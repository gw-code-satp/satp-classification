# SATP Classification

Code, results and paper for "The Limits and Promise of Automated Event Coding: Evidence from the South Asia Terrorism Portal" (Teitelbaum, Shaik and Sharma). The working paper is on SSRN: <https://dx.doi.org/10.2139/ssrn.6163986>. It compares fine-tuned encoders and prompted LLMs at coding the perpetrator, action type and target type of incidents in India's Maoist insurgency.

A revised version is in progress (December 2026): learning curves with several seeds and current encoders, rare categories evaluated by cross-validation, LLM baselines with prompts written from the codebook, and how to direct coders' time after training. The plan is in this repository's issues.

## Origin

This repository was split from [code-satp](https://github.com/gw-code-satp/code-satp) on 14 December 2026 (main branch, commit `b6611e6c`), with `git filter-repo`, so the history of these folders is kept. Issue numbers in older commit messages refer to `code-satp`'s issues.

| Here | From `code-satp` |
|---|---|
| `paper/` | `papers/classification/` (manuscript; moved 20 Dec 2026) |
| `analysis/` | `papers/classification/data-viz/` → `analysis/R/`, `papers/classification/results/` → `analysis/results/` |
| `models/classification-models/` | `models/classification-models/` |
| `data/` | the three `data/` files the models read (see `data/SOURCE.md`) |
| `presentations/classification-models/` | `presentations/classification-models/` (the slides on comparing encoders for event coding) |

`models/classification-models/train_production.py` (with `modal_train.py` to run it on Modal) retrains the three classifiers served by the [Maoist Conflict Monitor](https://github.com/gw-code-satp/maoist-conflict-monitor), with the paper's settings and test sets.

## Layout

```
paper/                          Quarto manuscript
analysis/                       figure and table scripts (R/), results they read (results/), figures.qmd sandbox
models/classification-models/   encoder notebooks, prompted decoders (decoder-only/), imbalance handling, lexical complexity
data/                           frozen SATP labels and summaries (see SOURCE.md)
presentations/                  slides (Quarto revealjs; the rendered HTML opens without R)
pegasus/                        environment and Slurm job scripts for GW's Pegasus cluster
```

The encoder notebooks (`actiontype.ipynb`, `perpetrator.ipynb`, `targettype.ipynb`) are the Colab notebooks behind the paper's results and are kept as they were. They still clone `code-satp` and read its data, which matches the files in `data/`.

## Running on Pegasus (GW HPC)

New runs use scripts on Pegasus's x86_64 GPU nodes (partition `gpu`: V100 and A100). The encoders here are small, so any of these GPUs will do.

1. Clone the repository to `~/satp-classification` and make a `logs/` folder in it.
2. Build the environment on a login node: `bash pegasus/setup_env.sh` (a Python 3.12 virtual environment in `~/envs/satp-classification`). PyTorch comes from its CUDA 12.6 index, because newer default builds no longer run on the V100s.
3. Models download on first use; compute nodes can reach Hugging Face (`HF_HOME` defaults to `~/.cache/huggingface`).
4. Submit jobs from the repository root, for example `TASK=target-type sbatch pegasus/train_production.sbatch`. Pegasus requires a GPU type: the scripts ask for a V100; add `--gres=gpu:a100:1` for an A100.
5. For API runs, put keys in a `.env` file at the repository root (gitignored).

## Reruns for the revision

The code for the revision's runs is in `models/classification-models/experiments/`; run it from `models/classification-models/` with `python -m experiments.<script>`.

- `common.py`: the tasks, the eight models (each pinned to an exact version on Hugging Face), the training settings and one training function. Batches are padded to their longest summary, the best epoch is chosen on validation, and training stops after two epochs without improvement. No checkpoints are written.
- `splits.py`: rebuilds the paper's train, validation and test splits and stores them as row numbers in `data/splits/` (issue #1). Every run reads these files, so no result depends on a random split again.
- `learning_curve.py`: one learning-curve run (task, model, training size, seed), or one point with all five seeds (issue #4). `--list` shows the 144 points; `--smoke` checks the code on a laptop. The main runs use `--epochs 20` (at least 5 and at most 20 epochs, stopping after two without improvement); a first set at the 5-epoch default is kept for comparison.
- `collect.py`: gathers finished runs into one table.

On Pegasus, `sbatch pegasus/learning_curve.sbatch` submits all 144 points as an array; finished runs are skipped, so resubmitting completes a partial run. `EPOCHS=20 sbatch --time=04:00:00 pegasus/learning_curve.sbatch` runs the main 20-epoch set into its own folders.

Notebook outputs should be stripped before committing: `pip install nbstripout` and `nbstripout --install` once in each clone.

## License

- **Code** is released under the [MIT License](LICENSE).
- **Our codings and model outputs** are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Incident reports** come from the [South Asia Terrorism Portal](https://www.satp.org). See SATP's [terms of use](https://www.satp.org/disclaimer).
