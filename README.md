# SATP Classification

Code, results and paper for "The Limits and Promise of Automated Event Coding: Evidence from the South Asia Terrorism Portal" (Teitelbaum, Shaik and Sharma). The working paper is on SSRN: <https://dx.doi.org/10.2139/ssrn.6163986>. It compares fine-tuned encoders and prompted LLMs at coding the perpetrator, action type and target type of incidents in India's Maoist insurgency.

An expanded version of the paper is developed in a separate repository, `rare-category-coding`.

## Origin

This repository was split from [code-satp](https://github.com/gw-code-satp/code-satp) on 14 December 2026 (main branch, commit `b6611e6c`), with `git filter-repo`, so the history of these folders is kept. Issue numbers in older commit messages refer to `code-satp`'s issues.

| Here | From `code-satp` |
|---|---|
| `papers/classification/` | `papers/classification/` |
| `models/classification-models/` | `models/classification-models/` |
| `data/` | the three `data/` files the models read (see `data/SOURCE.md`) |

`models/classification-models/train_production.py` (with `modal_train.py` to run it on Modal) retrains the three classifiers served by the [Maoist Conflict Monitor](https://github.com/gw-code-satp/maoist-conflict-monitor), with the paper's settings and test sets.

## Layout

```
papers/classification/          Quarto manuscript, figures and results
models/classification-models/   encoder notebooks, prompted decoders (decoder-only/), imbalance handling, lexical complexity
data/                           frozen SATP labels and summaries (see SOURCE.md)
```

The encoder notebooks (`actiontype.ipynb`, `perpetrator.ipynb`, `targettype.ipynb`) are the Colab notebooks behind the paper's results and are kept as they were. They still clone `code-satp` and read its data, which matches the files in `data/`.

## License

- **Code** is released under the [MIT License](LICENSE).
- **Our codings and model outputs** are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Incident reports** come from the [South Asia Terrorism Portal](https://www.satp.org). See SATP's [terms of use](https://www.satp.org/disclaimer).
