# Data

The course data is **not** included in this repository, so that it is not redistributed. The teaching staff
already have it. Everything in this repository can be reproduced once you add the four CSV files from the
course starter kit (`project2_starterkit.zip` / `project2_data.zip`):

| File | Rows | Columns | Use |
|---|---|---|---|
| `train.csv` | 1,800 | `id,expression,difficulty,answer` | the **only** data used for training (SFT targets, screening, GRPO reward) |
| `validation.csv` | 300 | `id,expression,difficulty,answer` | model selection and the reported accuracy, never training |
| `test.csv` | 600 | `id,expression,difficulty` | inference only, for `submission.csv`; it has no answers |
| `sample_submission.csv` | 600 | `id,answer` | the submission format |

## Where to put them

Copy the four files into the **repository root**, next to `final01.py`:

```
nyu-dl-project2-arithmetic-reasoning/
├── final01.py
├── train.csv
├── validation.csv
├── test.csv
└── sample_submission.csv
```

The code reads them from there (`exp_utils.ROOT`). They are listed in `.gitignore`, so they are never committed.

To run on Kaggle or Colab, `python scripts/build_kaggle_bundle.py` checks the four files (header, row count,
id prefix) and packs them with the code into `dist/project2_kaggle_bundle.zip`. Use `--data-dir <folder>` if the
CSVs are somewhere else. See `REPRODUCIBILITY.md`.

## What the code does with them

- Training only ever reads `train.csv`. `exp_utils.load_train_rows` refuses `validation.csv` and `test.csv`, and
  rejects any row whose id does not start with `train_`. The scratchpad and reward builders (`scratchpad.py`)
  raise an error for any non-`train_` row.
- No extra questions are generated. The SFT scratchpads are deterministic rewrites of the 1,800 provided train
  rows, and each one must end in the official answer.
- `validation.csv` labels are attached only after generation, to score predictions.
- `test.csv` is only read for its ids and expressions. There are no test labels, and nothing here computes them.
