# Business Entity Resolution — Amazon ML Challenge 2026

Given business records from **3 independent data sources** with noisy, inconsistent
fields and no shared identifiers, decide which records refer to the same real-world
business.

Source 1 is the **deduplicated reference source**. For every Source 1 entity we find
its matching Source 2 and Source 3 records — zero, one, or many.

**Metric:** macro-averaged **F_0.5** (precision-weighted 2× over recall), computed per
Source 1 entity and averaged over *all* of them, singletons included.

```
F_0.5 = (1.25 × Precision × Recall) / (0.25 × Precision + Recall)
```

A singleton scores **1.0** when we correctly predict an empty list and **0.0** if we
predict any match for it. False merges hurt roughly twice as much as missed matches.

---

## Setup

Everyone works inside a virtual environment named `.venv` at the repo root. It is
gitignored, so each teammate creates their own. Use **Python 3.11 or 3.12** — the
pinned `numpy`/`pandas` versions do not build on 3.9.

```bash
git clone git@github.com:dishap22/amazon-ml-26.git
cd amazon-ml-26

python3.12 -m venv .venv           # or python3.11
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

Activate the venv (`source .venv/bin/activate`) every time you open a new terminal
before running scripts or notebooks. Your prompt should show `(.venv)`.

### Adding a dependency

`requirements.txt` is the single source of truth for the environment — the organisers
reproduce our results from it. Whenever you `pip install` something new:

1. Install it inside the activated venv: `pip install <package>`
2. Add it to `requirements.txt` **with the exact version** pip installed
   (`pip show <package>` prints it), e.g. `jellyfish==1.1.0`
3. Commit `requirements.txt` in the same commit as the code that uses it

When you pull and `requirements.txt` has changed, run `pip install -r requirements.txt`
again.

### Get the data

The organiser README, documentation template, and submission validator live in
`student_resource/`. The dataset TSVs are gitignored (several GB). Drop them into
`student_resource/dataset/`, then:

```bash
cp student_resource/dataset/train/*.tsv data/train/
cp student_resource/dataset/test/*.tsv  data/test/
```

Full file-by-file mapping and the column schema: **[data/README.md](data/README.md)**.

> All files are tab-separated and the fields contain commas —
> always read with `sep="\t"`, or you get one column holding the whole line.

---

## Repo layout

```
src/business_entity_resolution/
├── preprocessing/      normalize_names.py, normalize_addresses.py
├── blocking/           exact_blocking.py, fuzzy_blocking.py, candidate_generation.py
├── features/           name_features.py, address_features.py, feature_builder.py
├── models/             matcher.py, train.py
├── evaluation/         evaluate.py   (macro F_0.5)
└── pipeline.py         shared load → normalise → block → featurise → match → write

student_resource/       organiser README, docs, and validator (dataset/ is gitignored)
scripts/                train.py, predict.py, validate_submission.py (organiser-provided)
notebooks/              01 data · 02 names · 03 addresses · 04 blocking · 05 models
data/                   train/ and test/ TSVs (gitignored — see data/README.md)
output/                 matching_results.tsv, candidate_pairs.tsv (generated)
artifacts/              trained model files (gitignored)
docs/                   Documentation_template.md — the methodology write-up we submit
```

Name and address preprocessing is implemented. The other modules are still
stubs: docstrings and signatures that raise `NotImplementedError`.

---

## Pipeline

```
load TSVs → normalise names + addresses → blocking → candidate pairs
          → pairwise features → matcher scores → threshold → matching_results.tsv
```

```bash
python scripts/train.py   --data-dir data/train --model-out artifacts/matcher.pkl
python scripts/predict.py --data-dir data/test  --output-dir output
```

### Run preprocessing

Preprocessing is implemented on `sathvika/preprocessing`. It does not replace the
original name or address. It writes extra columns into gitignored parquet files.
Run it from the repository root with the virtual environment activated. The
training TSVs must already be in `data/train/`.

```bash
git fetch origin
git checkout sathvika/preprocessing
git pull origin sathvika/preprocessing

python scripts/preprocess.py --data-dir data/train --split train
```

This takes about 15 minutes and creates:

```text
data/cache/train/preprocessed_source1.parquet
data/cache/train/preprocessed_source2.parquet
data/cache/train/preprocessed_source3.parquet
```

Blocking should use `name_norm`, `name_core`, `legal_suffix`, `name_glued`,
`state`, `house_number`, `city`, and `address_norm`. Do not block on
`name_core` alone: many different businesses share that shortened name.
The same command with `--split test` is for later scoring only. Test data was
not used to design the rules.

Check the cleaning tests before relying on a change:

```bash
python tests/test_normalize_names.py
python tests/test_normalize_addresses.py
python tests/test_preprocess_records.py
```

Evidence, field definitions, and the change log are in
[docs/preprocessing.md](docs/preprocessing.md).

### Validate before uploading

The organisers' stdlib-only checker. Run it on both files every time — a failed
format check burns a submission:

```bash
python scripts/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir data/test
```

Prints `PASS` (exit 0), or a numbered list of issues (exit 1). It checks format only,
not the score.

---

## Output contract

Two tab-separated files in `output/`:

| File                   | Contents                                                  |
| ---------------------- | --------------------------------------------------------- |
| `matching_results.tsv` | `source1_entity_id` + `matched_entity_ids` — **the only scored file** |
| `candidate_pairs.tsv`  | `source1_entity_id` + `candidate_entity_ids` — the blocking output |

`candidate_pairs.tsv` must be the **last** candidate stage: the exact set the model
runs inference over, not an early blocking pass that later gets filtered. Matches must
be a subset of candidates.

Rules for both files:

- Exactly **one row per Source 1 entity** in the test set — no exceptions
- Empty ID list for entities with no matches
- `S2-`/`S3-` IDs only, all of which must exist in the test set (no self-matches to S1)
- No duplicate IDs inside a list, no duplicate `source1_entity_id` rows

---

## Things that will bite us

- **Blocking sets the recall ceiling.** A true pair never generated as a candidate can
  never be recovered. Track recall ceiling *and* reduction ratio in notebook 04.
- **`country` is an open set.** Train has `US` and `India`; **test also contains
  `France`**, which appears nowhere in training. Never hard-code, filter, or one-hot to
  `{US, India}` — every test entity, France included, must still get a row.
- **Singletons are worth a full 1.0.** Predicting nothing for them is a real score, not
  a cop-out. Don't tune purely for recall.
- **Split on entities, not pairs.** Validation must hold out whole Source 1 entities, or
  the macro F_0.5 estimate leaks.
- **Keep feature column order stable** between training and inference.

### Rules

- **No external data lookup** — no entity-resolution APIs, no business registries, no
  geocoding APIs, no internet data augmentation. Evidence of it means immediate
  disqualification. Provided training data only.
- Final model must be **MIT/Apache-2.0 licensed and ≤ 8B parameters**.
- Pin versions in `requirements.txt` — the organisers reproduce our results from it.

---

## Submission package

Alongside leaderboard uploads of `matching_results.tsv`, we submit one zip:

```
<team_name>_submission.zip
├── output/           matching_results.tsv + candidate_pairs.tsv
├── code/business_entity_resolution/
│   ├── src/          all source
│   ├── README.md     end-to-end reproduction steps
│   └── requirements.txt
└── Documentation_template.md   filled-in methodology write-up
```

Fill in [docs/Documentation_template.md](docs/Documentation_template.md) as we go —
methodology, blocking strategy, model architecture and feature engineering, results and
error analysis. Writing it at the end from memory is how details get lost.
The detailed preprocessing evidence, decisions, validation metrics, and chronological
change log live in [docs/preprocessing.md](docs/preprocessing.md); update it in the same
commit as every preprocessing change. The task contract is
[docs/task.md](docs/task.md); the data nature/patterns writeup is
[docs/data_overview.md](docs/data_overview.md). Blocking and matching are in
[docs/blocking.md](docs/blocking.md) and [docs/matching.md](docs/matching.md).

---

## Working in parallel

The stub interfaces let us split cleanly. Suggested split:

| Area                            | Files                                                    |
| ------------------------------- | -------------------------------------------------------- |
| EDA + normalisation             | `notebooks/01-03`, `preprocessing/`                       |
| Blocking / candidate generation | `notebooks/04`, `blocking/`                               |
| Features + model + threshold    | `notebooks/05`, `features/`, `models/`                    |
| Evaluation harness + submission | `evaluation/`, `pipeline.py`, `scripts/`                  |

Build `evaluation/evaluate.py` early — nothing else can be tuned without a trustworthy
local F_0.5 on a held-out split.
