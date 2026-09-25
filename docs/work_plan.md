# Work plan — agree before the next stage

Status: **proposal for team agreement**. Preprocessing is implemented on
`sathvika/preprocessing`. Blocking, features, and the model are not accepted
yet. Please comment on this file before those stages are merged.

The scored output is `matching_results.tsv`. The metric is macro F0.5 over
every Source 1 entity, including singletons. A false merge hurts about twice
as much as a missed match. A singleton scores 1.0 only when we predict no
match.

## Rules that apply to every stage

- Use only the provided data. No business registries, geocoding APIs, entity
  resolution APIs, or pretrained address parsers.
- Do not open the test files to design rules or dictionaries. France is absent
  from training and must still pass through.
- Do not overwrite raw `business_name` or `business_address`.
- Do not block or merge on `name_core` alone. On train, 41% of Source 1
  records share a suffix-stripped name with a different Source 1 business.
- State or house-number disagreement is evidence, not an automatic rejection.
  True Indian pairs include Andhra Pradesh versus Telangana.
- Validate on held-out Source 1 entities, never on random pairs.
- Record every accepted rule with its train metric in the stage document.

## Where we are

| Stage | Owner to confirm | State |
| --- | --- | --- |
| Data loading and macro F0.5 evaluation | Disha | Done on `main` |
| Name and address preprocessing | Sathvika | Done on `sathvika/preprocessing` |
| Blocking and candidate files | Blocking teammates | In progress; not yet measured against this preprocessing |
| Pairwise features | Open | Not started |
| Matcher and threshold | Open | Not started |
| Test prediction, validation, write-up, zip | Whole team | Not started |

Preprocessing details, fields, and measurements:
[preprocessing.md](preprocessing.md).

Teammates reproduce the cleaned train tables locally:

```bash
git fetch origin
git checkout sathvika/preprocessing
git pull origin sathvika/preprocessing
python scripts/preprocess.py --data-dir data/train --split train
```

Useful columns are `name_norm`, `name_core`, `legal_suffix`, `name_glued`,
`name_variants`, `name_script`, `address_norm`, `house_number`, `unit`,
`po_box`, `city`, `state`, `postal_code`, and `address_missing`.

## Agreed pipeline

```text
load -> preprocess -> several blocking passes -> candidate pairs
     -> pairwise features -> model -> entity-level threshold
     -> matching_results.tsv + candidate_pairs.tsv
```

`candidate_pairs.tsv` must be the final candidate set the model scores.
Predicted matches must be a subset of those candidates.

## Stage 1 — Preprocessing

Done. The team is asked to accept these decisions:

- Keep the full cleaned name and store the legal suffix separately.
- Use the suffix-stripped name only together with country and address evidence.
- Use US rules, India rules, and a generic fallback for every other country.
- Keep Indic script and landmark words. Do not transliterate yet.
- Do not hardcode a France city list from the test set.
- Canonicalise legal words wherever they appear, but delete them only from the
  end of the name.

## Stage 2 — Blocking

Owner: blocking teammates. Merge preprocessing first, then measure.

Each blocking pass may use one of these key types:

- country + full `name_norm`
- country + `name_core` + state
- country + `name_glued` + state
- country + state + house number + street token
- a separate pass for DBA or former-name variants

Report all of these on one fixed train development subset, overall and by
country:

- recall ceiling: fraction of true pairs kept
- oracle F0.5: the best score possible from those candidates
- candidates per Source 1 entity: mean, median, and 99th percentile
- reduction ratio

Accept a union of passes only when the recall ceiling is high and the largest
blocks have been removed. A pass that creates huge blocks is dropped or capped,
even if it adds a little recall.

## Stage 3 — Features

Build one feature row per candidate pair. Column order must be identical in
training and prediction.

Name features: exact `name_norm`, exact `name_core`, token overlap, character
edit similarity, and whether the legal suffix agrees. Missing names stay
missing rather than scoring zero.

Address features: token overlap, house-number agreement, state agreement,
city agreement, and an explicit missing-address flag. Compare components
separately. Do not require the whole address string to match.

Rare shared tokens count more than common words such as `services`, `center`,
`road`, or `main`.

## Stage 4 — Model and threshold

Start with a gradient-boosted tree on the feature table. The final model must
stay under 8 billion parameters and use an MIT or Apache-2.0 license.

Split by whole Source 1 entities. Choose the threshold that maximises macro
F0.5 on the held-out entities, not pair accuracy. Predicting nothing for a
singleton must remain possible.

## Stage 5 — Test run and submission

After the train score is accepted:

```bash
python scripts/preprocess.py --data-dir data/test --split test
```

Then run the same blocking, features, and threshold. Validate both submission
files with `scripts/validate_submission.py` before uploading. Fill
[Documentation_template.md](Documentation_template.md) from the stage notes
rather than from memory.

## Work split

| Work | Files | Depends on |
| --- | --- | --- |
| Preprocessing | `preprocessing/`, `scripts/preprocess.py` | Done |
| Blocking | `blocking/`, `notebooks/04_blocking_experiments.ipynb` | Preprocessing merged |
| Features | `features/`, `notebooks/05_model_experiments.ipynb` | Candidate format agreed |
| Model and threshold | `models/` | Features and entity-level split |
| Score and submission checks | `evaluation/`, `scripts/` | All of the above |

## Acceptance checklist

- [ ] Preprocessing fields and the `name_core` restriction are accepted.
- [ ] Blocking reports recall ceiling, oracle F0.5, and candidate volume by country.
- [ ] No blocking key is `name_core` alone.
- [ ] Feature columns and their order are frozen before training.
- [ ] Threshold is selected on held-out Source 1 entities.
- [ ] Test files are used only for the final run.
- [ ] Both output files pass `scripts/validate_submission.py`.
