# Work plan — agree before the next stage

Status: **pairwise features and a first matcher are on `sathvika/features`.**
`features-fixes` adds two fixes on top of it: saved token weights and an
honest holdout score. That work starts from the frozen blocking recipe on
`blocking`. Preprocessing is on `main`. Nothing can write a test submission
yet. The open items from the features review are listed under Stage 4.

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
| Name and address preprocessing | Sathvika | Done on `main` |
| Blocking recipe | Blocking teammates | Measured and wired on `blocking`; accept before features |
| `candidate_pairs.tsv` writer | Sathvika | Implemented on `sathvika/features`; full file not generated yet |
| Pairwise features | Sathvika | Column order frozen on `sathvika/features`; not yet measured |
| Matcher and threshold | Sathvika, Disha | 20k-sample holdout on `features-fixes`; not the full train fit |
| Test prediction (`predict.py`, `run_pipeline`) | Open | Stubs. No submission can be written yet |
| Validation, write-up, zip | Whole team | Not started |

Preprocessing details, fields, and measurements:
[preprocessing.md](preprocessing.md).

Teammates reproduce the cleaned train tables from `main`:

```bash
git fetch origin
git checkout main
git pull origin main
python scripts/preprocess.py --data-dir data/train --split train
```

The frozen blocking recipe is on `blocking`:

```bash
git fetch origin
git checkout blocking
git pull origin blocking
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

Measured. The recipe below is what `generate_candidates` now runs. Do not add
passes to raise the train number. The India gap (about 86% recall against
about 96% for the US) is left for pairwise features, not for another broad
blocking pass.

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

`candidate_pairs.tsv` is part of the final submission. The organisers review
that file and the code that produces it together with the `matching_results.tsv`
score. Between approaches with a similar F0.5, the smaller candidate set per
Source 1 entity ranks higher. Blocking must therefore stay small enough to
score, not only high-recall.

### Measured on 25 Sep 2026

Command: `python scripts/blocking_experiments.py --sample 50000 --max-block 200 --show-misses 20`

50,000 Source 1 entities, all 10,320,219 Source 2/3 targets, 172,263 true pairs.
Blocks larger than 200 targets were dropped.

| Cumulative union ending at | Recall | Oracle F0.5 | Candidates per entity |
| --- | ---: | ---: | ---: |
| `variants_state` | 0.523 | 0.747 | 14 |
| `name_token_city` | 0.830 | 0.915 | 156 |
| `house_street` | 0.934 | 0.972 | 190 |
| full 11-strategy union | 0.966 | 0.987 | 267 |

The full union would be about 590 million candidate pairs on all of train.
`house_city`, `address_token_state`, and `address_token` add almost no oracle
F0.5 and add a large number of candidates, so they should stay out of the
submitted candidate set.

The submitted generator is the cap-50 union of the eight passes ending at
`house_street`, then the top 50 targets per Source 1 entity scored by
`token_set_ratio(name) + token_set_ratio(address) + 20 * votes`.
`house_city`, `address_token_state`, and `address_token` stay out.
`generate_candidates` implements that recipe (`SUBMITTED_STRATEGIES`,
`SUBMITTED_MAX_BLOCK = 50`, `SUBMITTED_TOP_K = 50`).

The recipe was frozen on seed 2026 and remeasured on seed 7. Both samples are
50,000 Source 1 entities against all 10,320,219 targets, with blocks larger
than 50 dropped.

| Seed | Set | Recall | Oracle F0.5 | Candidates per entity |
| --- | --- | ---: | ---: | ---: |
| 2026 | union through `house_street` | 0.918 | 0.964 | 50.4 |
| 2026 | then top 50 by name + address + votes | 0.900 | 0.954 | 36.6 |
| 7 | union through `house_street` | 0.919 | 0.965 | 50.6 |
| 7 | then top 50 by name + address + votes | 0.900 | 0.954 | 36.6 |

The two seeds agree to 0.2 points, so the choice is not an artifact of seed
2026. The ranked set is the one to submit: about 81 million pairs on full
train, against 111 million before the top-50 cut and 590 million for the
cap-200 full union. The cap-200 union through `house_street` stays a
high-recall reference, not the submitted set.

By country on the seed-7 union, before the top-50 cut: US recall 0.956
(43 candidates), India recall 0.863 (61 candidates). The remaining misses are
mostly blank addresses, Indic-script names, or heavy typos. Those need a later
feature or a deliberately small extra pass, not the broad address-token passes.

### Leave this recipe as it is

- Do not put `house_city`, `address_token_state`, or `address_token` back in.
- Do not block or merge on `name_core` alone.
- Do not treat a state or house-number disagreement as an automatic rejection.
- The drop from 0.919 recall to 0.900 is the top-50 cut. That cut is what
  keeps the candidate file near 81 million pairs. Keep it.

### Still open inside blocking

`write_candidate_pairs` now writes `candidate_pairs.tsv` from the ranked
candidate map: one row per Source 1 entity, empty when there are no
candidates, rank order kept. The full train file is not generated yet.

## Stage 3 — Features

In progress on `sathvika/features`. One row per candidate pair. Missing
comparisons are empty values, not zeros. A zero means both sides were present
and disagreed, including an Andhra Pradesh versus Telangana state pair or a
different house number. France still passes through: no state and no postal
code means those features stay missing.

`FEATURE_COLUMNS`, in this order:

1. `name_exact`
2. `name_core_exact`
3. `name_jaccard`
4. `name_levenshtein`
5. `name_suffix_agree`
6. `name_rare_overlap`
7. `name_either_missing`
8. `addr_jaccard`
9. `addr_house_agree`
10. `addr_state_agree`
11. `addr_city_agree`
12. `addr_postal_agree`
13. `addr_either_missing`

`name_rare_overlap` uses token weights fit on the training entities' names.
The weights are saved inside the matcher file. Prediction must build features
with `matcher.token_weights`. Without them the column is all missing and
holdout macro F0.5 falls from 0.880 to 0.805. Loading a matcher file saved
without weights raises an error. Do not add or reorder columns after training
starts.

## Stage 4 — Model and threshold

The classifier is XGBoost (`xgboost==2.1.2`, Apache-2.0). It is fit only on
candidate pairs of the training entities. Token weights use those entities'
names only, and are saved with the model. The saved threshold maximises macro
F0.5 on every held-out Source 1 entity. A higher threshold wins a tie.
Predicting nothing for a singleton stays possible.

The reported score does not reuse the entities that chose the threshold. The
held-out entities are split in two, and each half is decided at the threshold
tuned on the other half (`cross_fit_decisions`). The in-sample score is
printed next to it for comparison.

Command: `python scripts/train.py --sample 20000 --seed 42`

Measured on 26 Sep 2026 on `features-fixes`: 20,000 Source 1 entities, all
Source 2/3 targets, 16,000 fit / 4,000 holdout.

| Holdout macro F0.5 | Overall | India | US |
| --- | ---: | ---: | ---: |
| Each half at the other half's threshold (reported) | **0.878** | 0.809 | 0.923 |
| Threshold chosen on the same entities (in-sample) | 0.880 | 0.814 | 0.922 |

Pair precision 0.954, pair recall 0.789. Of the score lost, 0.081 is
partially matched entities, 0.033 is matched entities predicted empty, and
0.008 is singletons given a false match (33 of 233).

The saved threshold was 0.48. The two halves chose 0.58 and 0.50, and an
earlier run chose 0.59. The score is flat across that range, so tuning the
threshold will not recover much. The gap to the 0.954 oracle ceiling has to
come from features and the model.

This is a sample, not the model to submit.

The full Source 1 fit writes one parquet chunk per batch of entities, then
XGBoost reads the training rows from those files. Run it on a machine with
about 30 GB of RAM, such as a Kaggle high-memory notebook:

```bash
python scripts/train.py --sample 0 --chunk-size 20000 --seed 42 --cache-dir /path/to/train-cache
```

Upload only the four preprocessed train files. Test files stay closed.

### Open items from the features review

Most important first. Tick an item in the commit that fixes it.

- [x] Save the token weights with the matcher (`features-fixes`).
- [x] Report the holdout score at thresholds the scored entities did not
  choose (`features-fixes`).
- [ ] Write `scripts/predict.py`, `run_pipeline`, and `write_matching_results`.
  The matching writer needs `newline="
"`, like the candidate writer.
- [ ] Check in both writers that every key is a Source 1 ID of the split and
  every listed ID is a Source 2/3 ID.
- [ ] Build the target blocking keys once instead of once per chunk. Today each
  chunk re-keys all 10.3M Source 2/3 records.
- [ ] Compute features column-wise instead of a Python loop with two lookups
  per pair. At about 4 minutes per 20k chunk, full train is 6+ hours.
- [ ] Vectorise the threshold search (95 Python passes over every holdout pair).
- [ ] Train on more than the 20k default sample once the above is fast.
- [ ] France: mask state, city, and postal code on some training pairs, and
  decide where the IDF weights are fit. Fitting them on the scored split's own
  names needs a team decision because it reads test names.
- [ ] Add features: character n-gram TF-IDF, `token_set_ratio`, the glued name,
  DBA variants, fuzzy house number, and candidate context (rank, blocking
  votes, similarity to the entity's other strong candidates).
- [ ] Drop `name_either_missing`. Names are never empty, so it has zero importance.
- [ ] Keep one feature implementation. `name_feature_vector` and
  `address_feature_vector` are tested; `_name_features` and
  `address_features_from_records` are trained on. `_text` and `_field` are
  duplicates.
- [ ] Rename `name_levenshtein`. It is `fuzz.ratio` (Indel), not Levenshtein.
- [ ] Decide how `name_suffix_agree` scores one side without a suffix. Today
  it counts as a disagreement.
- [ ] Save the booster with XGBoost's `save_model` instead of pickle.
- [ ] Measure the rule that one Source 2/3 record matches only one Source 1
  entity. It changed nothing on 20k entities; it needs all of Source 1
  blocked at once.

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
| Blocking | `blocking/`, `notebooks/04_blocking_experiments.ipynb` | Recipe frozen on `blocking`; writer still open |
| Features | `features/`, `notebooks/05_model_experiments.ipynb` | Candidate format agreed |
| Model and threshold | `models/` | Features and entity-level split |
| Score and submission checks | `evaluation/`, `scripts/` | All of the above |

## Acceptance checklist

- [x] Preprocessing fields and the `name_core` restriction are on `main`.
- [x] Blocking reports recall ceiling, oracle F0.5, and candidate volume by country.
- [x] No blocking key is `name_core` alone.
- [ ] Team accepts the frozen cap-50 / top-50 recipe on `blocking`.
- [x] `write_candidate_pairs` writes one row per Source 1 entity from that recipe.
- [x] Feature columns and their order are frozen in `FEATURE_COLUMNS`.
- [x] Threshold is selected on held-out Source 1 entities, and the reported
  score uses entities that did not choose it.
- [x] The matcher file holds everything prediction needs to rebuild features.
- [ ] Test files are used only for the final run.
- [ ] Both output files pass `scripts/validate_submission.py`.
