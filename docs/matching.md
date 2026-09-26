# Matching plan

Matching scores every candidate pair that blocking produced and keeps the
pairs above a threshold. Its output is `matching_results.tsv`.

Contract and scoring: [`task.md`](task.md). Candidate generation:
[`blocking.md`](blocking.md). Field definitions:
[`preprocessing.md`](preprocessing.md).

## Where it stands

- Features, the XGBoost matcher, holdout threshold tuning, and both
  submission writers work end to end.
- `scripts/predict.py` writes `matching_results.tsv` and
  `candidate_pairs.tsv` from a saved matcher.
- Only 20,000-entity samples have been trained. The full Source 1 fit has
  not been run.
- The measured score below predates the latest feature changes and the
  2026-09-26 preprocessing fixes. Rerun it before comparing against it.

## Commands

```bash
python scripts/train.py --sample 20000 --seed 42
python scripts/predict.py --cache-dir data/cache/train --output-dir output --model artifacts/matcher.pkl
```

On the final test run, validate both files against the test sources:

```bash
python utils/validate_submission.py --test-dir student_resource/dataset/test --check-ids
```

`train.py` blocks each batch of Source 1 entities, builds features, and writes
one parquet chunk per batch. XGBoost then reads the training rows from those
chunks. The full fit needs about 30 GB of RAM, for example a Kaggle
high-memory notebook:

```bash
python scripts/train.py --sample 0 --chunk-size 20000 --seed 42 --cache-dir /path/to/train-cache
```

Upload only the four preprocessed train files. Point `predict.py` at test
only for the final run.

## Features

One row per candidate pair. Missing comparisons are NaN, not zero. A zero
means both sides were present and disagreed, including an Andhra Pradesh
versus Telangana state pair or a different house number. France still passes
through: no state and no postal code means those features stay missing.

`FEATURE_COLUMNS`, in this order:

1. `name_exact`
2. `name_core_exact`
3. `name_jaccard`
4. `name_levenshtein`
5. `name_suffix_agree`: NaN when either side has no legal suffix
6. `name_rare_overlap`
7. `name_either_missing`
8. `addr_jaccard`
9. `addr_house_agree`
10. `addr_state_agree`
11. `addr_city_agree`
12. `addr_postal_agree`
13. `addr_either_missing`

`name_rare_overlap` uses IDF token weights fit on the training entities'
names. The weights are saved inside the matcher file, and prediction must
build features with `matcher.token_weights`. Without them the column is all
missing and holdout macro F0.5 falls from 0.880 to 0.805. Loading a matcher
file saved without weights raises an error.

Do not add or reorder columns without retraining.

## Model and threshold

- XGBoost (`xgboost==2.1.2`, Apache-2.0), fit only on candidate pairs of the
  training entities. The matcher file holds the booster as XGBoost's raw UBJ
  bytes, plus the threshold and token weights, in a small pickle. The sklearn
  wrapper is no longer pickled.
- Train and holdout are split by whole Source 1 entities, never by pairs.
- The saved threshold maximises macro F0.5 on every held-out entity. A higher
  threshold wins a tie. Predicting nothing for a singleton stays possible.
- The reported score does not reuse the entities that chose the threshold.
  The held-out entities are split in two, and each half is decided at the
  threshold tuned on the other half (`cross_fit_decisions`). The in-sample
  score is printed next to it.

## Measured

26 Sep 2026, before the column-wise feature rewrite and the 2026-09-26
preprocessing fixes. 20,000 Source 1 entities against all Source 2/3 targets,
16,000 fit / 4,000 holdout, frozen blocking recipe.

| Holdout macro F0.5 | Overall | India | US |
| --- | ---: | ---: | ---: |
| Each half at the other half's threshold (reported) | **0.878** | 0.809 | 0.923 |
| Threshold chosen on the same entities (in-sample) | 0.880 | 0.814 | 0.922 |

- Pair precision 0.954, pair recall 0.789.
- Of the score lost, 0.081 is partially matched entities, 0.033 is matched
  entities predicted empty, and 0.008 is singletons given a false match
  (33 of 233).
- The saved threshold was 0.48. The two halves chose 0.58 and 0.50, and an
  earlier run chose 0.59. The score is flat across that range, so threshold
  tuning will not recover much.
- The oracle ceiling of the same candidates is about 0.954. The gap has to
  come from features and the model.

## List length

`python scripts/train.py --sample 20000 --seed 42 --compare`, 26 Sep 2026:
the same 20,000 Source 1 entities and 4,000-entity holdout as
`reports/matcher_holdout_26sep2026.pdf`, trained on the top 50 and scored at
each K. The reported score decides each holdout half at the other half's
threshold.

| Holdout macro F0.5 | Top 20 | Top 30 | Top 50 |
| --- | ---: | ---: | ---: |
| Original 13 features, 15 keys, name-only ranking (PDF) | 0.893 | 0.893 | 0.896 |
| All 19 features, 15 keys, name-only ranking (PDF) | 0.914 | 0.915 | 0.919 |
| Original 13 features, 16 keys, skeleton ranking | 0.896 | 0.896 | 0.895 |
| **All 19 features, 16 keys, skeleton ranking** | **0.924** | **0.924** | **0.925** |
| Candidates per entity | 19.6 | 28.8 | 45.3 |

- With the skeleton ranking, top 20 is 0.0008 below top 50, within holdout
  noise. **`SUBMITTED_TOP_K` is 20**, and a normal `train.py` run now trains
  on the top 20, like prediction. `--compare` still builds the top 50 so it
  can score each K.
- All 19 features at top 20: India 0.887 (was 0.860), US 0.947. Pair
  precision 0.970, pair recall 0.855 against a candidate ceiling of 0.947.
  The matcher still skips true pairs.
- `name_phonetic` alone added 0.014 on these candidates (0.895 → 0.909),
  up from 0.008 on the old ones: more cross-script true pairs now reach the
  matcher.

## Open items

Most important first. Tick an item in the commit that fixes it.

- [x] Save the token weights with the matcher.
- [x] Report the holdout score at thresholds the scored entities did not
  choose.
- [x] `scripts/predict.py`, `run_pipeline`, and `write_matching_results` write
  both TSVs with LF line endings. Predicted matches come from the candidates.
- [x] Both writers reject an id that is not Source 1 on the key or Source 2/3
  in the list. The candidate writer also writes every required Source 1 row.
- [x] Build the target blocking keys once. Query chunks join against that index.
- [x] Features align both sides once and score edits with `cpdist`. Address
  columns are computed from whole columns, not two DataFrame lookups per pair.
- [x] The threshold search groups pairs by entity once, then scores the grid.
- [x] Training and tests share `suffix_agreement` and `as_text`.
- [x] A missing legal suffix is unknown in `name_suffix_agree`, not a disagreement.
- [x] The booster is stored with XGBoost's own bytes, not a pickled sklearn wrapper.
- [x] Rerun the list-length comparison on the all-16 candidates with the
  skeleton ranking. Top 20 and top 50 are tied within noise, so K is locked
  at 20 (see "List length" below).
- [ ] Rerun the 20k holdout on the 2026-09-26 preprocessing and the latest
  feature code, and replace the table above.
- [ ] Train on more than the 20k default sample.
- [ ] France: mask state, city, and postal code on some training pairs, and
  decide where the IDF weights are fit. Fitting them on the scored split's own
  names needs a team decision because it reads test names.
- [ ] Compare coarse skeletons in the phonetic feature, using
  `coarse_skeleton()` from `blocking/exact_blocking.py`, so blocking and
  features apply the same rules. The feature uses the raw skeleton today. In
  blocking, the coarse one made about 3× as many missed cross-script pairs
  identical (638 against 218).
- [ ] Add features: character n-gram TF-IDF, `token_set_ratio`, the glued name,
  DBA variants, fuzzy house number, and candidate context (rank, blocking
  votes, similarity to the entity's other strong candidates).
- [ ] Drop `name_either_missing`. Names are never empty, so it has zero importance.
- [ ] Rename `name_levenshtein`. It is `fuzz.ratio` (Indel), not Levenshtein.
- [ ] Measure the rule that one Source 2/3 record matches only one Source 1
  entity. It changed nothing on 20k entities; it needs all of Source 1
  blocked at once.

## Rules carried over

- Validate on held-out Source 1 entities, never on random pairs.
- Choose the threshold by macro F0.5 over entities, not by pair accuracy.
- State or house-number disagreement is evidence, never an automatic
  rejection.
- Predicted matches must be a subset of the entity's candidates.
- Retrain whenever blocking changes: the matcher learns from the candidate
  set it is trained on.
