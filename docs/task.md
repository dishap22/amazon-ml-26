# The challenge: what we're being asked to deliver

Source: `6ab5628d5a817_amazon_ml_challenge_problem_statement.pdf` ("Business
Entity Resolution Challenge"), plus organiser updates noted inline below. This
file is the task contract only. Data nature/patterns:
[`data_overview.md`](data_overview.md). Preprocessing implementation:
[`preprocessing.md`](preprocessing.md).

## 1. The task

Three noisy business-record sources, no shared IDs. For every Source 1 entity
(the deduplicated reference set), find all matching Source 2/3 records — zero
(singleton), one, or many.

`country` is an **open string label**, not a fixed enum. Train has
`US`/`India` only; test adds `France`. Never hard-code, filter, or one-hot
against `{US, India}`. Every test Source 1 entity, France included, must
appear in the submission.

## 2. Required outputs

Two TSVs in `output/`, both two columns: `source1_entity_id` +
comma-separated matched/candidate IDs (empty list for singletons/no
candidates).

| File | Contents |
| --- | --- |
| `matching_results.tsv` | Final matches. `matched_entity_ids` |
| `candidate_pairs.tsv` | Blocking's final candidate set — exactly what the matcher scored at inference, not an earlier raw pass. `candidate_entity_ids` |

**Update: both files are now scored**, not just `matching_results.tsv`. The
original PDF called `candidate_pairs.tsv` audit-only; that no longer holds —
treat blocking quality as directly graded, not just a diagnostic.

Hard rules for both files:
- One row per Source 1 test entity — none missing, none duplicated.
- IDs must be `S2-`/`S3-` and exist in the **test** set — no Source 1
  self-matches, no invented IDs.
- No duplicate IDs within a row's list.
- Every ID in `matching_results.tsv` must also be in that entity's
  `candidate_pairs.tsv` row (matches ⊆ candidates).
- `utils/validate_submission.py` checks all of this against the test source
  files. Failing validation means **not evaluated at all**, regardless of
  match quality.

## 3. Scoring

Macro-averaged **F₀.₅** (β = 0.5), per Source 1 entity then averaged:

```
F_0.5 = (1.25 × Precision × Recall) / (0.25 × Precision + Recall)
```

- Precision weighted 2× over recall — a false merge costs more than a missed
  match.
- Singletons count fully: empty prediction on a true singleton = **1.0**; any
  predicted match on one = **0.0**. ~5.6% of Source 1 are singletons.
- Example: predicting `[S2-00047, S2-00193, S3-00812]` vs. truth
  `[S2-00047, S3-00812]` → Precision 2/3, Recall 1.0, F₀.₅ ≈ 0.714.
- No test ground truth exists — self-score on a held-out slice of *train*
  Source 1 entities using this same formula before trusting any change.

## 4. Scale matters

The full sizes are the real target, not a dev sample — see `data_overview.md`
for exact counts: train is ~2.2M Source 1 × 5.0M Source 2 × 5.3M Source 3
rows; test is ~1.7M × 4.9M × 5.1M.

- A naive all-pairs comparison (2.2M × 10M+) is computationally impossible —
  blocking has to cut this down algorithmically, not just work on a sample.
- Runtime and memory at full scale are part of what's being judged now, since
  both output files are scored (§2) and must be produced end-to-end for the
  entire test set.
- Anything validated only on a small sample (a notebook slice, a dev subset)
  needs to be re-measured at full scale before it's trusted — a rule or model
  that's fast/accurate on 20k rows can still be infeasible at 5M+.

## 5. Leaderboard mechanics

- **During the challenge**: upload `matching_results.tsv`; scores a **public**
  leaderboard on a subset of test.
- **After the challenge**: a **private** leaderboard scores the remaining
  test subset — this decides final rankings.
- We always submit predictions for the full test set; the split happens on
  their end.

## 6. Final submission package

```
<team_name>_submission.zip
├── output/
│   ├── matching_results.tsv
│   └── candidate_pairs.tsv
├── code/business_entity_resolution/
│   ├── src/
│   ├── README.md          # exact run steps, data → blocking → matching → output
│   └── requirements.txt   # pinned versions
└── Documentation_template.md
```

`code/business_entity_resolution/` must be self-contained: anyone regenerates
both output files from raw train/test data using only that folder.
`Documentation_template.md` must cover methodology, blocking strategy, model
architecture, feature engineering — no page limit, depth over brevity.

## 7. Hard constraints (reject, not just low score)

1. Output format must match §2 exactly.
2. `matched_entity_ids`/`candidate_entity_ids` only reference test Source 2/3
   IDs — no self-matches, no invented IDs.
3. Every Source 1 test entity must appear.
4. No duplicate IDs in a list, no duplicate `source1_entity_id` rows.
5. **Final model must be MIT/Apache-2.0 licensed and ≤ 8B parameters.**

## 8. Fair play — strictly prohibited

No external DB, API, or service to look up or resolve business identities:
no commercial ER APIs, no government registry lookups, no geocoding for
address normalization, no external data augmentation. Code and methodology
are reviewed; external lookup evidence is **immediate disqualification**.

## 9. Tips (from the spec)

- Blocking sets the recall ceiling — nothing downstream recovers a match
  blocking never produced as a candidate.
- Useful similarity families: Jaccard, Levenshtein, TF-IDF cosine, on both
  name and address views.
- Country-specific address handling matters.
- Weigh precision over recall (F₀.₅).
- Don't neglect singletons (§3).
- Validate output format locally before spending a submission on it.
