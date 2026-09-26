# Blocking plan

Blocking is the cheap filter that decides which record pairs are worth
comparing at all. The matching model then only runs on that short list.

Contract and scoring: [`task.md`](task.md). Field definitions:
[`preprocessing.md`](preprocessing.md). Data inventory:
[`data_overview.md`](data_overview.md).

## Why it exists

- All-pairs is impossible: 2.2M × 10.3M = **2.27 × 10¹³** comparisons.
- Anything blocking drops is lost permanently. Blocking sets the ceiling on our
  final score.
- `candidate_pairs.tsv` is scored directly, so a shorter list is worth points,
  not just speed.

## The arithmetic that should drive every decision

An entity with 3 true matches:

| What we predict | Precision | Recall | F₀.₅ |
| --- | ---: | ---: | ---: |
| 2 correct, 0 wrong | 1.00 | 0.67 | **0.909** |
| 3 correct, 1 wrong | 0.75 | 1.00 | **0.789** |

**Missing a true match costs less than adding a false one.** A pass that lifts
recall while dragging in look-alikes loses us points.

## Pipeline flow

```
                      2.2M Source 1 entities
                                │
   ┌────────────────────────────▼─────────────────────────────┐
   │ 1. SCOPE — how far each record's search reaches          │
   │                                                          │
   │    country        always: 0 of 7.6M true pairs cross     │
   │      │            a country boundary                     │
   │      ├─ + state   US / India, when parseable             │
   │      │            (99.4% of pairs agree)                 │
   │      └─ + "*"     no parseable state (all of France):    │
   │                   keyed "*", and queries probe "*" too   │
   └────────────────────────────┬─────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────┐
   │ 2. PASSES — all of them run; each keys a different field │
   │   name keys (hash)        address keys (hash)            │
   │   name_exact              house_street                   │
   │   glued                   house_street_num               │
   │   core_state              house_city                     │
   │   glued_state             address_token_state            │
   │   variants_state          address_token_state_num        │
   │   name_token_state        address_token                  │
   │   name_prefix_state                                      │
   │   name_token_city                                        │
   │                                                          │
   │   crossed: name_token_house (name word + house number)   │
   │   phonetic: phonetic_state (coarse skeleton + state)     │
   └────────────────────────────┬─────────────────────────────┘
                                │
              3. union + de-duplicate, counting how many
                 passes found each pair ("votes")
                                │
              4. drop every block over max_block targets
                 (dropped whole, not sub-split)
                                │
              5. rank: name + address token_set_ratio
                 + 20 × votes (cross-script names compare
                 phonetic skeletons; a missing address
                 scores 50); keep top K per entity
                                │
                                ├──► candidate_pairs.tsv     (scored)
                                │
              6. matching model ──► matching_results.tsv     (scored)
```

## The recipe: what is built, and what is submitted

**`STRATEGIES` holds 16 keys, and `SUBMITTED_STRATEGIES` names all 16.**
`SUBMITTED_MAX_BLOCK = 50`, `SUBMITTED_TOP_K = 20`. These are the defaults of
`generate_candidates()`, spelled out rather than taken from `STRATEGIES`, so a
new experimental key cannot change the submission.

Candidates are ranked by `rank_scores()` in `candidate_generation.py`:
`token_set_ratio(name) + token_set_ratio(address) + 20 × votes`. When the two
names are in different scripts and both have a phonetic skeleton, the name
part is `fuzz.ratio` of their coarse skeletons instead (`coarse_skeleton()`
in `exact_blocking.py`). Same-script pairs are scored as before. When either
side has no address, the address part is `MISSING_ADDRESS_SCORE = 50`
instead of 0 (see "Missing addresses in the ranking" below).

Measured on 2026-09-26 with the 2026-09-26 preprocessing: 50,000 Source 1
entities against all 10.3M Source 2/3 records, cap 50, two seeds (2026 / 7):

| Setup | Recall | Oracle F₀.₅ | Candidates per entity |
| --- | ---: | ---: | ---: |
| union of all 16 | 0.962 / 0.963 | 0.986 / 0.986 | 80.1 / 80.1 |
| **top 20 (submitted)** | **0.952 / 0.952** | **0.982 / 0.982** | **19.6 / 19.6** |
| top 30 | 0.957 / 0.957 | 0.984 / 0.983 | 28.8 / 28.8 |
| top 50 | 0.960 / 0.960 | 0.985 / 0.985 | 45.2 / 45.2 |
| top 20 before the missing-address score | 0.946 / 0.946 | 0.980 / 0.980 | 19.6 / 19.6 |
| 15 keys, name-only ranking, top 50 | 0.943 / 0.943 | 0.977 / 0.976 | 45.1 / 45.1 |
| earlier 8-key recipe, top 50 (seed 2026) | 0.904 | 0.956 | 37.3 |

- The two seeds agree to 0.1 points.
- Union recall by country: India 0.936, US 0.980 (seed 2026).
- **K is locked at 20.** Top 20 beats the previous top 50 at less than half
  the list. The trained matcher scored 0.924 holdout macro F₀.₅ at top 20,
  0.924 at top 30 and 0.925 at top 50 on these candidates (details in
  `matching.md`). The 0.0008 gap is within holdout noise, and the organisers
  rank a shorter candidate file higher when scores are close. That is about
  43M candidate pairs on full train instead of about 100M.

What the two cross-script changes add, seed 2026 (seed 7 agrees to 0.1 points):

| Recall after the cut | Top 20 | Top 30 | Top 50 |
| --- | ---: | ---: | ---: |
| 15 keys, name-only ranking | 0.920 | 0.930 | 0.943 |
| 15 keys, skeleton ranking for cross-script pairs | 0.942 | 0.947 | 0.953 |
| 16 keys (+ `phonetic_state`), skeleton ranking | **0.946** | 0.951 | 0.957 |
| Cross-script true pairs only: first row → last row | 0.42 → 0.77 | 0.50 → 0.78 | 0.62 → 0.80 |
| India: first row → last row | 0.845 → 0.910 | 0.865 → 0.918 | 0.893 → 0.925 |

- Before the fix, blocking found 77% of cross-script true pairs but the
  top-20 cut kept only 42%: `token_set_ratio` scores "Aditya Traders" against
  "आदित्य ट्रेडर्स" at 0, so same-script look-alikes outranked the true match.
- Taking `max(name, skeleton)` for every pair scored within 0.001 of the
  cross-script-only rule. The cross-script-only rule was kept because it
  leaves same-script ranking untouched (Rama and Ramu share a skeleton).
- The raw skeleton makes about a third as many missed pairs identical as the
  coarse one (218 against 638).
- Ranking cost: 4M pairs in about 25 s, plus about 50 s once to build coarse
  skeletons for all 10.3M targets in the target index.
- A trimmed 9-key recipe that dropped the keys adding no new pairs lost to
  all 15 at every K (top 20: 0.908 against 0.920 recall). Those keys find the
  true pairs again, and the 20-point vote bonus keeps them above the cut.
  Judge a key by recall after the cut, not only by new pairs in the union.

The first freeze (8 keys, commit `47126d4`, old preprocessing) measured 0.900
recall, 0.954 oracle F₀.₅ and 36.6 candidates per entity at top 50.

### Missing addresses in the ranking

A Source 2/3 record with no address scored 0 on address similarity, the same
as two addresses that share nothing. Blocking found 82% of the true pairs
whose target has no address (4.3% of all true pairs), but the top-20 cut kept
only 61%: look-alikes that had an address outranked them.

Options measured on 2026-09-26, 16 keys with the skeleton ranking, top 20,
seeds 2026 / 7:

| Address part when either side has no address | Recall | Oracle F₀.₅ | No-address recall | Has-address recall |
| --- | ---: | ---: | ---: | ---: |
| 0 (before) | 0.946 / 0.946 | 0.980 / 0.980 | 0.61 / 0.62 | 0.961 |
| 30 | 0.951 / 0.950 | 0.981 / 0.981 | 0.73 / 0.73 | 0.961 |
| 40 | 0.952 / 0.952 | 0.982 / 0.981 | 0.76 / 0.76 | 0.960 |
| **50 (submitted)** | **0.952 / 0.952** | **0.982 / 0.982** | 0.78 / 0.79 | **0.960** |
| 60 | 0.953 / 0.953 | 0.982 / 0.982 | 0.80 / 0.80 | 0.960 |
| the pair's name part again (name counted twice) | 0.951 / 0.951 | 0.981 / 0.981 | 0.82 / 0.82 | 0.957 |

- 50 and 60 tie on oracle F₀.₅. 50 was kept as the smaller change: it
  leaves cross-script and has-address pairs very slightly better.
- Counting the name twice rescues the most no-address pairs but overshoots:
  a no-address record with a merely fair name jumps above candidates with
  good name and address evidence.
- Has-address recall is seed 2026 only; the other columns are both seeds.

Proposed and not tested, because 50 was good enough:

- The name part scaled by 0.5 or 0.75 in place of the address.
- 50 only when the name part is at least about 70, else 0.
- 50 only when the Source 2/3 side is missing (the Source 1 side almost
  never is).
- Votes divided by the number of strategies that could fire for the pair: a
  record with no address can only collect name votes.
- Reserved slots: the best 17 by score plus the best 3 no-address candidates.

## Routing

- **Never route an entity by its own fields.** State is missing on the Source 1
  side in only 0.14% of pairs, so the deficient side is nearly always the
  Source 2/3 record: an entity with a perfect address routinely has its true
  match in the no-address pool, and nothing about the entity says so. A record
  simply emits no key for a pass whose fields it lacks.
- **Run-all, not cascade.** `_union()` runs every strategy for every entity. If
  a cascade is ever tried, matching is one-to-many (median 3 matches, 80.5% of
  entities match in *both* sources), so an early exit must trigger on having
  *enough* candidates, never on having any.

## What each pass buys, and at what price

Seed 2026, 50k sample against all 10.3M targets, cap 50, 2026-09-26
preprocessing. "Alone" is the key on its own. "Adds" is what the union of
all 15 loses when only that key is removed (before the top-K cut).
`phonetic_state` was measured afterwards against the other 15.

| Strategy | Recall alone | Candidates alone | Adds recall | Adds candidates |
| --- | ---: | ---: | ---: | ---: |
| `name_exact` | 0.283 | 4.9 | +0.0001 | +2.5 |
| `core_state` | 0.468 | 4.8 | 0.0000 | 0.0 |
| `glued_state` | 0.500 | 5.0 | +0.0007 | +0.1 |
| `variants_state` | 0.325 | 2.3 | +0.0001 | +0.1 |
| `name_token_state` | 0.426 | 15.7 | +0.0067 | +10.1 |
| `name_prefix_state` | 0.375 | 11.9 | +0.0033 | +6.5 |
| `name_token_city` | 0.518 | 12.7 | +0.0108 | +9.7 |
| `house_street` | 0.658 | 13.2 | 0.0000 | 0.0 |
| `house_city` | 0.433 | 4.8 | +0.0004 | +0.6 |
| `address_token_state` | 0.397 | 9.7 | 0.0000 | 0.0 |
| `address_token` | 0.204 | 5.0 | +0.0003 | +1.5 |
| `house_street_num` | 0.669 | 18.6 | +0.0008 | +1.6 |
| `address_token_state_num` | 0.565 | 16.7 | +0.0044 | +1.9 |
| `glued` | 0.420 | 4.7 | +0.0002 | +1.8 |
| `name_token_house` | 0.566 | 11.0 | +0.0022 | +8.9 |
| `phonetic_state` | 0.339 | 3.1 | +0.0042 | +0.8 |

- `house_street` and `address_token_state` add no new pairs because their
  `_num` versions build the same keys plus address words that contain digits.
  `core_state` adds none because `glued_state` finds all its pairs.
- They stay in the submission for their votes (see the recipe section).

## France

Test-only, so no France recall exists or can be measured from train. Read off
the code:

- No state table, so `state` is empty. It is keyed `*` and queries probe `*`,
  so two French records still meet on every state-keyed pass.
- Only `name_token_city` and `house_city` emit **no key at all** — both need a
  city. Every other key fires.
- Sharpness degrades, not reach: `name_prefix_state` is 5 letters alone,
  `name_token_state` one common word, `address_token_state` collapses onto
  `address_token`. Their blocks swell and the cap drops them.
- Still sharp: `name_exact`, `glued`, `core_state`, `glued_state`,
  `variants_state`, `house_street`, `name_token_house`.
- `glued` is the only forgiving name key needing neither state nor city. It
  catches the two cases `glued_state` misses: both states present but
  disagreeing (Andhra Pradesh vs Telangana), and state missing on the *query*
  side only. Submitted since 2026-09-26; on train it adds +0.0002 recall to the
  union, and France cannot be measured.

## What the data says

Train only. Country and ground-truth-shape figures are full-population (all
7,638,365 true pairs). State and script figures come from a 400,977-pair random
sample (seed 20260925).

| Measurement | Value | What it decides |
| --- | --- | --- |
| True pairs crossing a country | **0** of 7,638,365 | Country is a free hard split (~48% fewer comparisons) |
| Cost of scoping by state | **~5.2%** of pairs | 4.69% missing + ~0.5% genuine disagreement |
| …recovered by the wildcard-state probe | the 4.69% | ~0.5% genuinely lost to disagreement |
| State agrees when present both sides | 99.44% (US 99.88 / India 98.78) | A *cheap* scope, not a free one |
| State missing on the **S1** side only | **0.14%** | Why entities can't route on their own fields |
| Of missing-state pairs, side has *no address at all* | **93.7%** | That population is name-only |
| Cross-script name pairs | 6.48% overall, **16.2%** of India, 0% US | Name similarity is blind to these |
| …of those, address present both sides | **100%** (state agrees 98.68%) | Address keys already reach them |
| Matches per S1 entity | median 3, p99 8, max 11 (≤5 S2, ≤6 S3) | Caps the useful list length |
| Every matched ID across all entities | **distinct** | Each S2/S3 record has at most one owner — in train |
| Singletons | 5.59% | Must be able to output an empty list |
| Distractors (match nothing) | 26.6% of S2, 25.4% of S3 | Name similarity alone is unsafe |
| Byte-identical names / addresses in true pairs | 4.63% / ~2% | Exact equality is hopeless alone |
| S1 names sharing a core with another entity | **41.39%** | Never block on `name_core` alone |
| Reduction ratio, every strategy | 0.9999+ | Useless for comparing strategies; report it anyway, the organisers use it |

## Shortening the list

From the first (pre-fix) sweep:

- **Union of every pass**: 0.964 recall / 0.986 oracle F₀.₅ at 252 candidates
  per business (~556M pairs full-scale) — accurate, far too long.
- **Cap sweep**: 50 → 0.944 recall at 63/business; 200 → 0.964 at 252; 500 →
  0.976 at 724.
- **Top-K exposed the real bottleneck**: a *larger* cap made results worse
  (top-50 recall 0.923 at cap 50 vs 0.900 at cap 500). Look-alikes crowd the
  true match out of the top K, so the weak point is the score, not the keys.
  `cap = 50` is optimal *given a weak scorer*; the optimum moves when it improves.

Two ranker ideas written down but not built:

- **Cross-pair context.** No S2/S3 record is owned by two S1 entities in train,
  so a record claimed by many entities is a generic look-alike. A prior and a
  ranker feature, never a hard constraint — optimal assignment is O(n³).
- **Per-business list length.** Strong evidence gets 2–3 candidates, hopeless
  cases 0, ceiling ~20 (true p99 is 8).

## Fixes behind the 2026-09-26 re-measurement

Every table above was measured after these fixes. On the earlier 8-key recipe
they added 0.4 points of recall (0.900 → 0.904 at top 50):

- **`house_street` and `house_city` sat outside `STATE_STRATEGIES`** and read
  the raw state column, so an unparseable state made the key null and the record
  emitted **no key at all** — removing the highest-recall strategy for exactly
  the records that needed it most. The set now covers `house_street`,
  `house_street_num`, `house_city` and `address_token_state_num`.
- **19 states missing from the lookup tables** — 6 US, 13 Indian. This did
  not close the India-vs-US gap: with the earlier 8 keys, India stayed at 0.858
  union recall against 0.964 for the US.
- **6,406 US rows lost their state** to `fl` → floor and `ne` → northeast.
- **Apostrophe handling changed 51,908 Source 1 rows.**
- **Address codes corrupted** (`B106` → `blog`), and **street abbreviations not
  expanded on the generic path**, so France and unknown countries got none.

Fix details in `preprocessing.md`.

## How to measure: `scripts/blocking_experiments.py`

One script produces every strategy, union, cap and top-K number here. Queries
are a seeded sample of Source 1; targets are **all** Source 2/3 records, so
block sizes are real.

- Each strategy alone, the running union, and **leave-one-out** — so passes are
  chosen on marginal contribution.
- Per row: recall, oracle F₀.₅, candidates per entity (mean / p50 / p99 / max),
  pair quality, reduction ratio. Per cap: projected full-train pairs, peak RSS.
- `--max-block` sweeps several caps in one run; keys are built once per strategy,
  so a sweep costs barely more than one cap.
- `--topk` re-ranks three ways (votes; name; name + address + votes).
- Recall by ground-truth stratum — no address, no state, cross-script, country —
  because aggregate recall hides which population the misses are in.
- `--composition` splits wrong candidates into planted distractors vs. records
  owned by another entity. Fakes dominating means the ranker needs address
  evidence; someone else's record means it needs sharper names.
- `--show-misses` prints missed true pairs; `--out` appends every row to a CSV.

```bash
python scripts/blocking_experiments.py --sample 50000 --max-block 50 200 \
    --topk 50 --composition --out artifacts/blocking.csv
```

## Still open

- **Cross-script names:** 0.812 union recall and 0.77 after the top-20 cut, on
  7.4% of true pairs. Only 22% of the still-missed pairs have identical coarse
  skeletons, but 94% have a skeleton on both sides, so a fuzzy match on
  skeletons (shared q-grams rather than equality) could recover more. Tamil
  and Malayalam have no skeleton.
- **The matcher shares the cross-script blind spot.** Its name features also
  score about 0 across scripts. It needs a skeleton-similarity feature that
  reuses `coarse_skeleton()`.
- **Fuzzy pass: TF-IDF cosine vs MinHash-LSH.** `fuzzy_blocking.py` is a stub;
  `scikit-learn==1.5.2` and `datasketch==1.6.5` are pinned.
- **The submission file is written but not yet from a final recipe.**
  `write_candidate_pairs()` writes every Source 1 row and rejects non-S2/S3
  IDs; `recall_ceiling()` works. Both came from `sathvika/features`.
- **No-address targets:** 4.3% of true pairs. With the missing-address score,
  0.78 are kept after the top-20 cut, but blocking finds only 0.824 at all.
  The misses have very similar names (token_set_ratio ≥ 90 for 68% of them)
  but no state, so they sit in the country-wide `*` pool where shared name
  words form blocks far over the cap. A name q-gram pass restricted to
  no-address targets is being prototyped.
- **`--show-misses` crashes on Windows** with `UnicodeEncodeError` on an
  Indic-script name, after every metric is computed and before `--out` is
  written. Set `PYTHONIOENCODING=utf-8` until the script's stdout is fixed.
- **"Smaller list" definition** — total pairs is what costs compute, average per
  business is what compares across teams. Report both, optimise total.
- **A locality fallback for France.** Nothing extracts one today.

## Rules carried over

- Never block on `name_core` alone.
- State or house-number disagreement is evidence for the model, never an
  automatic rejection — true India pairs disagree on Andhra Pradesh vs.
  Telangana.
- Every Source 1 entity needs a row in `candidate_pairs.tsv`, including those
  with zero candidates.
- The ranker must stay visibly cheaper than the matching model. Hiding the real
  model inside candidate generation would not survive the organisers' audit.

## Techniques referenced

Method only — no external data, service, or pretrained model is used, per the
fair-play rule in `task.md`.

- [Blocking and Filtering Techniques for Entity Resolution](https://arxiv.org/pdf/1905.06167) — pair completeness, block purging and filtering.
- [Meta-Blocking](https://helios2.mi.parisdescartes.fr/~themisp/publications/tkde13-metablocking.pdf) — pruning comparisons within a block collection.
- [Super Fast String Matching in Python](https://bergvca.github.io/2017/10/14/super-fast-string-matching.html) — n-gram TF-IDF with sparse top-k cosine.
- [Indexing Techniques for Record Linkage](https://users.cecs.anu.edu.au/~christen/publications/christen2011indexing.pdf) — standard blocking, sorted neighbourhood, q-grams.
