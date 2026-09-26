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
   └────────────────────────────┬─────────────────────────────┘
                                │
              3. union + de-duplicate, counting how many
                 passes found each pair ("votes")
                                │
              4. drop every block over max_block targets
                 (dropped whole, not sub-split)
                                │
              5. rank: name + address token_set_ratio
                 + 20 × votes; keep top K per entity
                                │
                                ├──► candidate_pairs.tsv     (scored)
                                │
              6. matching model ──► matching_results.tsv     (scored)
```

## The recipe: what is built, and what is submitted

**`STRATEGIES` holds 15 keys. `SUBMITTED_STRATEGIES` names 8 of them.** Stated
here and nowhere else, so the two counts cannot drift apart.

- The submitted 8, in order: `name_exact`, `core_state`, `glued_state`,
  `variants_state`, `name_token_state`, `name_prefix_state`, `name_token_city`,
  `house_street`. With `SUBMITTED_MAX_BLOCK = 50`, `SUBMITTED_TOP_K = 50`.
- They are the defaults of `generate_candidates()`, spelled out rather than
  sliced from `STRATEGIES`, so a new experimental key cannot change the
  submission.
- Excluded, measured and too expensive: `house_city`, `address_token_state`,
  `address_token`.
- Excluded, not yet measured: `house_street_num`, `address_token_state_num`,
  `glued`, `name_token_house`.

Measured for the freeze — 50,000 Source 1 entities against all 10.3M Source 2/3
records, cap 50, two seeds (2026 / 7), recorded with commit `47126d4`:

| Stage | Recall | Oracle F₀.₅ | Candidates per entity |
| --- | ---: | ---: | ---: |
| union of the submitted keys | 0.918 / 0.919 | 0.964 / 0.965 | 50.4 / 50.6 |
| then top 50 by name + address + votes | 0.900 / 0.900 | 0.954 / 0.954 | 36.6 / 36.6 |

- Two seeds agree to 0.2 points, so the choice is not a seed artefact.
- The top-50 cut costs ~1.8 points of recall and removes ~14 candidates.
- Before the cut, by country: **US 0.956** recall at 43 candidates, **India
  0.863** at 61. The India gap is the largest known hole.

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

Recall per candidate is the lens, not standalone recall. Same 50k sample
against all 10.3M targets, so group sizes are real:

| Strategy | Recall | Candidates | Recall per candidate |
| --- | ---: | ---: | ---: |
| `variants_state` | 0.32 | 2 | **0.160** |
| `core_state` | 0.47 | 5 | **0.094** |
| `glued_state` | 0.50 | 6 | **0.083** |
| `house_city` † | 0.39 | 10 | 0.039 |
| `name_exact` | 0.30 | 10 | 0.030 |
| `house_street` † | 0.67 | 36 | 0.019 |
| `name_token_city` | 0.47 | 33 | 0.014 |
| `name_prefix_state` | 0.48 | 36 | 0.013 |
| `address_token` | 0.34 | 32 | 0.011 |
| `address_token_state` | 0.60 | 66 | 0.009 |
| `name_token_state` | 0.57 | 95 | 0.006 |
| `house_street_num` | not yet measured | — | — |
| `address_token_state_num` | not yet measured | — | — |
| `glued` | not yet measured | — | — |
| `name_token_house` | not yet measured | — | — |

† Invalid as measured — the `STATE_STRATEGIES` bug below suppressed their keys.
Read as a floor.

- Name keys are 4–10× more efficient than address keys: they are the workhorse.
- Address keys have the highest *standalone* recall but buy the hard remainder
  expensively. Justify each by marginal gain, not by its own recall.
- The wildcard-state probe added ~3 points of recall pre-fix; expect less now
  that 19 more states parse.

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
  side only. Not submitted, not yet measured.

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

## Which numbers are stale

The recipe has been re-measured and frozen. The **per-strategy table has not**,
and it predates these fixes:

- **`house_street` and `house_city` sat outside `STATE_STRATEGIES`** and read
  the raw state column, so an unparseable state made the key null and the record
  emitted **no key at all** — removing the highest-recall strategy for exactly
  the records that needed it most. The set now covers `house_street`,
  `house_street_num`, `house_city` and `address_token_state_num`.
- **19 states missing from the lookup tables** — 6 US, 13 Indian. India losing
  13 to the US's 6 probably explains the India-vs-US gap.
- **6,406 US rows lost their state** to `fl` → floor and `ne` → northeast.
- **Apostrophe handling changed 51,908 Source 1 rows.**
- **Address codes corrupted** (`B106` → `blog`), and **street abbreviations not
  expanded on the generic path**, so France and unknown countries got none.

Every recall in the per-strategy table is therefore a floor, and cap/top-K were
tuned on distorted group sizes. Fix details in `preprocessing.md`.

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

- **The four newest keys are unmeasured.** Run leave-one-out before any of them
  enters the submission.
- **The per-strategy table needs a re-run** on fixed preprocessing, same 50k
  sample and seed.
- **Fuzzy pass: TF-IDF cosine vs MinHash-LSH.** `fuzzy_blocking.py` is a stub;
  `scikit-learn==1.5.2` and `datasketch==1.6.5` are pinned.
- **The submission file is written but not yet from a final recipe.**
  `write_candidate_pairs()` writes every Source 1 row and rejects non-S2/S3
  IDs; `recall_ceiling()` works. Both came from `sathvika/features`.
- **Is the no-address population worth chasing?** 4.7% of pairs, nothing but a
  possibly-misspelled name. Measure the "no address" stratum before investing.
- **"Smaller list" definition** — total pairs is what costs compute, average per
  business is what compares across teams. Report both, optimise total.
- **A phonetic key.** Preprocessing ships `name_phonetic_skeleton` and pins
  `indic_transliteration==2.3.82`; no blocking key reads it.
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
