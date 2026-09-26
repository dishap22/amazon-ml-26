# Data overview

Quick-reference companion — not a restatement of
[`preprocessing.md`](preprocessing.md) (the EDA evidence, decisions, and
change log) or [`task.md`](task.md) (the challenge contract). This doc only
covers what those two don't: the full train+test inventory, the country-label
distribution, and the actual code mechanics of the two normalizers. Data
itself isn't committed — see [`../data/README.md`](../data/README.md).

## 1. What's on disk

| File | Size | Rows |
| --- | ---: | ---: |
| `train/train_source1.tsv` | 210M | 2,206,821 (reference entities) |
| `train/train_source2.tsv` | 489M | 5,034,616 |
| `train/train_source3.tsv` | 504M | 5,285,603 |
| `train/train_ground_truth.tsv` | 127M | 2,206,821 (source1_id → matches) |
| `test/test_source1.tsv` | 175M | 1,732,544 |
| `test/test_source2.tsv` | 509M | 4,887,273 |
| `test/test_source3.tsv` | 506M | 5,082,316 |

- 4 columns everywhere: `entity_id` (`S1-`/`S2-`/`S3-` prefix, no separate
  source column), `business_name`, `business_address`, `country`.
- Ground truth: `source1_entity_id` + comma-separated `matched_entity_ids`
  (empty for singletons).
- TSV, and both addresses and ID lists contain literal commas — `sep="\t"`
  is mandatory.
- Row counts checked directly on 2026-09-25; train counts match
  `preprocessing.md` to within a few rows (likely embedded newlines in
  free-text fields, not a loading bug). Test-set sizes aren't in
  `preprocessing.md` (its EDA is train-only by design).

## 2. Country distribution (measured 2026-09-25, not in `preprocessing.md`)

| | train S1 | test S1 |
| --- | ---: | ---: |
| US | 1,323,633 | 663,106 |
| India | 883,188 | 809,986 |
| France | 0 | 259,452 |
| blank | 3 | 0 |

- Open label set, not an enum — France is test-only, so no France rule can be
  tuned on train without leaking.
- A few train rows have a blank `country` and fall through to the generic
  path today (untested — see §4).
- One EDA number worth adding: `##`-prefix noise (`preprocessing.md` only
  notes it occurs) hits **139,247 rows** in `train_source2.tsv` alone.

## 3. Normalizer mechanics not already spelled out in `preprocessing.md`

`preprocessing.md`'s "Implemented API" section lists the returned fields and
high-level coverage; these are the lower-level mechanics behind them.

**`normalize_addresses.py`**
- Components matching an exact placeholder set (`""`, `-`, `n a`, `na`,
  `nan`, `none`, `null`) are dropped before parsing, not just normalized.
- `house_number` prefers explicit premise markers (`house no`, `door no`,
  `plot no`, `flat no`, `shop no`, `gala no`) over a bare leading-number
  match.
- `postal_code` has no generic pattern for non-US/India countries — a 4–6
  digit guess is too easily confused with a house number, so unknown
  countries get `None` rather than a guess.
- `city` is derived positionally: the component immediately before the
  resolved `state` component (with a guard against picking a unit/premise
  component instead).
- Digit look-alike repair (`0/1/3/5/6` → `o/l/e/s/g`) only fires inside
  tokens ≥4 characters where *every* digit is a look-alike — house numbers
  and ordinals are structurally excluded, not just usually spared.

**`normalize_names.py`**
- A trailing internal-ID suffix (`#1234`, `- 1234`) is stripped before any
  other normalization.
- Dotted legal acronyms are collapsed before suffix canonicalization
  (`p.l.l.c.` → `pllc`, `l.l.c.` → `llc`, etc.) — punctuation-stripping would
  otherwise leave stray one-letter tokens.
- `co` is only canonicalized to `company` when it's the *trailing* token,
  since mid-string `co` usually means "co-op."
- `name_glued` uses the domain's core (not the raw string) when the name is a
  bare URL/domain.
- `name_variants` splits on DBA/FKA/AKA/"formerly"/"trading as"/"t/a"
  markers specifically, each re-normalized and de-duplicated.
- `script` distinguishes Devanagari, Bengali, Gujarati, Tamil, Telugu,
  Kannada, and Malayalam individually (plus `latin`/`mixed`/`unknown`) — it's
  a feature, never a rule switch.

## 4. Status

**Implemented** — decisions, rationale, and the 33 passing regression tests
are all in `preprocessing.md`; not repeated here.

**Gaps not yet in `preprocessing.md`'s own limitations list:**
- France having zero country-specific rules is **not a gap — it's correct,
  per §2 above.** An earlier draft of this section pointed at four untracked
  test files (`test_normalize_fr_city.py`, `test_street_abbreviations.py`,
  `test_normalize_us_state.py`, `test_strip_legal_suffix.py`) as "the fix,"
  referencing `normalize_fr_city`, `FR_CITY_REGIONS`, etc. Those files no
  longer exist on disk, and reintroducing them would be exactly the
  test-set-derived France dictionary §2 already rules out as leaking. If
  France support is ever revisited, it must come from general French-
  language/postal knowledge only, never from inspecting the test files —
  and per the design table in `preprocessing.md`, the team's current call is
  to leave France on the generic fallback deliberately, as a live check that
  it generalizes to a country the pipeline was never customized for.
- Blank `country` (3 train rows) has no explicit test.
- Importing the preprocessing package requires `pyarrow` (pinned in
  `requirements.txt`, not installed in every environment) — an onboarding/
  `.venv`-setup gap, not a code issue.

**Already tracked in `preprocessing.md` → "Known limitations and next
work"** (not duplicated here): `city` best-effort accuracy, state/
house-number disagreement needing pairwise features, no transliteration yet,
derived columns not cached via a CLI, candidate blocking as the next stage.
