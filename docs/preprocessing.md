# Preprocessing: evidence, decisions, implementation, and change log

Run this from the repository root after activating `.venv`:

```bash
git fetch origin
git checkout sathvika/preprocessing
git pull origin sathvika/preprocessing
python scripts/preprocess.py --data-dir data/train --split train
```

Outputs are `data/cache/train/preprocessed_source1.parquet`,
`preprocessed_source2.parquet`, and `preprocessed_source3.parquet`. They are
gitignored, so every teammate runs the command locally. It takes about 15
minutes. Pass `--split test` only when scoring; do not use test rows to invent
rules.

This is the living record for name and address preprocessing. Update it in the
same commit whenever a preprocessing rule, output field, assumption, or measured
result changes. The final submission methodology should summarize this document;
this document keeps the detailed trace.

## Scope and safeguards

- Development data: **training files only**. Test files were not opened during
  EDA, rule design, or validation.
- Raw `business_name`, `business_address`, and `country` values are never
  overwritten. Preprocessing appends derived comparison fields.
- Lossy forms such as suffix-stripped names are supporting evidence, never
  unique entity identifiers.
- Country-specific parsing is selected by `country`. Unknown countries receive
  conservative generic normalization and are never filtered out.
- Internet sources informed general techniques and postal structure only. No
  external entity lookup, registry, geocoder, or pretrained address dataset is
  used.
- Every rule needs a regression test and train-only measurement before it is
  accepted.

## Training data inspected

- Source 1: 2,206,821 reference entities.
- Source 2: 5,034,616 records.
- Source 3: 5,285,603 records.
- Ground truth: 7,638,365 matched `(S1, S2/S3)` pairs.
- Approximately 5.6% of Source 1 entities are singletons.
- Approximately 26% of Source 2/3 records are unmatched distractors.
- Match-rate measurements below use a deterministic 300,000-pair sample
  (`random_state=2026`), stratified by country where stated.

## EDA findings

### Names

- Only 4.63% of true pairs have byte-identical names.
- Case, punctuation, Latin accents, legal suffix variation, websites, DBA/FKA
  forms, word order, typos, and seven Indic scripts all occur.
- Legal-suffix stripping is highly lossy:
  - It changes 66.79% of Source 1 names.
  - 41.39% of Source 1 records share their stripped core with another distinct
    Source 1 entity.
  - Examples include `Cascade`, `Cascade LLC`, `Cascade Inc`, and
    `Cascade Corp`, which all have the core `cascade`.
- Generic words such as `center` and `services` occur in legitimate names and
  injected noise. They must not be deleted globally.
- Some names are domains or handles; some are replaced completely by synthetic
  pseudo-words. Address evidence is essential for those cases.
- Indic combining marks must be preserved. Treating every non-alphanumeric
  character as punctuation corrupts names such as `आदित्य`.

### Addresses

- Only about 2% of true pairs have byte-identical addresses.
- Address components are reordered or omitted; exact string comparison is
  insufficient.
- Source 2 commonly uses uppercase and abbreviations. Source 3 commonly uses
  title case and full state names.
- House numbers may gain leading zeros, lose digits, or contain substitutions.
- Units/suites are frequently dropped.
- Exact placeholder components (`null`, `N/A`, `none`) and `##` noise occur.
- Postal codes are nearly absent in the supplied training data, so they cannot
  be a primary blocking key.
- Indian addresses contain variable premise formats, several locality levels,
  landmarks, state names/codes/native scripts, and historical state variation.
- True India pairs can disagree on `Andhra Pradesh` versus `Telangana`.
  Therefore, state disagreement cannot be a hard rejection rule.
- Distractors are hard negatives: many have highly similar business names but
  different addresses. Name similarity alone is unsafe.

## External technique review

The following sources were reviewed for methodology:

- [USPS Publication 28](https://pe.usps.com/text/pub28/): US delivery-line
  components, directional words, street suffixes, and secondary units.
- [UPU India addressing guide](https://www.upu.int/UPU/media/upu/PostalEntitiesFiles/addressingUnit/indEn.pdf):
  Indian premise, street, locality, district, state, and six-digit PIN
  structure.
- [UPU S42](https://www.upu.int/en/Postal-Solutions/Programmes-Services/Addressing-Solutions):
  common international components with country-specific templates.
- [Splink data preparation](https://moj-analytical-services.github.io/splink/demos/tutorials/01_Prerequisites.html):
  conformant fields, explicit missingness, normalization, multiple comparison
  levels, and term-frequency evidence.
- [Dedupe variable definitions](https://docs.dedupe.io/en/latest/Variable-definition.html):
  exact/fuzzy comparisons and explicit missing-value indicators.
- [Peter Christen, *Data Matching*](https://users.cecs.anu.edu.au/~Peter.Christen/publications/christen2012data-matching-book-preface-content-references.pdf):
  standardization, tokenization, component segmentation, q-grams,
  Jaro-Winkler, and blocking.
- [libpostal](https://github.com/openvenues/libpostal) was reviewed as an
  example of multilingual component parsing, but is **not used** because its
  pretrained external address data is incompatible with the conservative
  interpretation of the challenge's no-external-data rule.

### Final technique decisions

Use now:

1. Preserve raw values and derive multiple normalized views.
2. Normalize case, whitespace, punctuation, and Latin accents conservatively.
3. Preserve non-Latin scripts and expose the detected script as a feature.
4. Parse name core, legal suffix, domain/glued form, and DBA/FKA variants
   separately.
5. Parse address number, unit, PO box, locality/city, state, and postal code
   separately.
6. Use distinct US and India rules with a generic unknown-country fallback.
7. Apply ambiguous abbreviations only in context: US `St` is expanded at the
   end of a street component, not at the start of `St Louis`.
8. Represent missingness explicitly rather than treating it as disagreement.
9. Retain token views for order-independent Jaccard/containment comparisons.
10. Validate every metric both overall and by country.

Use in feature/blocking stages:

1. Exact full-value and exact component agreement.
2. Token Jaccard and containment.
3. Character q-gram TF-IDF/cosine.
4. Edit-distance and Jaro-Winkler similarity.
5. Rare-token or term-frequency weighting.
6. Multiple blocking passes with candidate recall-ceiling measurement.
7. Missing-value indicators and component-presence indicators.

Evaluate later:

- Latin-script phonetic variants.
- Indic transliteration as an additional view, never a replacement.
- Learned parsing only if trained exclusively on supplied training data and if
  it improves held-out macro F0.5.

Rejected:

- Destructive legal-suffix or generic-word deletion.
- One universal address parser for all countries.
- Hard rejection on state or house-number disagreement.
- External geocoding, business registries, entity-resolution APIs, or
  externally pretrained address parsers.
- Postal-code-only blocking.

## Implemented API

### `normalize_names.py`

- `normalize_name`: canonical full name; retains a canonical legal suffix.
- `strip_legal_suffix`: explicitly lossy supporting view.
- `normalize_name_parts`: returns:
  - `name_norm`
  - `name_core`
  - `legal_suffix`
  - `name_glued`
  - `name_variants`
  - `script`
  - `is_website`
- Latin accents are folded without deleting Indic vowel signs/viramas.
- Legal vocabulary is canonicalized only at the trailing suffix position.
- No automatic typo correction, transliteration, filler deletion, or digit
  look-alike replacement is performed.

### `normalize_addresses.py`

- `normalize_address`: canonical full address using known-country rules or a
  generic fallback.
- `normalize_address_parts`: retains `raw` and derives:
  - `address_norm`
  - `house_number`
  - `unit`
  - `po_box`
  - `city`
  - `state`
  - `postal_code`
  - `tokens`
  - `address_missing`
- US logic covers observed state name/code pairs, contextual street suffixes,
  directionals, units, PO boxes, and ZIP formats.
- India logic covers observed state codes/full/native-script names, road and
  landmark abbreviations, premise numbers, and PIN format.
- If multiple state-like components occur, the rightmost valid component wins,
  following postal ordering while still supporting state-first noise when it
  is the only state.

### `records.py`

- `preprocess_records` appends 15 Arrow-backed derived columns without changing
  raw columns or row indexes.
- Work is bounded by `chunk_size` (default 100,000) to avoid holding Python
  objects for the entire multi-million-row source.
- `preprocess_sources` guarantees identical logic across Source 1/2/3.
- DBA/FKA variants are stored in one Arrow string separated by ASCII Unit
  Separator (`\x1f`) to avoid a large Python-object column.

## Train-only validation

### Name views: 300,000 matched pairs

- Raw exact: 4.63%.
- Full normalized exact: 29.71%.
- Core exact: 45.87%.
- Core tokens equal ignoring order: 47.91%.
- Glued exact: 49.09%.
- Equal in at least one supported view: 51.13%.
- Core-only gain over full normalization: 16.16%.
- Every core-only rescued pair in this sample had differing suffixes, confirming
  that suffix is useful evidence but cannot be required to agree.

These figures measure true-pair recoverability only, not precision. The 41.39%
Source 1 core-collision rate is why `name_core` cannot be used alone.

### Address views: 150,000 matched pairs per country

US:

- Raw exact: 2.18%.
- Full normalized exact: 15.06%.
- Same tokens ignoring order: 21.47%.
- State available on both sides: 94.78%; agreement when available: 99.76%.
- House number available on both sides: 86.81%; agreement: 83.37%.
- Matched address missing: 4.73%.

India:

- Raw exact: 2.10%.
- Full normalized exact: 7.70%.
- Same tokens ignoring order: 10.66%.
- State available on both sides: 96.12%; agreement when available: 98.73%.
- House number available on both sides: 83.66%; agreement: 76.57%.
- Matched address missing: 3.88%.

### Batch performance

- A 20,000-row Source 1 sample processed at approximately 17,800 rows/second on
  the development machine.
- Output contained 19 columns (4 raw + 15 derived), with derived strings and
  booleans backed by PyArrow.
- This is a development measurement, not a guaranteed production benchmark.

## Tests and verification

Dependency-free regression tests:

```bash
.venv/bin/python tests/test_normalize_names.py
.venv/bin/python tests/test_normalize_addresses.py
.venv/bin/python tests/test_preprocess_records.py
.venv/bin/python tests/test_evaluate.py
```

Current result:

- Name tests: 10 passed.
- Address tests: 11 passed.
- Batch preprocessing tests: 5 passed.
- Existing evaluation tests: 7 passed.
- Python compilation, diff whitespace checks, and IDE lint checks pass.

## Known limitations and next work

1. The derived columns are not yet written to a reusable parquet cache by a
   command-line entry point.
2. `city` is best-effort; Indian addresses can contain several locality levels,
   and the field should be treated as locality evidence rather than absolute
   truth.
3. State and house-number disagreements need explicit pairwise features, not
   filtering.
4. No transliteration or phonetic representation has been accepted yet.
5. The next stage is candidate blocking. It must compare several safe views,
   measure recall ceiling overall/by country, and avoid `name_core`-only keys.

## Coverage of the 2026-09-25 review notes

| Observed pattern | Handling |
| --- | --- |
| Mixed-language Indian addresses and landmarks | Indic text is preserved. Stable forms `nr`/`opp`/`rd` expand to `near`/`opposite`/`road`. Landmark words stay as tokens. |
| Random symbols `- . { } [ ]` | Any character that is not a letter, number, or Indic combining mark becomes a space. |
| Digit/letter mixing such as `PR0MPT`, `Roya1` | Inside a token of at least four characters, `0/1/3/5/6` become `o/l/e/s/g` only when every digit is one of those lookalikes. House numbers and ordinals such as `2nd` stay unchanged. |
| Accents `é è ç à`, including France | Latin accents are folded on every country, including unknown countries. France is not given US or India rules. |
| `saint`/`st` and `limited`/`ltd` | `saint` becomes `st` except where a final US `st` means street. `ltd` and `limited` both become `limited` in any position. |
| Legal words injected into the middle of a name | They are canonicalised but not deleted. Only a trailing legal-suffix run is removed from `name_core`. |
| Source 2 state codes versus Source 3 full state names | Both map to the same state code. |
| Indian-script names more often in Source 2 | The same normaliser runs on every source. `name_script` records the script instead of changing rules by source. |
| Recurring French city names | No city list is hardcoded. France appears in test, and building a city dictionary from test would leak evaluation data. Generic accent, symbol, saint, and digit repairs apply. |

## Change log

### 2026-09-25 — Train EDA and design

- Created branch `sathvika/preprocessing`.
- Inspected only train Source 1/2/3 and ground truth.
- Catalogued name, address, script, missingness, distractor, and country noise.
- Reviewed challenge video; it restated the PDF and added no preprocessing
  requirements.
- Created the train-data-noise canvas.

### 2026-09-25 — Name normalization

- Implemented conservative full/core/suffix/glued/variant/script views.
- Measured suffix collisions and changed the design so suffix stripping is
  never destructive.
- Added regression tests, including Indic-mark preservation and internal legal
  words such as `Limited Edition`.

### 2026-09-25 — Address normalization and research

- Reviewed postal standards and entity-resolution literature.
- Implemented US, India, and unknown-country paths.
- Added structured address fields and regression tests.
- Audited state disagreements and changed extraction from first-valid state to
  rightmost-valid state.
- Confirmed that AP/TG disagreement occurs in true matches.

### 2026-09-25 — Review-note coverage

- Added symbol folding tests, French accent/saint handling, guarded digit repair,
  Indian landmark abbreviations, and in-place legal-word canonicalisation.
- Stopped the first full-train cache because it used the older rules.

The restarted cache completed successfully:

| Source | Rows | Time | Throughput | Cache |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2,206,821 | 159.7s | 13,819 rows/s | 374.6 MB |
| 2 | 5,034,616 | 347.1s | 14,503 rows/s | 957.3 MB |
| 3 | 5,285,603 | 378.7s | 13,958 rows/s | 977.1 MB |

Total runtime was 14.8 minutes. These files are under `data/cache/train/` and are gitignored.
- Did not add a France city dictionary or source-specific normalisers.

### 2026-09-25 — Batch integration

- Added chunked, Arrow-backed DataFrame preprocessing.
- Verified raw-column/index preservation and consistent source handling.
- Benchmarked a 20,000-row train sample.

## Required entry for every future preprocessing change

Append a dated change-log item containing:

1. The observed train-data problem and at least one example.
2. The proposed rule or derived feature.
3. Why the change is safe and what information it preserves.
4. Tests added or modified.
5. Before/after metrics overall and by country.
6. Collision or false-positive risk.
7. Whether dependencies or reproduction commands changed.
