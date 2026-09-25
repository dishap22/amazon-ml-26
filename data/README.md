# Data

The competition data is **not committed** — the files are several GB. The rest of
the organiser bundle is in `student_resource/`. Each teammate places the dataset
locally under `student_resource/dataset/` (that folder is gitignored).

## Where to put which file

Put the downloaded TSVs in `student_resource/dataset/`, then copy:

| From `student_resource/`             | To                             |
| ------------------------------------ | ------------------------------ |
| `dataset/train/train_source1.tsv`     | `data/train/train_source1.tsv`     |
| `dataset/train/train_source2.tsv`     | `data/train/train_source2.tsv`     |
| `dataset/train/train_source3.tsv`     | `data/train/train_source3.tsv`     |
| `dataset/train/train_ground_truth.tsv`| `data/train/train_ground_truth.tsv`|
| `dataset/test/test_source1.tsv`       | `data/test/test_source1.tsv`       |
| `dataset/test/test_source2.tsv`       | `data/test/test_source2.tsv`       |
| `dataset/test/test_source3.tsv`       | `data/test/test_source3.tsv`       |

One-liner from the repo root:

```bash
cp student_resource/dataset/train/*.tsv data/train/
cp student_resource/dataset/test/*.tsv  data/test/
```

PowerShell:

```powershell
Copy-Item student_resource/dataset/train/*.tsv data/train/
Copy-Item student_resource/dataset/test/*.tsv  data/test/
```

## Schema

Every source file (`*_source1.tsv`, `*_source2.tsv`, `*_source3.tsv`):

| Column             | Notes                                                        |
| ------------------ | ------------------------------------------------------------ |
| `entity_id`        | Prefix gives the source: `S1-`, `S2-`, `S3-`. No source column exists. |
| `business_name`    | Abbreviations, legal suffixes, typos, transliterations        |
| `business_address` | Partial addresses, format variants, missing components, landmarks |
| `country`          | **Open set of labels.** Train has `US` and `India`; test also has `France`. |

`train_ground_truth.tsv`: `source1_entity_id` + `matched_entity_ids`
(comma-separated `S2-`/`S3-` IDs, empty for singletons).

## Reading the files

All files are tab-separated, and both addresses and ID lists contain commas.
Always pass an explicit separator — reading without it silently yields one
column containing the whole line:

```python
df = pd.read_csv("data/train/train_source1.tsv", sep="\t")
```

## Source 1 is the reference

Source 1 is deduplicated. The task is to find, for each Source 1 entity, its
matching Source 2 / Source 3 records — zero, one, or many.
