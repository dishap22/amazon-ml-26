"""End-to-end pipeline: load -> normalise -> block -> featurise -> match -> write.

Entry points live in scripts/train.py and scripts/predict.py; this module holds
the shared stages so both paths run identical preprocessing and blocking.
"""

import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Arrow-backed strings: one compact buffer per column instead of a Python
# object per cell -- the 10M-row S2/S3 tables don't fit in RAM otherwise.
STR_DTYPE = "string[pyarrow]"
_ARROW_STRINGS = {pa.string(): pd.StringDtype("pyarrow"),
                  pa.large_string(): pd.StringDtype("pyarrow")}


def _cache_path(tsv_path: Path, cache_dir) -> Path:
    cache_dir = Path(cache_dir) if cache_dir else tsv_path.parent.parent / "cache"
    return cache_dir / tsv_path.parent.name / (tsv_path.stem + ".parquet")


def read_tsv(path, cache_dir=None, use_cache: bool = True) -> pd.DataFrame:
    """Read one challenge TSV with every column kept as exact text.

    - sep="\\t": fields contain commas.
    - dtype=str: no numeric guessing, so PIN "011001" keeps its leading zero.
    - keep_default_na=False: "", "null", "NA" stay literal strings instead of
      becoming NaN ("NA" can be a real name; missingness is decided in
      preprocessing, not by pandas).

    The first read is cached as parquet under data/cache/<split>/ and reused
    while it is newer than the TSV.
    """
    path = Path(path)
    cache = _cache_path(path, cache_dir)
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        # Plain pd.read_parquet hands back string[python]; map Arrow strings
        # explicitly so the cached frame keeps the compact dtype.
        return pq.read_table(cache).to_pandas(types_mapper=_ARROW_STRINGS.get)

    df = pd.read_csv(path, sep="\t", dtype=STR_DTYPE, keep_default_na=False,
                     quoting=3)  # QUOTE_NONE: a stray " must not swallow the tab
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, cache)  # never leave a half-written cache behind
    return df


def load_sources(data_dir, split: str, cache_dir=None):
    """Load source1/2/3 TSVs for `split` ("train" or "test").

    Returns (source1, source2, source3) DataFrames with columns entity_id,
    business_name, business_address, country -- all string[pyarrow].
    """
    data_dir = Path(data_dir)
    return tuple(read_tsv(data_dir / f"{split}_source{i}.tsv", cache_dir)
                 for i in (1, 2, 3))


def load_ground_truth(path, cache_dir=None) -> dict[str, set[str]]:
    """Read train_ground_truth.tsv into {source1_entity_id: {matched ids}}.

    Every Source 1 entity is a key; singletons map to an empty set.
    """
    gt = read_tsv(path, cache_dir)
    return {s1: set(m.split(",")) if m else set()
            for s1, m in zip(gt["source1_entity_id"], gt["matched_entity_ids"])}


def run_pipeline(data_dir, output_dir, split: str = "test", matcher=None):
    """Run the full pipeline and write both output TSVs.

    Writes matching_results.tsv (scored) and candidate_pairs.tsv (the exact
    candidate set fed to the model). Every Source 1 entity gets exactly one
    row in both files, empty list included.
    """
    raise NotImplementedError


def write_matching_results(matches, source1_ids, path) -> None:
    """Write matching_results.tsv, one row per Source 1 entity."""
    raise NotImplementedError
