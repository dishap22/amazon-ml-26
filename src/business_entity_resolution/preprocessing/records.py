"""Batch preprocessing for source DataFrames.

Raw challenge columns are preserved. Derived columns are appended in bounded
chunks so preprocessing millions of records does not create one Python object
per output cell for the whole dataset at once.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from .normalize_addresses import normalize_address_parts
from .normalize_names import normalize_name_parts


REQUIRED_COLUMNS = {
    "entity_id",
    "business_name",
    "business_address",
    "country",
}

NAME_COLUMNS = [
    "name_norm",
    "name_core",
    "legal_suffix",
    "name_glued",
    "name_variants",
    "name_script",
    "name_phonetic_skeleton",
]

ADDRESS_COLUMNS = [
    "address_norm",
    "house_number",
    "unit",
    "po_box",
    "city",
    "state",
    "postal_code",
]

STRING_COLUMNS = NAME_COLUMNS + ADDRESS_COLUMNS


def _preprocess_chunk(records: pd.DataFrame) -> pd.DataFrame:
    output = records.copy()
    values: dict[str, list[object]] = {
        column: [] for column in STRING_COLUMNS
    }
    values["name_is_website"] = []
    values["address_missing"] = []

    for name, address, country in zip(
        records["business_name"],
        records["business_address"],
        records["country"],
    ):
        name_parts = normalize_name_parts(name)
        address_parts = normalize_address_parts(address, country)

        values["name_norm"].append(name_parts.name_norm)
        values["name_core"].append(name_parts.name_core)
        values["legal_suffix"].append(name_parts.legal_suffix)
        values["name_glued"].append(name_parts.name_glued)
        # Unit Separator cannot be produced by normalisation and avoids a
        # Python list-valued/object column on the 10M-row source tables.
        values["name_variants"].append("\x1f".join(name_parts.name_variants))
        values["name_script"].append(name_parts.script)
        values["name_phonetic_skeleton"].append(name_parts.phonetic_skeleton)
        values["name_is_website"].append(name_parts.is_website)

        values["address_norm"].append(address_parts.address_norm)
        values["house_number"].append(address_parts.house_number)
        values["unit"].append(address_parts.unit)
        values["po_box"].append(address_parts.po_box)
        values["city"].append(address_parts.city)
        values["state"].append(address_parts.state)
        values["postal_code"].append(address_parts.postal_code)
        values["address_missing"].append(address_parts.address_missing)

    for column in STRING_COLUMNS:
        output[column] = pd.array(values[column], dtype="string[pyarrow]")
    output["name_is_website"] = pd.array(
        values["name_is_website"],
        dtype="bool[pyarrow]",
    )
    output["address_missing"] = pd.array(
        values["address_missing"],
        dtype="bool[pyarrow]",
    )
    return output


def preprocess_records(
    records: pd.DataFrame,
    *,
    chunk_size: int = 100_000,
) -> pd.DataFrame:
    """Append deterministic name/address fields without altering raw columns.

    Parameters
    ----------
    records:
        A source DataFrame from :func:`pipeline.load_sources`.
    chunk_size:
        Maximum rows converted to temporary Python objects at once.
    """
    missing = REQUIRED_COLUMNS.difference(records.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if records.empty:
        empty = records.copy()
        for column in STRING_COLUMNS:
            empty[column] = pd.array([], dtype="string[pyarrow]")
        empty["name_is_website"] = pd.array([], dtype="bool[pyarrow]")
        empty["address_missing"] = pd.array([], dtype="bool[pyarrow]")
        return empty

    chunks = [
        _preprocess_chunk(records.iloc[start:start + chunk_size])
        for start in range(0, len(records), chunk_size)
    ]
    return pd.concat(chunks, axis=0)


def preprocess_sources(
    sources: Iterable[pd.DataFrame],
    *,
    chunk_size: int = 100_000,
) -> tuple[pd.DataFrame, ...]:
    """Apply identical preprocessing to every source table."""
    return tuple(
        preprocess_records(source, chunk_size=chunk_size)
        for source in sources
    )


def write_preprocessed_parquet(
    records: pd.DataFrame,
    path,
    *,
    chunk_size: int = 100_000,
) -> Path:
    """Write preprocessed records atomically, one chunk at a time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    writer: pq.ParquetWriter | None = None
    try:
        if records.empty:
            preprocess_records(records).to_parquet(temporary, index=False)
        else:
            starts = range(0, len(records), chunk_size)
            progress = tqdm(starts, desc=path.stem, unit="chunk", total=len(starts))
            for start in progress:
                chunk = _preprocess_chunk(records.iloc[start:start + chunk_size])
                table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema)
                writer.write_table(table)
        if writer is not None:
            writer.close()
            writer = None
        os.replace(temporary, path)
    # BaseException, not Exception: Ctrl-C is the case that matters, and a
    # KeyboardInterrupt here strands an open writer on a .tmp of hundreds of MB.
    except BaseException:
        try:
            if writer is not None:
                writer.close()
        finally:
            temporary.unlink(missing_ok=True)
        raise
    return path
