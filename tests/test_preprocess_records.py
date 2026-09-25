"""Tests for batch preprocessing of challenge source records."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.preprocessing import preprocess_records  # noqa: E402


def sample_records() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["S1-1", "S1-2", "S1-3"],
            "business_name": [
                "Cascade, LLC",
                "Áditya Exports Pvt. Ltd.",
                "Highland DBA Umbradrex",
            ],
            "business_address": [
                "9 Market St, St Louis, MO",
                "H.NO. 127, MG Rd, Bengaluru, ಕರ್ನಾಟಕ",
                "",
            ],
            "country": ["US", "India", "France"],
        },
        index=[10, 20, 30],
    )


def test_preprocess_records_preserves_raw_columns_and_index():
    raw = sample_records()
    before = raw.copy(deep=True)
    result = preprocess_records(raw, chunk_size=2)

    pd.testing.assert_frame_equal(raw, before)
    pd.testing.assert_frame_equal(result[list(raw.columns)], before)
    assert result.index.tolist() == [10, 20, 30]


def test_preprocess_records_adds_country_aware_fields():
    result = preprocess_records(sample_records(), chunk_size=1)

    assert result.loc[10, "name_norm"] == "cascade llc"
    assert result.loc[10, "name_core"] == "cascade"
    assert result.loc[10, "legal_suffix"] == "llc"
    assert result.loc[10, "address_norm"] == "9 market street st louis mo"
    assert result.loc[10, "state"] == "MO"

    assert result.loc[20, "name_norm"] == "aditya exports private limited"
    assert result.loc[20, "house_number"] == "127"
    assert result.loc[20, "state"] == "KA"
    assert result.loc[20, "city"] == "bengaluru"

    assert result.loc[30, "country"] == "France"
    assert bool(result.loc[30, "address_missing"])
    assert result.loc[30, "name_variants"] == "highland\x1fumbradrex"


def test_derived_columns_use_arrow_backed_dtypes():
    result = preprocess_records(sample_records())
    assert str(result["name_norm"].dtype) == "string"
    assert result["name_norm"].dtype.storage == "pyarrow"
    assert str(result["address_missing"].dtype) == "bool[pyarrow]"


def test_empty_frame_gets_the_same_schema():
    result = preprocess_records(sample_records().iloc[:0])
    assert result.empty
    assert "name_norm" in result
    assert "address_norm" in result
    assert "address_missing" in result


def test_invalid_input_is_rejected():
    try:
        preprocess_records(pd.DataFrame({"business_name": ["A"]}))
    except ValueError as error:
        assert "missing required columns" in str(error)
    else:
        raise AssertionError("missing columns should raise ValueError")

    try:
        preprocess_records(sample_records(), chunk_size=0)
    except ValueError as error:
        assert "chunk_size" in str(error)
    else:
        raise AssertionError("invalid chunk size should raise ValueError")


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
