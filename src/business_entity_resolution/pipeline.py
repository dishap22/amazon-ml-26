"""End-to-end pipeline: load -> normalise -> block -> featurise -> match -> write.

Entry points live in scripts/train.py and scripts/predict.py; this module holds
the shared stages so both paths run identical preprocessing and blocking.
"""


def load_sources(data_dir, split: str):
    """Load source1/2/3 TSVs for `split` ("train" or "test").

    All challenge files are tab-separated and contain commas inside fields,
    so they MUST be read with an explicit sep="\t".
    """
    raise NotImplementedError


def load_ground_truth(path) -> dict[str, set[str]]:
    """Read train_ground_truth.tsv into {source1_entity_id: {matched ids}}."""
    raise NotImplementedError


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
