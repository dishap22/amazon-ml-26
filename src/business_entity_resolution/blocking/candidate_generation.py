"""Candidate generation — unions the blocking strategies into one candidate set.

The output of this stage is exactly what `output/candidate_pairs.tsv` records:
the final candidate list the matching model runs inference over, not an
earlier pass that gets filtered later.

Watch both sides of the trade-off:
  - recall ceiling: true matches dropped here can never be recovered
  - reduction ratio: candidates must stay small enough to score
"""


def generate_candidates(source1_records, source2_records, source3_records):
    """Yield (source1_entity_id, candidate_entity_id) pairs."""
    raise NotImplementedError


def write_candidate_pairs(pairs, path) -> None:
    """Write candidate_pairs.tsv — one row per Source 1 entity, comma-joined IDs.

    Every Source 1 entity needs a row, including those with no candidates.
    """
    raise NotImplementedError


def recall_ceiling(pairs, ground_truth) -> float:
    """Fraction of true matches present in the candidate set. Diagnostic only."""
    raise NotImplementedError
