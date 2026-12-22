"""Deterministic, Kaggle-independent core logic extracted from the FactKG GraphRAG pipeline.

The historical Kaggle execution notebook (``notebooks/factkg-final-fixed.ipynb``) is preserved
untouched as the immutable experimental record. This module provides clean, testable,
pure-Python implementations of the entity linking, DBpedia subgraph retrieval, LLM verdict
parsing, checkpoint validation, and metric aggregation helpers.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

CLAIM_TYPES: tuple[str, ...] = (
    "num1",
    "multi claim",
    "existence",
    "multi hop",
    "negation",
)

DEFAULT_CHECKPOINT_VERSION = "factkg_llama3_prompt_fixed_v1"

Triple = tuple[str, str, str]
KGDict = Mapping[str, Mapping[str, Iterable[str]]]


class EntityLinker:
    """Extracts dataset-annotated DBpedia entities from a FactKG claim record."""

    def extract_entities(self, claim_data: Mapping[str, Any]) -> list[str]:
        entities = claim_data.get("Entity_set", [])
        if not isinstance(entities, list):
            return list(entities)
        return list(entities)


class GraphRetriever:
    """Deterministic BFS subgraph retriever over a DBpedia-format adjacency dictionary."""

    def __init__(self, kg: KGDict) -> None:
        self.kg = kg

    @classmethod
    def from_pickle(cls, kg_path: str | os.PathLike[str]) -> GraphRetriever:
        """Load a DBpedia adjacency dict from a trusted pickle file."""
        with open(kg_path, "rb") as f:
            kg = pickle.load(f)
        return cls(kg)

    def retrieve_subgraph(
        self,
        entities: Sequence[str],
        max_hops: int = 1,
        max_triples: int = 80,
    ) -> list[Triple]:
        """Retrieve up to ``max_triples`` normalized triples within ``max_hops`` of ``entities``.

        Inverse relations prefixed with ``~`` are normalized from ``(node, ~rel, tail)``
        to ``(tail, rel, node)``. Traversal uses deterministic sorted iteration and tracks
        visited nodes per hop to avoid redundant cycles on multi-hop queries.
        """
        if max_hops < 1 or max_triples < 1:
            return []

        retrieved: list[Triple] = []
        seen_triples: set[Triple] = set()

        for entity in entities:
            if entity not in self.kg:
                continue

            visited: set[str] = {entity}
            current_layer: list[str] = [entity]

            for _ in range(max_hops):
                next_layer: list[str] = []

                for node in current_layer:
                    relations = self.kg.get(node)
                    if not relations:
                        continue

                    for rel in sorted(relations.keys()):
                        for tail in sorted(relations[rel]):
                            if rel.startswith("~"):
                                triple: Triple = (tail, rel[1:], node)
                            else:
                                triple = (node, rel, tail)

                            if triple not in seen_triples:
                                seen_triples.add(triple)
                                retrieved.append(triple)

                                if len(retrieved) >= max_triples:
                                    return retrieved

                            if tail not in visited:
                                visited.add(tail)
                                next_layer.append(tail)

                current_layer = next_layer
                if not current_layer:
                    break

        return retrieved

    def format_triples(self, triples: Sequence[Triple]) -> str:
        """Format retrieved triples as bullet lines for LLM prompt grounding."""
        if not triples:
            return "No information found in the Knowledge Graph."

        return "\n".join(f"- {s} [{r}] {o}" for s, r, o in triples)


def parse_verdict_response(response: str) -> dict[str, str]:
    """Parse an LLM response into a normalized verdict dictionary.

    Mirrors the notebook's JSON-first parsing with keyword fallback, while preserving
    the raw response and recording parse errors cleanly when JSON decoding fails.
    """
    raw = (response or "").strip()
    error = ""

    match = re.search(r"\{[\s\S]*?\}", raw)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                verdict = str(parsed.get("verdict", "REFUTED")).upper().strip()
                if verdict not in ("SUPPORTED", "REFUTED"):
                    verdict = "REFUTED"
                return {
                    "verdict": verdict,
                    "explanation": str(parsed.get("explanation", "")),
                    "raw_response": raw,
                    "error": "",
                }
            error = "Parsed JSON payload is not an object."
        except json.JSONDecodeError as exc:
            error = str(exc)

    lowered = raw.lower()
    if "supported" in lowered and "refuted" not in lowered:
        verdict = "SUPPORTED"
    else:
        verdict = "REFUTED"

    return {
        "verdict": verdict,
        "explanation": raw,
        "raw_response": raw,
        "error": error,
    }


def empty_results_by_type(
    claim_types: Sequence[str] = CLAIM_TYPES,
) -> dict[str, dict[str, Any]]:
    """Create an empty per-category results accumulator matching the notebook schema."""
    return {t: {"t": 0, "p": []} for t in claim_types}


def validate_checkpoint(
    checkpoint: Mapping[str, Any],
    expected_version: str = DEFAULT_CHECKPOINT_VERSION,
) -> tuple[bool, int]:
    """Validate checkpoint schema version and prediction/label alignment."""
    if not isinstance(checkpoint, Mapping):
        return False, -1

    if checkpoint.get("checkpoint_version") != expected_version:
        return False, -1

    last_idx = checkpoint.get("last_idx", -1)
    y_true = checkpoint.get("y_true", [])
    y_pred = checkpoint.get("y_pred", [])

    if not isinstance(last_idx, int) or isinstance(last_idx, bool):
        return False, -1
    if not isinstance(y_true, list) or not isinstance(y_pred, list):
        return False, -1
    if len(y_true) != len(y_pred):
        return False, -1

    return True, last_idx


def _accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)
    return correct / len(y_true)


def compute_evaluation_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    results_by_type: Mapping[str, Mapping[str, Any]],
    total_time: float,
    error_count: int,
    total_claims: int,
    checkpoint_version: str = DEFAULT_CHECKPOINT_VERSION,
) -> dict[str, Any]:
    """Compute overall and per-category FactKG evaluation metrics."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    done = len(y_true)
    if done == 0:
        raise ValueError("Cannot compute evaluation metrics on zero evaluated claims.")
    if total_claims <= 0:
        raise ValueError("total_claims must be positive.")

    overall_acc = _accuracy(y_true, y_pred)
    avg_lat = total_time / done

    metrics: dict[str, Any] = {
        "Checkpoint Version": checkpoint_version,
        "Claims Evaluated": done,
        "Total Claims": total_claims,
        "Progress %": round(done / total_claims * 100, 2),
        "Overall Accuracy": round(overall_acc, 4),
        "Avg Latency Seconds": round(avg_lat, 4),
        "Errors": error_count,
    }

    for category, vals in results_by_type.items():
        count = vals.get("t", 0)
        pairs = vals.get("p", [])
        if count > 0 and pairs:
            cat_true = [pair[0] for pair in pairs]
            cat_pred = [pair[1] for pair in pairs]
            metrics[f"{category} Accuracy"] = round(_accuracy(cat_true, cat_pred), 4)
            metrics[f"{category} Samples"] = count

    return metrics


def resolve_data_path(
    filename: str,
    search_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> Path:
    """Resolve a dataset or KG filename across configurable local or Kaggle search roots."""
    roots: list[Path] = []
    if search_roots is not None:
        roots.extend(Path(r) for r in search_roots)
    else:
        env_dir = os.environ.get("FACTKG_DATA_DIR")
        if env_dir:
            roots.append(Path(env_dir))
        roots.extend(
            [
                Path("/kaggle/input/factkg-dataset"),
                Path("/kaggle/input"),
            ]
        )

    for root in roots:
        direct = root / filename
        if direct.is_file():
            return direct
        if root.is_dir():
            matches = sorted(root.rglob(filename))
            for match in matches:
                if match.is_file():
                    return match

    searched = ", ".join(str(r) for r in roots)
    raise FileNotFoundError(f"{filename} not found in search roots: {searched}")
