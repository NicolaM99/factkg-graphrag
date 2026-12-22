"""Deterministic synthetic-fixture and artifact-integrity tests for FactKG GraphRAG.

These tests run completely offline without Kaggle, GPU, DBpedia/FactKG dumps, or LLM APIs.
They verify:
1. Saved notebook execution outputs and README.md metrics stay strictly consistent.
2. Any locally present JSON result/checkpoint artifacts recompute to their recorded metrics.
3. Core GraphRAG helpers (entity linking, deterministic BFS subgraph retrieval, inverse
   relation normalization, verdict parsing, checkpoint validation, metric aggregation, and
   local path resolution) behave deterministically on synthetic fixtures.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from factkg_graphrag import (
    CLAIM_TYPES,
    DEFAULT_CHECKPOINT_VERSION,
    EntityLinker,
    GraphRetriever,
    compute_evaluation_metrics,
    empty_results_by_type,
    parse_verdict_response,
    resolve_data_path,
    validate_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "factkg-final-fixed.ipynb"
README_PATH = REPO_ROOT / "README.md"


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_stream_text(cell: dict) -> str:
    parts: list[str] = []
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            parts.append("".join(output.get("text", [])))
    return "".join(parts)


# ---------------------------------------------------------------------------
# 1. Artifact & Documentation Metric Integrity Tests
# ---------------------------------------------------------------------------


def test_notebook_and_readme_metrics_match_exactly() -> None:
    """Verify README.md recorded metrics match the saved Cell 10 notebook output."""
    nb = _load_notebook()
    cells = nb["cells"]
    assert len(cells) == 11

    cell5_out = _cell_stream_text(cells[5])
    cell9_out = _cell_stream_text(cells[9])
    cell10_out = _cell_stream_text(cells[10])
    readme = README_PATH.read_text(encoding="utf-8")

    # Verify DBpedia node count and total claims in notebook outputs
    assert "Total claims: 9041" in cell5_out
    assert "DBpedia loaded. Nodes: 9913189" in cell9_out
    assert "Final checkpoint saved. Last index: 9040" in cell9_out

    # Parse overall metrics from Cell 10 output
    done_match = re.search(r"Claims evaluated\s*:\s*(\d+)\s*/\s*(\d+)\s*\(([\d.]+)%\)", cell10_out)
    acc_match = re.search(r"Accuracy\s*:\s*([\d.]+)", cell10_out)
    lat_match = re.search(r"Average latency\s*:\s*([\d.]+)s/claim", cell10_out)
    err_match = re.search(r"Errors\s*:\s*(\d+)", cell10_out)

    assert done_match and acc_match and lat_match and err_match
    done, total = int(done_match.group(1)), int(done_match.group(2))
    overall_acc = float(acc_match.group(1))
    avg_lat = float(lat_match.group(1))
    errors = int(err_match.group(1))

    assert (done, total) == (9041, 9041)
    assert overall_acc == pytest.approx(0.7350)
    assert avg_lat == pytest.approx(13.52)
    assert errors == 217

    # Cross-check overall metrics in README.md
    assert "9,041 / 9,041" in readme
    assert "9,913,189" in readme
    assert f"`{overall_acc:.4f}`" in readme
    assert f"{overall_acc * 100:.2f}%" in readme
    assert f"{avg_lat:.2f} s / claim" in readme
    assert f"**{errors}**" in readme

    # Parse and cross-check all 5 category metrics from Cell 10 output
    category_rows = re.findall(r"\[([a-z0-9 ]+?)\s*\]\s*acc=([\d.]+)\s*n=(\d+)", cell10_out)
    parsed_categories = {
        name.strip(): (float(acc), int(count)) for name, acc, count in category_rows
    }
    assert set(parsed_categories.keys()) == set(CLAIM_TYPES)

    # Overlapping FactKG tags sum to more than 9,041
    assert sum(count for _, count in parsed_categories.values()) == 10355
    assert sum(count for _, count in parsed_categories.values()) > total

    for cat, (acc, count) in parsed_categories.items():
        assert f"`{acc:.4f}`" in readme, f"Missing accuracy for {cat} in README.md"
        assert f"{acc * 100:.2f}%" in readme, f"Missing percentage for {cat} in README.md"
        assert f"{count:,}" in readme, f"Missing sample count for {cat} in README.md"


def test_readme_config_matches_notebook_code_cell() -> None:
    """Verify key runtime configuration constants documented in README match Cell 3."""
    nb = _load_notebook()
    cell3_src = "".join(nb["cells"][3]["source"])
    readme = README_PATH.read_text(encoding="utf-8")

    expected_pairs = [
        ('MODEL_ID = "unsloth/llama-3-8b-Instruct-bnb-4bit"', "unsloth/llama-3-8b-Instruct-bnb-4bit"),
        ('CHECKPOINT_VERSION = "factkg_llama3_prompt_fixed_v1"', "factkg_llama3_prompt_fixed_v1"),
        ("RUN_SIZE = 2000", "RUN_SIZE = 2000"),
        ("MAX_TRIPLES = 80", "MAX_TRIPLES = 80"),
        ("MAX_HOPS = 1", "MAX_HOPS = 1"),
        ("MAX_NEW_TOKENS = 80", "max_new_tokens = 80"),
    ]
    for code_fragment, doc_fragment in expected_pairs:
        assert code_fragment in cell3_src
        assert doc_fragment in readme


def test_visual_assets_exist() -> None:
    """Ensure cover and social preview assets referenced by the repo are present."""
    for rel_path in (
        "docs/assets/cover.png",
        "docs/assets/cover.svg",
        "docs/assets/social-preview.png",
        "docs/assets/social-preview.svg",
    ):
        asset = REPO_ROOT / rel_path
        assert asset.is_file() and asset.stat().st_size > 0


def test_optional_local_checkpoint_recomputes_metrics() -> None:
    """If an evaluation_checkpoint.json is present locally, verify its metrics recompute cleanly."""
    checkpoint_path = REPO_ROOT / "evaluation_checkpoint.json"
    if not checkpoint_path.is_file():
        pytest.skip("Gitignored runtime checkpoint not present in clean checkout.")

    chkpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    ok, last_idx = validate_checkpoint(chkpt, DEFAULT_CHECKPOINT_VERSION)
    assert ok and last_idx >= 0

    recomputed = compute_evaluation_metrics(
        y_true=chkpt["y_true"],
        y_pred=chkpt["y_pred"],
        results_by_type=chkpt["results_by_type"],
        total_time=chkpt["total_time"],
        error_count=chkpt["error_count"],
        total_claims=len(chkpt["y_true"]),
        checkpoint_version=chkpt["checkpoint_version"],
    )
    final_results_path = REPO_ROOT / "llama3_results_final.json"
    if final_results_path.is_file():
        saved = json.loads(final_results_path.read_text(encoding="utf-8"))
        assert recomputed["Overall Accuracy"] == saved["Overall Accuracy"]
        assert recomputed["Errors"] == saved["Errors"]


# ---------------------------------------------------------------------------
# 2. Deterministic Synthetic-Fixture GraphRAG Logic Tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_kg() -> dict[str, dict[str, list[str]]]:
    """Tiny deterministic DBpedia-format graph with forward, inverse, cycle, and 2-hop edges."""
    return {
        "Ada_Lovelace": {
            "birthPlace": ["London"],
            "knownFor": ["Analytical_Engine"],
            "~influenced": ["Alan_Turing"],
        },
        "London": {
            "country": ["United_Kingdom"],
            "~birthPlace": ["Ada_Lovelace"],
        },
        "Alan_Turing": {
            "field": ["Computer_Science"],
        },
    }


def test_entity_linker_extracts_entities() -> None:
    linker = EntityLinker()
    assert linker.extract_entities({"Entity_set": ["Ada_Lovelace", "London"]}) == [
        "Ada_Lovelace",
        "London",
    ]
    assert linker.extract_entities({}) == []


def test_graph_retriever_1hop_and_inverse_normalization(synthetic_kg: dict) -> None:
    retriever = GraphRetriever(synthetic_kg)
    triples = retriever.retrieve_subgraph(["Ada_Lovelace"], max_hops=1, max_triples=80)

    assert triples == [
        ("Ada_Lovelace", "birthPlace", "London"),
        ("Ada_Lovelace", "knownFor", "Analytical_Engine"),
        ("Alan_Turing", "influenced", "Ada_Lovelace"),
    ]

    formatted = retriever.format_triples(triples)
    assert "- Ada_Lovelace [birthPlace] London" in formatted
    assert "- Alan_Turing [influenced] Ada_Lovelace" in formatted


def test_graph_retriever_2hop_avoids_cycles_and_is_deterministic(synthetic_kg: dict) -> None:
    retriever = GraphRetriever(synthetic_kg)
    run_1 = retriever.retrieve_subgraph(["Ada_Lovelace"], max_hops=2, max_triples=80)
    run_2 = retriever.retrieve_subgraph(["Ada_Lovelace"], max_hops=2, max_triples=80)

    assert run_1 == run_2
    assert ("London", "country", "United_Kingdom") in run_1
    assert ("Alan_Turing", "field", "Computer_Science") in run_1
    # Duplicate inverse edge (Ada_Lovelace, birthPlace, London) must not be repeated
    assert len(run_1) == len(set(run_1))


def test_graph_retriever_respects_max_triples_and_handles_missing_entities(
    synthetic_kg: dict,
) -> None:
    retriever = GraphRetriever(synthetic_kg)
    capped = retriever.retrieve_subgraph(["Ada_Lovelace"], max_hops=2, max_triples=2)
    assert len(capped) == 2

    empty = retriever.retrieve_subgraph(["Unknown_Entity"], max_hops=1, max_triples=80)
    assert empty == []
    assert retriever.format_triples(empty) == "No information found in the Knowledge Graph."


def test_parse_verdict_response_variants() -> None:
    supported = parse_verdict_response(
        '{"verdict": "supported", "explanation": "Matches birthPlace triple."}'
    )
    assert supported["verdict"] == "SUPPORTED"
    assert supported["error"] == ""

    refuted = parse_verdict_response(
        'Prefix text {"verdict": "REFUTED", "explanation": "Contradicts KG."}'
    )
    assert refuted["verdict"] == "REFUTED"
    assert refuted["error"] == ""

    invalid_label = parse_verdict_response('{"verdict": "MAYBE", "explanation": "Unsure."}')
    assert invalid_label["verdict"] == "REFUTED"
    assert invalid_label["error"] == ""

    truncated_json = parse_verdict_response('{"verdict": "SUPPORTED", "explanation": "Cut off')
    assert truncated_json["verdict"] == "SUPPORTED"
    assert truncated_json["raw_response"].startswith('{"verdict":')

    malformed_json = parse_verdict_response('{"verdict": "SUPPORTED", broken}')
    assert malformed_json["verdict"] == "SUPPORTED"
    assert malformed_json["error"] != ""

    ambiguous_plain = parse_verdict_response("Could be supported or refuted.")
    assert ambiguous_plain["verdict"] == "REFUTED"


def test_checkpoint_validation_and_metric_aggregation() -> None:
    results_by_type = empty_results_by_type()
    synthetic_claims = [
        ("SUPPORTED", "SUPPORTED", ["existence"]),
        ("REFUTED", "REFUTED", ["negation", "multi claim"]),
        ("SUPPORTED", "REFUTED", ["multi hop", "multi claim"]),
        ("REFUTED", "REFUTED", ["num1"]),
    ]

    y_true: list[str] = []
    y_pred: list[str] = []
    for gt, pred, tags in synthetic_claims:
        y_true.append(gt)
        y_pred.append(pred)
        for tag in tags:
            results_by_type[tag]["t"] += 1
            results_by_type[tag]["p"].append((gt, pred))

    checkpoint = {
        "checkpoint_version": DEFAULT_CHECKPOINT_VERSION,
        "last_idx": 3,
        "y_true": y_true,
        "y_pred": y_pred,
        "total_time": 40.0,
        "results_by_type": results_by_type,
        "error_count": 1,
    }
    assert validate_checkpoint(checkpoint) == (True, 3)
    assert validate_checkpoint({**checkpoint, "checkpoint_version": "old_v0"}) == (False, -1)
    assert validate_checkpoint({**checkpoint, "y_pred": y_pred[:-1]}) == (False, -1)

    metrics = compute_evaluation_metrics(
        y_true=y_true,
        y_pred=y_pred,
        results_by_type=results_by_type,
        total_time=40.0,
        error_count=1,
        total_claims=4,
    )
    assert metrics["Claims Evaluated"] == 4
    assert metrics["Progress %"] == 100.0
    assert metrics["Overall Accuracy"] == pytest.approx(0.75)
    assert metrics["Avg Latency Seconds"] == pytest.approx(10.0)
    assert metrics["Errors"] == 1
    assert metrics["existence Accuracy"] == pytest.approx(1.0)
    assert metrics["existence Samples"] == 1
    assert metrics["multi claim Accuracy"] == pytest.approx(0.5)
    assert metrics["multi claim Samples"] == 2
    assert metrics["multi hop Accuracy"] == pytest.approx(0.0)
    assert metrics["negation Accuracy"] == pytest.approx(1.0)
    assert metrics["num1 Accuracy"] == pytest.approx(1.0)


def test_resolve_data_path_local_override(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "factkg-dataset"
    nested.mkdir(parents=True)
    target = nested / "factkg_test.pickle"
    target.write_bytes(b"synthetic")

    resolved = resolve_data_path("factkg_test.pickle", search_roots=[tmp_path])
    assert resolved == target

    with pytest.raises(FileNotFoundError):
        resolve_data_path("missing.pickle", search_roots=[tmp_path])
