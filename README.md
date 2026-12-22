![FactKG — GraphRAG — Knowledge-graph-grounded fact verification](docs/assets/cover.png)

# FactKG — GraphRAG

Knowledge-graph-grounded fact verification pipeline combining **FactKG**, **DBpedia 2015**, and **4-bit quantized Llama-3 8B Instruct**.

[Evaluation Notebook](notebooks/factkg-final-fixed.ipynb) · [Core Module](src/factkg_graphrag/core.py) · [Fixture Tests](tests/test_factkg_artifacts_and_logic.py) · [Dependencies](requirements.txt)

---

## Overview

This repository evaluates structured graph retrieval over **DBpedia 2015** (`9,913,189` nodes) to verify natural-language claims from the **FactKG** test benchmark (`Supported` vs. `Refuted`) using `unsloth/llama-3-8b-Instruct-bnb-4bit` with deterministic decoding and fault-tolerant batch checkpointing.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["FactKG Claim"] --> B["Dataset Entity Linking<br/>(Entity_set)"]
    B --> C["1-Hop DBpedia Retrieval<br/>(MAX_HOPS=1, MAX_TRIPLES=80)"]
    C --> D["Llama-3 8B Instruct (4-bit)<br/>(T=0.0, greedy decoding)"]
    D --> E["Verdict Parsing & Metrics"]
    E --> F["Persistent JSON Checkpoints<br/>(every 100 claims)"]
```

### Methodological Details

- **Entity Grounding:** Resolves candidate DBpedia nodes directly from FactKG's dataset-provided `Entity_set` annotations (`EntityLinker`).
- **Subgraph Extraction:** Runs undirected 1-hop breadth-first traversal (`MAX_HOPS = 1`, capped at `MAX_TRIPLES = 80` triples per claim) over `dbpedia_2015_undirected_light.pickle`, normalizing inverse relations (`~rel`).
- **LLM Verification:** Formats retrieved triples into an evidence-grounded prompt evaluated by `unsloth/llama-3-8b-Instruct-bnb-4bit` (`torch.float16`, `temperature = 0.0`, `do_sample = False`, `max_new_tokens = 80`).
- **Checkpointing:** Persists incremental progress to `evaluation_checkpoint.json` every `100` evaluated claims (`RUN_SIZE = 2000` per Kaggle session) to support multi-session execution across all `9,041` test claims.

---

## Recorded Evaluation Results

Metrics below are verified directly from the saved final execution output (Cell 10) of [`notebooks/factkg-final-fixed.ipynb`](notebooks/factkg-final-fixed.ipynb); the full 9,041-claim GPU benchmark was not re-run during this documentation audit.

### Overall Benchmark Summary

| Metric | Recorded Value |
| :--- | ---: |
| Claims evaluated | **9,041 / 9,041** (100.0%) |
| Overall accuracy | **73.50%** (`0.7350`) |
| Mean inference latency | **13.52 s / claim** |
| Recorded runtime / parse errors | **217** |

### Accuracy by Reasoning Category

| Claim Reasoning Type | Sample Count (`n`)* | Accuracy |
| :--- | ---: | ---: |
| **Existence** | 1,299 | **79.52%** (`0.7952`) |
| **Multi-claim** | 3,293 | **75.83%** (`0.7583`) |
| **Numerical (`num1`)** | 2,376 | **75.51%** (`0.7551`) |
| **Negation** | 1,314 | **64.99%** (`0.6499`) |
| **Multi-hop** | 2,073 | **63.72%** (`0.6372`) |

*\*FactKG assigns overlapping reasoning tags per claim, so category counts sum to more than 9,041.*

---

## Limitations and Interpretation

- **1-Hop Retrieval Bound:** Constraining graph traversal to `MAX_HOPS = 1` (`MAX_TRIPLES = 80`) keeps context compact and latency bounded on commodity GPUs, which directly explains why single-hop `Existence` claims reach `79.52%` while `Multi-hop` claims drop to `63.72%`.
- **Oracle Entity Linking:** The pipeline uses FactKG's `Entity_set` keys rather than an unconstrained end-to-end named-entity disambiguator on raw text.
- **Scope of Claims:** No ungrounded LLM-only baseline or comparative hallucination-reduction percentage is evaluated in this repository.

---

## Recorded Environment & Reproduction

### Verified Notebook Execution Environment

Extracted directly from the saved execution metadata and configuration cells of [`notebooks/factkg-final-fixed.ipynb`](notebooks/factkg-final-fixed.ipynb) (no historical package versions have been invented):

| Parameter | Recorded Value |
| :--- | :--- |
| **Platform / Accelerator** | Kaggle Notebook (`nvidiaTeslaT4`) |
| **Python Kernel** | `Python 3.12.12` (`papermill 2.7.0`) |
| **Final Checkpoint Run** | `2026-05-20` (`20,926.5 s` / ~5.8 hours wall-clock) |
| **Model Identifier** | `unsloth/llama-3-8b-Instruct-bnb-4bit` (`torch.float16`, `device_map="auto"`) |
| **Decoding Settings** | `temperature = 0.0`, `do_sample = False`, `max_new_tokens = 80` |
| **Graph Retrieval Config** | `MAX_HOPS = 1`, `MAX_TRIPLES = 80` over `dbpedia_2015_undirected_light.pickle` (`9,913,189` nodes) |
| **Checkpointing Config** | `RUN_SIZE = 2000`, `CHECKPOINT_VERSION = "factkg_llama3_prompt_fixed_v1"`, save interval `100` claims (`RESET_CHECKPOINT = False`, `IGNORE_INPUT_CHECKPOINTS = False`) |

### Reproduction Steps

1. Open [`notebooks/factkg-final-fixed.ipynb`](notebooks/factkg-final-fixed.ipynb) in a GPU-enabled Kaggle environment.
2. Mount the FactKG test split (`factkg_test.pickle`) and DBpedia 2015 light graph (`dbpedia_2015_undirected_light.pickle`) under `/kaggle/input/factkg-dataset/` (only load pickle files from trusted sources, as Python `pickle` deserialization can execute arbitrary code).
3. Review `RESET_CHECKPOINT`, `IGNORE_INPUT_CHECKPOINTS`, `RUN_SIZE`, and checkpoint input/output paths before running.
4. Package names are listed in [`requirements.txt`](requirements.txt) without historical version pins (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `langchain`, `langchain-community`, `langchain-huggingface`, `networkx`, `scikit-learn`); note that `networkx` and `langchain-community` were included in the original Kaggle install cell but are not imported directly in the notebook, and Cell 0's summary table lists `RUN_SIZE = 1500` while executed Cell 3 runs `RUN_SIZE = 2000`. Exact reproduction depends on compatible library versions plus external dataset/model availability.

### Local Verification (Offline Synthetic Fixtures)

Reusable pure-Python GraphRAG helpers (`EntityLinker`, `GraphRetriever`, `parse_verdict_response`, `validate_checkpoint`, `compute_evaluation_metrics`, and `resolve_data_path`) are extracted in [`src/factkg_graphrag/core.py`](src/factkg_graphrag/core.py) without modifying the historical notebook. To run the offline artifact-integrity and synthetic-graph tests (no Kaggle, GPU, or external downloads required):

```bash
pip install pytest
pytest -v
```

---

## References and Licensing Note

- Kim, J., et al. (2023). *FactKG: Fact Verification via Reasoning on Knowledge Graphs* (ACL 2023) — [jiho283/FactKG](https://github.com/jiho283/FactKG)
- [DBpedia Knowledge Base](https://www.dbpedia.org/)
- [unsloth/llama-3-8b-Instruct-bnb-4bit](https://huggingface.co/unsloth/llama-3-8b-Instruct-bnb-4bit)

No standalone open-source `LICENSE` file is currently bundled in this repository (standard copyright defaults apply); FactKG, DBpedia, and Meta Llama-3 weights remain governed by their respective upstream licenses.
