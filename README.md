# FactKG — GraphRAG Evaluation

Knowledge graph-grounded fact verification using FactKG, DBpedia 2015 and Llama-3 8B Instruct (4-bit).

## Architecture

```mermaid
flowchart LR
 A[FactKG claim] --> B[Dataset entity linking]
 B --> C[DBpedia subgraph retrieval]
 C --> D[Llama-3 reasoning]
 D --> E[Verdict and evaluation]
 E --> F[Persistent checkpoints]
```

## Recorded results

| Metric | Value |
|---|---:|
| Claims evaluated | 9,041 |
| Accuracy | 73.50% |
| Mean latency | 13.52 s/claim |
| Recorded errors | 217 |

| Claim type | Accuracy |
|---|---:|
| Existence | 79.52% |
| Multi claim | 75.83% |
| Numerical | 75.51% |
| Negation | 64.99% |
| Multi hop | 63.72% |

These are historical notebook outputs, not a newly reproduced benchmark. Claim types may overlap. No comparative hallucination-reduction result is established here.

## Reproduction

Open [the original notebook](notebooks/factkg-final-fixed.ipynb) in Kaggle with GPU acceleration. Attach the FactKG test pickle (`factkg_test.pickle`) and DBpedia graph (`dbpedia_2015_undirected_light.pickle`) under Kaggle inputs. Use only trusted pickle files. The notebook installs dependencies and loads `unsloth/llama-3-8b-Instruct-bnb-4bit`. Review checkpoint/reset settings before running. The notebook uses Kaggle-specific paths and is preserved with its recorded outputs. Dependencies are not version-locked; datasets and model weights are not included.

## References

- [FactKG](https://github.com/jiho283/FactKG)
- [DBpedia](https://www.dbpedia.org/)
- [Model](https://huggingface.co/unsloth/llama-3-8b-Instruct-bnb-4bit)
