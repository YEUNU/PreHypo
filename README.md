# PreHypo: Financial Document Question Answering with Two Types of Hypothetical Questions and a Preconstructed Chunk Graph

**PreHypo: 두 유형의 가상질문과 사전에 구성한 청크 그래프를 활용한 금융 문서 질의응답**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![ACK 2026](https://img.shields.io/badge/KIPS%20ACK%202026-Best%20Paper%20Award%20(%EC%9A%B0%EC%88%98%EB%85%BC%EB%AC%B8%EC%83%81)-blue)

- **Venue**: Annual Conference of Korea Information Processing Society (KIPS ACK 2026), Nov. 5–7, 2026, Sejong University — **Best Paper Award (우수논문상)**
- **Authors**: Yeun Woo Sung (성연우), GiYong Kim (김기용), Chanwoo Kim (김찬우) — Korea University (고려대학교)

Reference implementation of **PreHypo**, a GraphRAG framework for financial document QA whose advantage on FinanceBench comes from indexing-time structure preservation, dual hypothetical questions ($Q^-$ / $Q^+$), and a preconstructed chunk graph. The query path is a thin two-stage hybrid retrieve over a graph built once offline — no agent loop, no reflection, no refinement.

---

## What this repository is

Four indexing-time designs, evaluated on [FinanceBench](https://github.com/patronus-ai/financebench):

1. **Topology-Preserving VLM OCR** — financial tables rendered as Markdown and converted to structured natural-language statements per page group.
2. **Adaptive Context-Aware Chunking** — page-cluster boundaries respected, with a rolling header (first-group anchor + up to 3 preceding group summaries) provided during hypothetical-question generation.
3. **Predictive Knowledge Mapping** — every chunk receives dual hypothetical-query annotations ($Q^-$ for self-contained facts, $Q^+$ for cross-chunk dependencies), indexed in separate channels.
4. **Rank-Based HOP Edges Pre-Built Offline** — chunk-to-chunk semantic edges are computed once via a cross-encoder reranker (`s(i, j) = R(concat(Q_i^+), text(c_j)) >= 0.4`, up to 5 outgoing links); the query path never expands the graph dynamically.

The query path is deliberately thin: two-stage hybrid retrieve ($Q^-$ / body with conditional $Q^+$ / $Q^-$ expansion), rerank, deterministic 1-hop traversal over the pre-built `NEXT`/`HOP` edges, and a single LLM synthesis call (up to 8 chunks) with inline citations and abstention when evidence is insufficient.

---

## Main Results (ACK 2026 — FinanceBench, n=150, 5-fold mean ± SD)

Seed `42`, 5 folds of 30 queries each.

### Table 1: Overall System Comparison

| System | J ↑ (Correct / 150) | J\|Att ↑ | H ↓ | H\|Att ↓ | Att | PgM ↑ |
|---|---|---|---|---|---|---|
| **PreHypo** | **0.32 ± 0.07** (48) | **0.59 ± 0.12** | 0.17 ± 0.08 | 0.30 ± 0.14 | 0.55 ± 0.04 | **0.19 ± 0.07** |
| HopRAG | 0.19 ± 0.06 (29) | 0.38 ± 0.10 | 0.13 ± 0.04 | 0.26 ± 0.13 | 0.50 ± 0.06 | 0.04 ± 0.04 |
| MS-GraphRAG | 0.19 ± 0.05 (28) | 0.24 ± 0.07 | 0.32 ± 0.06 | 0.40 ± 0.08 | 0.80 ± 0.05 | 0.03 ± 0.04 |
| Naive RAG | 0.05 ± 0.02 (8) | 0.09 ± 0.02 | **0.04 ± 0.01** | **0.07 ± 0.02** | 0.59 ± 0.08 | 0.00 ± 0.00 |

### Table 2: Retrieval Configuration Comparison (PreHypo)

| Retrieval Configuration | J ↑ (Correct / 150) | H ↓ | Att |
|---|---|---|---|
| **PreHypo (Full)** | **0.32 ± 0.07** (48) | 0.17 ± 0.08 | 0.55 ± 0.04 |
| $Q^-$-only | 0.30 ± 0.07 (45) | 0.17 ± 0.06 | 0.55 ± 0.09 |
| $Q^+$-only | 0.22 ± 0.06 (33) | **0.13 ± 0.04** | 0.44 ± 0.09 |

`J|Att` / `H|Att` are conditional metrics over attempted queries (substantive response or judged correct, not abstention).

**Models used in ACK 2026**:
- OCR: `LightOnOCR-1B-1025`
- Generator: `Qwen3-4B-Instruct-2507` (shared across all 4 systems)
- Embedding: `Qwen3-Embedding-0.6B` (1024-dim, shared across all 4 systems)
- Reranker: `Qwen3-Reranker-0.6B` (PreHypo HOP edge scoring & retrieval rerank)
- LLM Judge: `gpt-5.5-2026-04-23`

PreHypo achieves the highest `J` (0.32), `J|Att` (0.59), and `PgM` (0.19), while its hallucination rate `H` (0.17) is higher than HopRAG (0.13) and Naive RAG (0.04), matching the findings reported in the ACK 2026 paper. Note that this repository also contains additional experimental utilities (MultiHop-RAG scripts, indexing ablation toggles, and paired bootstrap analysis scripts) added beyond the 4-page ACK 2026 conference paper.

---

## Repository layout

```
prehypo/
├── main.py                          # single CLI entry point (--mode index|benchmark|ocr)
├── cli/
│   ├── index.py                     # indexing runner
│   └── benchmark.py                 # benchmark runner (single + multi-seed)
├── core/
│   ├── config.py                    # RAGConfig — env-driven thresholds
│   ├── neo4j_service.py             # async Neo4j driver lifecycle
│   ├── vllm_client.py               # vLLM + OpenAI routing
│   └── schemas.py
├── models/
│   ├── prehypo/                     # the paper's system
│   │   ├── graphrag.py              # GraphRAG facade; run_workflow() is the query entry point
│   │   ├── indexing/                # §3.1 — ocr, chunking, knowledge_mapping (Q-/Q+), hop_edges, graph_writer
│   │   ├── retrieval/               # §3.2 — hybrid (RRF), rerank, traversal, retrieve, rewrite, text_utils
│   │   └── schemas.py / state.py / trace.py
│   ├── naive/                       # baseline (sentence chunking + vector search)
│   ├── hoprag/                      # baseline (runtime hop traversal via official HopRAG)
│   └── ms_graphrag/                 # baseline (community-report retrieval via graphrag package)
├── utils/
│   ├── abstain.py                   # honest-abstain detection (3-way FinanceBench taxonomy)
│   ├── metrics.py                   # combined judge + hallucination call
│   ├── prompts/                     # indexing + retrieval + judge prompts
│   └── io.py / formatters.py / parsers.py / reporting.py / ocr_tools.py / tool_definitions.py
├── data/
│   ├── prepare_financebench.py      # download/build the FinanceBench corpus + queries
│   └── prepare_multihoprag.py       # download/build the MultiHop-RAG corpus + queries
├── scripts/                         # lib.sh (resolve_python, wait_for_server), port-probe, env-check
├── tests/                           # chunking / retrieval / rolling-summary / live-integration
├── run_servers.sh                   # start Neo4j + vLLM (gen / gen2 / ocr / embed / rerank)
├── run_index.sh / run_benchmark.sh / run_ocr.sh   # low-level, dataset-agnostic
├── run_financebench.sh              # per-dataset entry: ocr|index|benchmark|all
├── run_multihoprag.sh               # per-dataset entry: index|benchmark|all
├── run_all_indexing_parallel.sh     # full paper indexing matrix
├── run_all_benchmark_parallel.sh    # full paper benchmark matrix
├── pyproject.toml                   # canonical dependency list (uv-managed)
└── README.md
```

---

## Installation

```bash
# Python 3.12+ (pinned in .python-version). The env is managed with uv.
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install -e .   # vllm, torch, transformers, neo4j, flashinfer, ...
.venv/bin/python -m spacy download en_core_web_sm   # required by the hoprag baseline

# Neo4j 5.x — Docker is simplest:
docker run -d --name prehypo-neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/<your_password> neo4j:5

# Configure env vars
cp .env.example .env
# Required: NEO4J_PASSWORD, OPENAI_API_KEY (for the LLM judge)
```

`pyproject.toml` is the canonical dependency list and includes the vLLM / Torch / transformers stack needed by `run_servers.sh` to serve the local generation, embedding, and reranker models. The run scripts auto-discover `.venv/bin/python` (override with `PYTHON_BIN`), so you do not need to activate the venv.

vLLM servers are launched by `run_servers.sh` (separate processes for generation, embeddings, and reranker; ports listed in `scripts/probe_ports.py`).

---

## Quick start

```bash
# 0) Download FinanceBench (questions + document metadata + SEC PDFs).
#    Use --download-pdfs to fetch the 150 source PDFs into data/finance_pdfs/.
python3 data/prepare_financebench.py --download-pdfs
# Produces:
#   data/financebench_open_source.jsonl
#   data/financebench_document_information.jsonl
#   data/financebench_queries.json
#   data/finance_pdfs/*.pdf

# 1) Start services (Neo4j + vLLM gen / embed / rerank / ocr)
#    Default GPU placement targets a 2-GPU box. Single GPU? Put all on GPU 0:
#    GEN_GPU=0 EMBED_GPU=0 RERANK_GPU=0 OCR_GPU=0 ./run_servers.sh all
./run_servers.sh all

# 2) OCR the PDFs into a Markdown corpus
./run_ocr.sh --convert_tables

# 3) Build the PreHypo index
./run_index.sh --model prehypo --corpus-tag prehypo_full

# 4) Benchmark
./run_benchmark.sh --model prehypo --corpus-tag prehypo_full

# 5) Stop services
./stop_servers.sh all
```

Result JSON is written to `data/results/<timestamp>/prehypo/<corpus_tag>/*.json` and includes per-query details, category breakdowns, the FinanceBench 3-way label (Correct / Incorrect / Refusal), and aggregate metrics.

### Per-dataset entrypoints

`run_financebench.sh` and `run_multihoprag.sh` wrap the steps above with each
dataset's corpus, queries, and tags so you don't pass them by hand:

```bash
./run_servers.sh all            # services first (both datasets)

# FinanceBench (PDFs → OCR → index → benchmark, all four strategies)
python3 data/prepare_financebench.py --download-pdfs
./run_financebench.sh ocr
./run_financebench.sh all       # index + benchmark

# MultiHop-RAG (plain text, no OCR)
python3 data/prepare_multihoprag.py            # downloads corpus + full queries
./run_multihoprag.sh all                       # index all 4 + benchmark (sample200)
./run_multihoprag.sh benchmark --queries full  # or the full 2556-query set
```

`data/multihoprag_sample200_queries.json` (balanced 50×4) ships in the repo; the
full corpus and 2556-query set are regenerated by `prepare_multihoprag.py`. (The
optional `--queries smoke` set needs a local mini-corpus not included in clones.)

---

## Reproducing the paper experiments

```bash
# Index all four systems on the full corpus
./run_all_indexing_parallel.sh --full

# Run the benchmark matrix
./run_all_benchmark_parallel.sh --full
```

PreHypo ablations (single indexing component disabled per run) are driven by environment toggles read in `core/config.py`:

| Variable | Default | Effect when set to `false` |
|---|---|---|
| `RAG_ABLATION_TABLE` | `true` | Tables left as raw OCR text instead of Markdown |
| `RAG_ABLATION_CHUNKING` | `true` | Fixed-length chunking instead of adaptive |
| `RAG_ABLATION_SUMMARY` | `true` | Rolling context header removed |
| `RAG_ABLATION_Q_PLUS` | `true` | Stage 2 Q⁺ expansion disabled |
| `RAG_ABLATION_Q_MINUS` | `true` | Stage 1 Q⁻ channel disabled |

Each ablation lives under its own corpus tag (e.g. `prehypo_full_no_chunk`) so indexed graphs never collide.

---

## Key hyperparameters

Full list in `core/config.py`; key defaults used in ACK 2026:

| Parameter | Value | Where |
|---|---|---|
| `τ_page` | 0.5 | adaptive chunking (page-cluster threshold) |
| `τ_chunk` | 0.65 | adaptive chunking (sentence cohesion threshold) |
| `τ_r` | 0.4 | reranker threshold (used identically in HOP build and query rerank) |
| `L_hop` | 5 | max outgoing HOP edges per source chunk |
| `K_hop` | 15 | HOP candidate pool per source chunk |
| Stage 1 weights | 0.7 / 0.3 | $Q^-$ / body |
| Stage 2 weights | 0.6 / 0.4 | $Q^+$ / $Q^-$ support |
| RRF `k` | 60 | $w_v=1.3$, $w_t=1.0$ |
| Embedding dim | 1024 | Qwen3-Embedding-0.6B |

---

## What is intentionally **not** in this repository

The ACK 2026 PreHypo system does not include a reflective agent loop. An earlier draft of this work explored a five-stage Perception/Planning/Execution/Reflection/Refinement loop on top of the same indexing pipeline; in our final measurements the loop was net-negative on PreHypo itself and at best baseline-dependent across the four GraphRAG systems we tried. The ACK 2026 paper reports the retrieval-only configuration and the code here mirrors that decision.

---

## Citation

```bibtex
@inproceedings{sung2026prehypo,
  title     = {{PreHypo}: Financial Document Question Answering with Two Types of Hypothetical Questions and a Preconstructed Chunk Graph},
  author    = {Sung, Yeun Woo and Kim, GiYong and Kim, Chanwoo},
  booktitle = {Proceedings of the Annual Conference of Korea Information Processing Society Conference (KIPS) 2026 (ACK 2026)},
  year      = {2026},
  note      = {Best Paper Award (우수논문상)}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
