# Research RAG

Research-paper RAG built in four measurable phases.

## Architecture

```text
PDF papers -> chunking -> Qdrant dense + BM25 sparse retrieval + RRF
-> top 20 chunks -> CrossEncoder reranker -> top 5 chunks
-> Groq -> answer with source/page citations
```

## Run

```bash
python3 phase1_naive_rag/naive_rag.py
python3 phase2_hybrid/hybrid_rrf.py
python3 phase3_reranking/reranker.py
python3 phase4_grounding/grounding.py
python3 -m evaluation.evaluate
```

## Streamlit research assistant

Run the web interface from the repository root:

```bash
streamlit run streamlit_app.py
```

Upload PDFs in the sidebar and select **Process documents** to add new papers to the existing local hybrid Qdrant index. Set `GROQ_API_KEY` in `.env` for question answering. Answers include source passages and page metadata; **Retrieval Details** shows the available hybrid candidates, CrossEncoder ranking, and final LLM context. The current Qdrant hybrid API does not expose separate dense, BM25, or RRF results.

## Results on the fixed 24-question benchmark

| Phase | Method | Metric |
|---|---|---|
| 1 | Dense vector-only | Source Recall@5: 19 / 20 (95%) |
| 2 | Dense + BM25 + RRF | Source Recall@20: 20 / 20 (100%) |
| 3 | Hybrid + CrossEncoder | Source Recall@5: 18 / 20 (90%) |
| 4 | Citation grounding | Fully grounded: 15 / 20 (75%); hallucinated: 1 / 20 (5%); abstention: 4 / 4 (100%) |

The benchmark has 20 answerable research-paper questions and 4 deliberately out-of-scope questions. Manual grounding labels are in `evaluation/results/phase4_grounding_results.json`; these small-corpus results are not a production-quality estimate.

## Phase 1 vs Phase 4 answer-quality comparison

Both systems were reviewed with the same rubric over the 20 answerable questions.

| Metric | Phase 1: vector-only | Phase 4: hybrid + reranking + citations |
|---|---:|---:|
| Fully grounded answers | 8 / 20 (40%) | 15 / 20 (75%) |
| Partially grounded answers | 1 / 20 (5%) | 3 / 20 (15%) |
| Hallucinated answers | 1 / 20 (5%) | 1 / 20 (5%) |
| Failed-to-answer cases | 10 / 20 (50%) | 1 / 20 (5%) |
| Out-of-scope abstention accuracy | 2 / 4 (50%) | 4 / 4 (100%) |

Phase 4 improved grounded-answer coverage and abstention reliability. Its measured hallucination rate did **not** decrease on this small benchmark, so the project does not claim a hallucination-rate reduction.
