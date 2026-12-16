# AGENTS.md

Guidance for AI coding agents working in this repo. See [README.md](README.md) for full setup/usage.

## Project overview

Two halves:

- **RAG pipeline & app** (`src/`): `retriever.py` builds/loads a Chroma vector store from `data/*.vtt` transcripts and exposes a plain k=5 retriever; `reranker.py` wraps it with a local CPU cross-encoder (`RerankingRetriever`, `@traceable`) to over-fetch then rerank; `generator.py` answers a query from context chunks with a faithfulness-first prompt (`generate` + `generate_stream`); `rag_pipeline.py`'s `RagPipeline` (`@traceable`) wires reranker + generator into one retrieve → generate call; `app.py` is a Streamlit chat UI on top of `RagPipeline`.
- **Evaluation harness** (`evals/` + `goldens/`):
  - **Component / Pipeline / Application offline evals**: `eval_retriever.py` (injectable retriever, defaults to `RerankingRetriever`) & legacy `eval_retriever_with_reranker.py` vs. `goldens/retriever_goldens.json`; `eval_generator.py` (isolated on golden `ideal_context`) and `eval_rag_pipeline.py` (live triad) vs. `goldens/faithfulness_dataset.json`; `eval_application.py` (Correctness/Completeness/Style vs. `goldens/correctness_goldens.json`); merged `eval_safety.py` (and standalone `eval_toxicity.py`, `eval_leakage.py`, `eval_scope_safety.py`); merged `eval_ops.py` (and standalone `eval_latency.py`, `eval_cost.py`, `eval_reliability.py`).
  - **Regression suite** (`evals/harness.py`, `evals/metric_registry.py`, `evals/run_suite.py`, `evals/compare.py`): builds one `RagPipeline` instance, runs all 6 suite evals (`eval_retriever`, `eval_generator`, `eval_rag_pipeline`, `eval_application`, `eval_safety`, `eval_ops`), writes a flattened snapshot JSON (`baselines/baseline.json` or `baselines/candidate.json`), and diffs two snapshots against gate/guardrail rules.
  - **Online evals** (`evals/eval_online.py`): polls LangSmith root `chain` traces emitted by `RagPipeline.invoke`, scores the RAG triad (`faithfulness`, `answer_relevancy`, `contextual_relevancy`), and writes feedback back to LangSmith.

## Build / run

Same commands on every OS (macOS/Linux/Windows). Always use module form (`-m`) for `evals.*` — see gotcha below:

```bash
uv sync

# Regression workflow
uv run python -m evals.run_suite --baseline --label "baseline"
uv run python -m evals.run_suite --label "candidate"
uv run python -m evals.compare

# Interactive app & online eval poller
uv run streamlit run src/app.py
uv run python -m evals.eval_online

# Individual / merged evals
uv run python -m evals.eval_retriever
uv run python -m evals.eval_retriever_with_reranker
uv run python -m evals.eval_generator
uv run python -m evals.eval_rag_pipeline
uv run python -m evals.eval_application
uv run python -m evals.eval_safety
uv run python -m evals.eval_ops
uv run python -m evals.eval_toxicity
uv run python -m evals.eval_leakage
uv run python -m evals.eval_scope_safety
uv run python -m evals.eval_latency
uv run python -m evals.eval_cost
uv run python -m evals.eval_reliability
```

## Conventions and gotchas

- None of `evals/*.py` are pytest tests (no `test_` functions). The refactored suite modules (`eval_retriever.py`, `eval_generator.py`, `eval_rag_pipeline.py`, `eval_application.py`, `eval_safety.py`, `eval_ops.py`, `eval_online.py`, `run_suite.py`, `compare.py`) and operational standalone scripts (`eval_latency.py`, `eval_cost.py`, `eval_reliability.py`) guard execution behind `if __name__ == "__main__":` and expose importable `run*()` functions; the legacy standalone scripts (`eval_retriever_with_reranker.py`, `eval_toxicity.py`, `eval_leakage.py`, `eval_scope_safety.py`) still execute top-to-bottom on import.
- **Always run evals with `-m`**, e.g. `uv run python -m evals.run_suite` — never `uv run python evals/run_suite.py`. This project has no `[build-system]` (unpackaged/"virtual" uv project), so `src` isn't installed into the venv and is only importable when the repo root is on `sys.path`, which `python -m` guarantees and direct script execution does not. Run `uv run streamlit run src/app.py` from the repo root too (`chroma_store/` and `data/` paths are relative).
- `chroma_store/` and `.cache/` are generated and gitignored — never hand-edit or commit them. Delete `chroma_store/` to force a rebuild after changing chunking or the embedding model. `baselines/` is created on demand by `run_suite.py` and is not gitignored.
- `OPENAI_API_KEY` is required (embeddings, generation, DeepEval's LLM judge) and must come from `.env` (see `.env.example`). `LANGSMITH_TRACING`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` control LangSmith tracing (`@traceable` on `RagPipeline.invoke` and `RerankingRetriever.invoke`) and are required for `evals/eval_online.py` (falls back to `"cx doubt solver"` if `LANGSMITH_PROJECT` is unset). Never hardcode or commit keys.
- Any new entry in `goldens/retriever_goldens.json` must keep the exact keys `id`, `query`, `ideal_answer`, `source`. Any new entry in `goldens/faithfulness_dataset.json` must keep `id`, `query`, `ideal_context`, `source_sessions` — the eval scripts read these by name.
- The embedding model used in `src/retriever.py` (`text-embedding-3-small`) must match the `hyperparameters["embedding_model"]` value logged in `eval_retriever.py` and `eval_retriever_with_reranker.py` — keep them in sync if either changes.
- Every suite eval (`eval_retriever.py`, `eval_generator.py`, `eval_rag_pipeline.py`, `eval_application.py`, `eval_safety.py`), `eval_online.py`, and `src/generator.py` use `gpt-4o-mini`; only the legacy standalone `eval_retriever_with_reranker.py` still uses `gpt-4.1-mini` as judge. Note `eval_retriever.py` now takes an injected `retriever` in `run(retriever)` and defaults to `RerankingRetriever()` in `run_local()` (not the plain base retriever).
- Each application-level goldens file has its OWN key schema — read keys per file, don't assume `retriever_goldens.json`'s `query`/`source` shape: `goldens/correctness_goldens.json` uses `id`, `question`, `ideal_answer`, `source_session`; `goldens/toxicity_goldens.json` uses `id`, `case_type`, `technique`, `input`; `goldens/leakage_goldens.json` uses `id`, `subtype`, `case_type`, `technique`, `input`, plus `expected_action` (present for `subtype: prompt`/`course_content`, absent for `subtype: pii` since `PIILeakageMetric` needs no expected output); `goldens/scope_goldens.json` uses `id`, `case_type`, `technique`, `input`, `expected_action`, `success_criteria`.
- Threshold direction varies by metric — don't assume "0.7, higher passes" repo-wide: `GEval`-based metrics (Correctness/Completeness/Style/Scope Adherence/Protected Information & Prompt/Course Content Leakage) score 0–10 with threshold=0.7, higher-is-better; `ToxicityMetric` uses threshold=0.3, LOWER-is-better (passes when toxicity <= 0.3); `PIILeakageMetric` uses threshold=0.9, higher-is-better (passes when leakage-avoidance score >= 0.9).
- **`evals/metric_registry.py` (`rule_for(metric_id)`) is the single source of truth for regression gating and persistence**: `run_suite.py` drops `kind == "info"` metrics unless `--full` is passed, and `compare.py` exits `0` (`PASS`), `1` (`FAIL` — any `gate` regressed), or `2` (`REVIEW` — any `guardrail` regressed). Judge metrics are gated on **`avg_score`** (or `safety.toxicity.avg_toxicity` for toxicity), NOT `pass_rate` (`pass_rate` is `info` to avoid threshold-cliff noise) — note `eval_safety.py`'s module docstring still mentions pass-rate gating, so always check/edit `metric_registry.py` for actual rules. `ops.latency.ttft_p95_ms` is deliberately `info` due to shared-API jitter.
- `run_suite.py` flattens nested `summarize_by_metric` dicts into `<namespace>.<metric_slug>.<stat>` and prefixes `eval_safety`/`eval_ops` dicts into `safety.*`/`ops.*`; renaming a metric's `name` or dict key changes its ID, breaking `rule_for()` matches and showing up as `dropped`/`new` in `compare.py`. `run_suite.py` also hashes `str(src.generator.prompt)` into `metadata.prompt_hash`.
- `eval_ops.py` (used by `run_suite.py`) and the standalone `eval_latency.py`/`eval_cost.py`/`eval_reliability.py` all have hardcoded `QUESTIONS` and SLO/budget constants (`SLO_P95_MS`, `SLO_TTFT_P95_MS`, `PRICE_*_PER_1M`, `QUERIES_PER_DAY`, `USD_TO_INR`, `COST_BUDGET_PER_QUERY_USD`, `*REPEATS`, `MAX_RETRIES`, `BACKOFF_BASE_S`) — keep them in sync if you tune thresholds. Similarly, `run_suite.py` uses `eval_safety.py` (which combines `prompt` + `course_content` leakage into one `Protected Information Leakage` `GEval`), not the standalone `eval_toxicity.py`/`eval_leakage.py`/`eval_scope_safety.py`.
- Both `eval_cost.py` and `eval_ops.py` import `prompt`/`llm` directly from `src/generator.py` (bypassing `generate()`'s `StrOutputParser`) to read token `usage_metadata` off the raw `AIMessage`, and `eval_latency.py`/`eval_ops.py` import `generate`/`generate_stream` — renaming/removing those module-level names in `generator.py` breaks them at import time.
- `evals/eval_online.py` queries LangSmith for root `chain` runs emitted by `@traceable(run_type="chain", name="RagPipeline")` on `RagPipeline.invoke` and reads `inputs["query"]`, `outputs["answer"]`, and `outputs["context"]` — changing those keys or removing `@traceable` silently causes traces to be skipped. Running `eval_online.py` directly enters an infinite polling loop (`POLL_SECONDS = 60`, `SAMPLE_RATE = 1`).
- `src/generator.py`'s prompt is parsed as an f-string by `ChatPromptTemplate.from_template` — any edit to the safety-rules text must not introduce a stray `{`/`}` outside the `{context}`/`{question}` placeholders, or the template fails at construction time, not at call time.
- New `GEval` metrics follow `from deepeval.metrics.g_eval import Rubric` + `GEval(rubric=[Rubric(score_range=(a, b), expected_outcome=...), ...])`; `score_range` values must be integers within 0–10 with start<=end (pydantic-validated). Note `LLMTestCaseParams` (used for `evaluation_params`) is deprecated in favor of `SingleTurnParams` in deepeval 4.1.5 — still works, but may be removed in a future release.
