# Ragas evaluation

This evaluates the Streamlit app's `answer_trial_question` path using the same
prompt and `top_k=4`. The runner captures the exact context strings passed to the
answer model in that invocation. It does not evaluate the separate raw-context
expander, the ADK agent, graph visualization, or a vector-only baseline.

The three cases use a single parsed clarithromycin label as their reference.
They test medication-label statements and whether the answer avoids asserting
trial eligibility without a protocol. The references are not clinician-reviewed.
The runner refuses to run if Neo4j contains different `Document` content or
unrelated graph neighbors, to avoid accidentally sending other material to
OpenAI. `LANGSMITH_TRACING` and Ragas telemetry are disabled by the runner.
The configured Neo4j server may itself be remote.

## Run

From the project root using an environment that already supports the app:

```powershell
python -m pip install -r evals\requirements.txt
python -m unittest discover -s evals -p test_ragas_runner.py -v
python evals\run_ragas.py
```

The runner uses OpenAI `gpt-4o-mini` as a judge, incurring API costs and sending
the case, answer and retrieved label contexts to OpenAI. It writes per-case
scores, answers and contexts to a timestamped JSON file in `evals`; keep that
file private or review it before publishing.

- **Faithfulness** checks whether the judge finds the answer supported by the
  retrieved context, which may itself include wrong extracted graph facts.
- **Context precision** judges ranking relevance against the reference.
- **Factual correctness** compares the answer to the short reference; its score
  is sensitive to reference completeness and judge variability.

Scores are illustrative LLM-judge results from only three related cases, not
validated measures of clinical safety or general performance. A high score is
not proof that an eligibility conclusion is correct. The runner reports each
case and score, and marks incomplete runs explicitly; it has no pass threshold.
