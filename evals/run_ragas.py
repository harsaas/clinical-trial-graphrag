"""Evaluate the Streamlit answer path with its exact retrieved contexts."""

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithReference, FactualCorrectness, Faithfulness

from trial_navigator_agent.tools import hybrid_retriever


CASES_PATH = ROOT / "evals" / "test_cases.json"
LABEL_PATH = ROOT / "data" / "processed_markdown" / "20231102_b98b02bb-2609-49a0-b29f-e5911aa0cbc1.json"
LABEL_SOURCE = "20231102_b98b02bb-2609-49a0-b29f-e5911aa0cbc1.pdf"
METRICS = ("faithfulness", "context_precision_with_reference", "factual_correctness")


def verify_evaluation_corpus():
    """Prevent accidentally sending other documents or attached graph data externally."""
    parsed = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    allowed = {row["chunk_id"]: row["text"] for row in parsed if row["source_file"] == LABEL_SOURCE}
    driver = GraphDatabase.driver(
        hybrid_retriever.get_environment("NEO4J_URI"),
        auth=(
            hybrid_retriever.get_environment("NEO4J_USERNAME"),
            hybrid_retriever.get_environment("NEO4J_PASSWORD"),
        ),
    )
    try:
        with driver.session() as session:
            documents = list(session.run(
                "MATCH (d:Document) RETURN d.chunk_id AS chunk_id, d.source AS source, d.text AS text"
            ))
            if not documents:
                raise RuntimeError("The graph has no Document nodes to evaluate.")
            for record in documents:
                chunk_id = record["chunk_id"]
                if record["source"] != LABEL_SOURCE or chunk_id not in allowed or record["text"] != allowed[chunk_id]:
                    raise RuntimeError("The graph contains unexpected document data; refusing external evaluation.")
            unexpected = session.run(
                """
                MATCH (:Document)-[:MENTIONS]->(entity)--(neighbor)
                WHERE NOT neighbor:Document AND NOT EXISTS {
                    MATCH (:Document)-[:MENTIONS]->(neighbor)
                }
                RETURN count(neighbor) AS count
                """
            ).single(strict=True)["count"]
            if unexpected:
                raise RuntimeError("The graph contains unrelated neighboring data; refusing external evaluation.")
            return len(documents)
    finally:
        driver.close()


def app_prompt(case):
    return (
        f"Evaluate clinical trial eligibility for a patient with {case['condition']} "
        f"currently taking: {', '.join(case['medications'])}. "
        f"Check direct and multi-hop drug-enzyme conflicts and provide exact citations."
    )


def run_app_answer(case):
    """Call the same app function and capture the exact contexts sent to its LLM."""
    retriever = hybrid_retriever._get_hybrid_retriever()
    contexts = []
    original_search = retriever.search

    def capture_search(*args, **kwargs):
        result = original_search(*args, **kwargs)
        contexts.extend(item.content for item in result.items)
        return result

    try:
        with patch.object(retriever, "search", side_effect=capture_search):
            with patch.object(hybrid_retriever, "_get_hybrid_retriever", return_value=retriever):
                answer = hybrid_retriever.answer_trial_question(app_prompt(case), top_k=4)
        if not answer or not contexts:
            raise RuntimeError(f"No answer or retrieved contexts for case {case['id']}.")
        return answer, contexts
    finally:
        retriever.driver.close()


def run_evaluation():
    load_dotenv(ROOT / ".env")
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("No evaluation cases configured.")
    document_count = verify_evaluation_corpus()
    llm = llm_factory(
        "gpt-4o-mini", client=OpenAI(timeout=90, max_retries=2),
        temperature=0, max_tokens=16384,
    )
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "context_precision_with_reference": ContextPrecisionWithReference(llm=llm),
        "factual_correctness": FactualCorrectness(llm=llm),
    }
    results = []
    output = ROOT / "evals" / f"ragas_results_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    for case in cases:
        print(f"Evaluating {case['id']}...", flush=True)
        try:
            answer, contexts = run_app_answer(case)
        except Exception as exc:
            results.append({"id": case["id"], "error": f"{type(exc).__name__}: {exc}", "scores": {}})
            print(f"  Application failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        args = {
            "faithfulness": {"user_input": app_prompt(case), "response": answer, "retrieved_contexts": contexts},
            "context_precision_with_reference": {
                "user_input": app_prompt(case), "reference": case["reference"], "retrieved_contexts": contexts
            },
            "factual_correctness": {"response": answer, "reference": case["reference"]},
        }
        scores = {}
        errors = {}
        for name, metric in metrics.items():
            try:
                score = float(metric.score(**args[name]).value)
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite score: {score}")
                scores[name] = score
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                print(f"  {name} failed: {errors[name]}", flush=True)
        results.append({
            "id": case["id"], "prompt": app_prompt(case), "reference": case["reference"],
            "reference_source": case["reference_source"], "answer": answer,
            "retrieved_contexts": contexts, "scores": scores, "errors": errors,
        })
        print(f"  {scores}", flush=True)
    summary = {}
    for name in METRICS:
        values = [row["scores"][name] for row in results if name in row["scores"]]
        summary[name] = {"mean": sum(values) / len(values) if values else None, "scored": len(values)}
    complete = all(not row.get("error") and not row.get("errors") for row in results)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases), "completed": complete, "indexed_document_count": document_count,
        "judge": "gpt-4o-mini", "application_answer_model": "gpt-4o-mini",
        "notes": [
            "Small label-only dataset; no trial protocols were evaluated.",
            "LLM-judge metrics do not establish clinical validity or eligibility.",
            "Contexts are the exact strings supplied to the application answer model.",
        ],
        "summary": summary, "cases": results,
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metric summary: {summary}")
    print(f"Results saved to {output}")
    if not complete:
        raise SystemExit("Evaluation incomplete: see per-case errors in the results file.")


if __name__ == "__main__":
    run_evaluation()
