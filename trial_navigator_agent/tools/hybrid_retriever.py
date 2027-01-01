import json
import os

import neo4j
from dotenv import load_dotenv
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.indexes import create_fulltext_index
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import HybridCypherRetriever

load_dotenv()

VECTOR_INDEX_NAME = "chunk_vector_index"
FULLTEXT_INDEX_NAME = "chunk_fulltext_index"

HYBRID_RETRIEVAL_QUERY = """
OPTIONAL MATCH (node)-[:MENTIONS]->(entity)
OPTIONAL MATCH (entity)-[relationship]- (neighbor)
WITH node,
     collect(DISTINCT {
         label: labels(entity)[0],
         name: coalesce(entity.id, ""),
         relationship: type(relationship),
         neighbor: coalesce(neighbor.id, "")
     }) AS graph_facts
RETURN node.text AS text,
       {
           chunk_id: node.chunk_id,
           source: node.source,
           graph_facts: graph_facts
       } AS metadata
"""


def get_environment(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _get_hybrid_retriever() -> HybridCypherRetriever:
    driver = neo4j.GraphDatabase.driver(
        get_environment("NEO4J_URI"),
        auth=(
            get_environment("NEO4J_USERNAME"),
            get_environment("NEO4J_PASSWORD"),
        ),
    )

    document_count = driver.execute_query(
        "MATCH (node:Document) RETURN count(node) AS count"
    ).records[0]["count"]
    if document_count == 0:
        driver.close()
        raise RuntimeError(
            "Neo4j contains no :Document nodes. Run ingestion/graph_builder.py first."
        )

    create_fulltext_index(
        driver,
        name=FULLTEXT_INDEX_NAME,
        label="Document",
        node_properties=["text"],
    )

    return HybridCypherRetriever(
        driver=driver,
        vector_index_name=VECTOR_INDEX_NAME,
        fulltext_index_name=FULLTEXT_INDEX_NAME,
        embedder=OpenAIEmbeddings(model="text-embedding-3-small"),
        retrieval_query=HYBRID_RETRIEVAL_QUERY,
    )


def search_hybrid_trial_graph(
    patient_condition: str,
    active_medications: list[str],
    top_k: int = 4,
) -> str:
    """Retrieve clinical-trial context using vector, full-text, and graph search."""
    retriever = _get_hybrid_retriever()
    result = retriever.search(
        query_text=patient_condition,
        top_k=top_k,
    )

    patient_meds_lower = {medication.strip().lower() for medication in active_medications}
    structured_hits = []

    for item in result.items:
        record_text = item.content
        metadata = item.metadata or {}
        graph_facts = metadata.get("graph_facts", [])
        detected_conflicts = []

        for fact in graph_facts:
            name = str(fact.get("name", ""))
            relationship = str(fact.get("relationship", ""))
            neighbor = str(fact.get("neighbor", ""))

            if relationship in {"INHIBITS", "INDUCES", "METABOLIZED_BY"}:
                if name.lower() in patient_meds_lower:
                    detected_conflicts.append(
                        f"DRUG-ENZYME PATH: {name} -[:{relationship}]-> {neighbor}"
                    )

            if relationship in {"EXCLUDES", "TREATS", "TARGETS"}:
                if patient_condition.lower() in neighbor.lower() or patient_condition.lower() in name.lower():
                    detected_conflicts.append(
                        f"TRIAL GRAPH FACT: {name} -[:{relationship}]-> {neighbor}"
                    )

        structured_hits.append(
            {
                "chunk_id": metadata.get("chunk_id"),
                "source": metadata.get("source"),
                "detected_conflicts": detected_conflicts,
                "graph_facts": graph_facts,
                "protocol_excerpt": record_text[:800],
            }
        )

    return json.dumps(structured_hits, indent=2)


def answer_trial_question(question: str, top_k: int = 4) -> str:
    """Answer a user question using hybrid Neo4j retrieval and OpenAI."""
    retriever = _get_hybrid_retriever()
    rag = GraphRAG(
        retriever=retriever,
        llm=OpenAILLM(model_name="gpt-4o-mini"),
    )
    response = rag.search(
        query_text=question,
        retriever_config={"top_k": top_k},
    )
    return response.answer
