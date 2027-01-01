import os
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph, Neo4jVector

load_dotenv()

PROCESSED_DIR = Path("data/processed_markdown")

# Customize allowed nodes and relationships for your PDF domain
ALLOWED_NODES = ["ClinicalTrial", "Drug", "Condition", "Enzyme", "Biomarker", "Procedure", "Concept"]
ALLOWED_RELATIONSHIPS = ["TREATS", "EXCLUDES", "INHIBITS", "METABOLIZED_BY", "REQUIRES", "TARGETS", "RELATED_TO"]

def build_graph_and_vectors():
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
    )

    graph.query("CREATE CONSTRAINT doc_chunk_id IF NOT EXISTS FOR (d:Document) REQUIRE d.chunk_id IS UNIQUE")
    graph.query("CREATE CONSTRAINT figure_path IF NOT EXISTS FOR (f:Figure) REQUIRE f.image_path IS UNIQUE")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        node_properties=["description"],
    )

    all_docs = []
    chunk_images_map = {}

    for json_file in PROCESSED_DIR.glob("*.json"):
        records = json.loads(json_file.read_text(encoding="utf-8"))
        for rec in records:
            images = rec.get("images", [])
            if images:
                chunk_images_map[rec["chunk_id"]] = images

            all_docs.append(
                Document(
                    page_content=rec["text"],
                    metadata={
                        "chunk_id": rec["chunk_id"],
                        "source": rec["source_file"],
                        "image_paths": [img["image_path"] for img in images],
                        "image_captions": [img["caption"] for img in images],
                    },
                )
            )

    if not all_docs:
        print("No JSON files found in data/processed_markdown/. Run docling_parser.py first.")
        return

    print(f"Extracting entities & relationships from {len(all_docs)} chunks with gpt-4o-mini...")
    graph_documents = transformer.convert_to_graph_documents(all_docs)

    graph.add_graph_documents(
        graph_documents,
        baseEntityLabel=True,
        include_source=True,
    )
    print("Entities and :Document chunks loaded into Neo4j.")

    for chunk_id, images in chunk_images_map.items():
        for img in images:
            graph.query(
                """
                MATCH (d:Document {chunk_id: $chunk_id})
                MERGE (f:Figure {image_path: $image_path})
                SET f.caption = $caption,
                    f.native_caption = $native_caption
                MERGE (d)-[:HAS_FIGURE]->(f)
                """,
                params={
                    "chunk_id": chunk_id,
                    "image_path": img["image_path"],
                    "caption": img.get("caption", ""),
                    "native_caption": img.get("native_caption", ""),
                },
            )
    print(f"Linked :Figure nodes for {len(chunk_images_map)} chunks.")

    print("Generating OpenAI embeddings and building 'chunk_vector_index' in Neo4j...")
    Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
        index_name="chunk_vector_index",
        node_label="Document",
        text_node_properties=["text"],
        embedding_node_property="embedding",
    )
    print("Done! Knowledge graph and vector index are ready.")

if __name__ == "__main__":
    build_graph_and_vectors()
