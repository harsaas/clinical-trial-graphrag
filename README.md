# Clinical Trial GraphRAG Navigator

An experimental prototype for exploring parsed clinical documents with Neo4j
GraphRAG. It combines Docling document parsing, LLM-based graph extraction,
vector and full-text retrieval, and a Streamlit interface. A separate Google
ADK agent is also included.

**Research and demonstration only.** This project is not a clinical
decision-support tool. Generated answers and extracted relationships can be
incorrect or unsupported; do not use them to make patient-care or eligibility
decisions. Use synthetic inputs, review sources manually, and avoid entering
patient information.

## Requirements

- Python 3.10 (tested in this workspace).
- A Neo4j instance supporting vector and full-text indexes.
- An OpenAI API key with access to `gpt-4o-mini` and
  `text-embedding-3-small`.
- A Google API key for the separate Gemini-based ADK agent. The Streamlit
  eligibility button currently calls OpenAI GraphRAG directly, not the ADK
  agent.

The direct dependencies in `requirements.txt` match the versions installed in
the tested workspace. Ragas evaluation dependencies are installed separately.
Parsing PDFs may download model files and require substantial disk space and
memory.

## Setup on Windows

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a local `.env` file with your own values:

```dotenv
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
OPENAI_API_KEY=your-openai-api-key
# Only for the separate Google ADK agent:
GOOGLE_API_KEY=your-google-api-key
```

Do not commit credentials or upload `.env` files. Rotate any credentials that
have been exposed. The existing graph builder and retriever connect to Neo4j's
default database; they do not select a database using `NEO4J_DATABASE`.

## Prepare documents and build the graph

1. Put authorized PDFs in `data\raw_pdf`. Existing parsed JSON files may be
   used without parsing again.
2. To parse all PDFs in that folder, run:

   ```powershell
   python ingestion\dockling_parser.py
   ```

3. Before ingestion, review **every** JSON file in
   `data\processed_markdown`. The builder processes all of them and sends their
   text to OpenAI for entity extraction and embeddings. It writes documents,
   extracted graph data, constraints, and a vector index to the configured Neo4j
   database. Use only material authorized for those services and expect API
   charges.

   ```powershell
   python ingestion\graph_builder.py
   ```

The builder creates `chunk_vector_index`; the retriever creates
`chunk_fulltext_index` when it runs. The graph must contain `Document` nodes,
and extracted relationships depend on the input and model output. Ingestion
does not guarantee that any trial or drug-enzyme relationship is found, or that
an extracted relationship is correct. The scripts do not provide a built-in
file-selection flag.

## Run the dashboard

Run from the project root so relative data paths resolve:

```powershell
python -m streamlit run ui\app.py
```

The first panel displays parsed chunks. The eligibility button queries
GraphRAG and the third panel visualizes matching Neo4j relationships. Known
prototype limitations include unsupported eligibility conclusions, graph-fact
direction errors, and a graph status message that can say no paths were found
even when a graph is rendered. The current UI does not implement a vector-only
comparison despite its heading.

## Evaluate with Ragas

Install the optional evaluation dependencies and run the focused tests:

```powershell
python -m pip install -r evals\requirements.txt
python -m unittest discover -s evals -p test_ragas_runner.py -v
python evals\run_ragas.py
```

The current three evaluation cases target one medication label and the runner
checks the graph corpus before sending data to OpenAI. It uses a paid LLM judge
and writes answers and retrieved contexts to a timestamped JSON file. Scores
are illustrative, not clinical validation; see [evals/README.md](evals/README.md)
for details and limitations.
