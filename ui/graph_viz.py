import os
from neo4j import GraphDatabase
from streamlit_agraph import Config, Edge, Node, agraph


def render_conflict_subgraph(active_medications: list[str]):
    """Queries Neo4j for multi-hop paths around the patient's drugs and renders an interactive graph."""
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    pwd = os.getenv("NEO4J_PASSWORD")

    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    meds_lower = [m.strip().lower() for m in active_medications]

    cypher = """
    MATCH (d:Drug)-[r1:INHIBITS|METABOLIZED_BY|RELATED_TO]->(e:Enzyme)
    OPTIONAL MATCH (d)-[r2:EXCLUDES|TREATS|TARGETS|RELATED_TO]-(trial)
    WHERE toLower(d.id) IN $meds
    RETURN d.id AS drug,
           type(r1) AS rel1,
           e.id AS enzyme,
           r2,
           trial
    LIMIT 30
    """
    nodes_map = {}
    edges = []

    with driver.session() as session:
        records = list(session.run(cypher, meds=meds_lower))

    driver.close()

    if not records:
        return None

    for rec in records:
        drug = rec["drug"]
        rel1 = rec["rel1"]
        enzyme = rec["enzyme"]

        nodes_map[drug] = Node(id=drug, label=f"Drug: {drug}", size=22, color="#3B82F6")
        nodes_map[enzyme] = Node(id=enzyme, label=f"Enzyme: {enzyme}", size=26, color="#F59E0B")
        edges.append(Edge(source=drug, target=enzyme, label=rel1, color="#EF4444"))

        trial = rec["trial"]
        rel2 = rec["r2"]
        if trial is not None:
            trial_id = trial.get("id") or trial.element_id
            nodes_map[trial_id] = Node(
                id=trial_id,
                label=f"Trial: {trial_id}",
                size=24,
                color="#EF4444",
            )
            if rel2 is not None:
                edges.append(
                    Edge(
                        source=trial_id,
                        target=drug,
                        label=rel2.type,
                        color="#EF4444",
                    )
                )

    config = Config(width=450, height=380, directed=True, physics=True, hierarchical=False)
    return agraph(nodes=list(nodes_map.values()), edges=edges, config=config)
