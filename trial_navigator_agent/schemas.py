from typing import Literal
from pydantic import BaseModel, Field


class GraphCitation(BaseModel):
    source_node: str = Field(description="Starting Neo4j node ID (e.g., Clarithromycin)")
    relationship: str = Field(description="Neo4j edge type (e.g., INHIBITS, EXCLUDES_ENZYME_MODIFIER)")
    target_node: str = Field(description="Target Neo4j node ID (e.g., CYP3A4)")
    protocol_section: str = Field(default="N/A", description="Source PDF section or table")


class EligibilityVerdict(BaseModel):
    nct_id: str = Field(description="Clinical trial NCT identifier")
    status: Literal["Eligible", "Excluded", "Needs Review"]
    conflict_path: str = Field(
        description="Exact multi-hop conflict path if excluded, or 'None' if eligible"
    )
    reasoning: str = Field(description="Concise clinical explanation grounded in retrieved graph paths")
    citations: list[GraphCitation] = Field(default_factory=list)
