from google.adk.agents import LlmAgent
from google.adk.apps import App

from .prompts import SYSTEM_PROMPT
from .tools.hybrid_retriever import (
    answer_trial_question,
    search_hybrid_trial_graph,
)

root_agent = LlmAgent(
    name="clinical_trial_navigator",
    model="gemini-2.5-flash",
    description="Evaluates patient clinical trial eligibility using hybrid Neo4j GraphRAG and Docling-parsed protocols.",
    instruction=SYSTEM_PROMPT,
    tools=[
        search_hybrid_trial_graph,
        answer_trial_question,
    ],
)

app = App(root_agent=root_agent, name="trial_navigator_agent")
