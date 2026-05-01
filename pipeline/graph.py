from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.critic import critic_score
from agents.retriever import fetch_papers
from agents.reader import PaperClaims, extract_claims
from agents.synthesiser import synthesise_paper

class PaperMindState(TypedDict):
    topic: str
    papers: list[dict]
    claims: list[PaperClaims]
    feedback: str
    draft: str
    critic_score: float
    iterations: int

def initialize_state(topic: str) -> PaperMindState:
    return PaperMindState(
        topic=topic,
        papers=[],
        claims=[],
        feedback="",
        draft="",
        critic_score=0.0,
        iterations=0
    )

# Nodes only return partial updates to the state, which are then merged together in the main loop
def retriever(state: PaperMindState) -> dict:
    return {"papers": fetch_papers(state["topic"])}

def reader(state: PaperMindState) -> dict:
    return {"claims": [extract_claims(paper) for paper in state["papers"]]}

def synthesiser(state: PaperMindState) -> dict:
    draft = synthesise_paper(state["claims"], state.get("feedback") or None)
    return {"draft": draft}

def critic(state: PaperMindState) -> dict:
    score, feedback = critic_score(state["draft"])
    return {"critic_score": score, "feedback": feedback, "iterations": state["iterations"] + 1}

graph = StateGraph(PaperMindState)
graph.add_node("retriever", retriever)
graph.add_node("reader", reader)
graph.add_node("synthesiser", synthesiser)
graph.add_node("critic", critic)
graph.add_edge(START, "retriever")
graph.add_edge("retriever", "reader")
graph.add_edge("reader", "synthesiser")
graph.add_edge("synthesiser", "critic")
graph.add_conditional_edges("critic", lambda state: END if state["critic_score"] >= 0.8 or state["iterations"] >= 3 else "synthesiser")
app = graph.compile()