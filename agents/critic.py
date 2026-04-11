import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

class CriticFeedback(BaseModel):
    """Schema for critic feedback."""
    score: float
    feedback: str

llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

prompt = ChatPromptTemplate.from_template("""
You are a research quality evaluator. 
Critique the following literature review draft.

DRAFT:
{draft}

Evaluate the draft on these criteria (0-1 scale):
1. Citation Specificity: Are papers and findings explicitly named?
2. Connection Quality: Are relationships between claims clearly explained?
3. Narrative Flow: Does it read naturally and coherently?
4. Argument Strength: Are claims well-supported by evidence?

Provide an overall score (0-1) and specific feedback on how to improve the draft.
""")

def critic_score(draft: str) -> tuple[float, str]:
    """
    Scores the draft literature review on a scale of 0 to 1 based on:
    1. Explicit naming of papers and findings
    2. Clear explanation of relationships between claims
    3. Narrative flow and coherence
    4. Strength of arguments and evidence

    Returns a tuple of (score, feedback) where score is between 0 and 1.
    """
    chain = prompt | llm.with_structured_output(CriticFeedback)
    response = chain.invoke({"draft": draft})
    return response.score, response.feedback
