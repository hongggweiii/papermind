import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel


class PaperClaims(BaseModel):
    paper_id: str
    core_claim: str
    method: str
    key_result: str


class _ClaimsExtraction(BaseModel):
    """Schema for LLM-extracted fields only — paper_id is injected from the source dict, preventing LLM from hallucinating"""
    core_claim: str
    method: str
    key_result: str


llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

prompt = ChatPromptTemplate.from_template("""
You are a research analyst. Read the following paper abstract and extract:
1. The core claim (one sentence — what does this paper argue?)
2. The method (how did they test or prove it?)
3. The key result (what was the main finding or number?)

Paper title: {title}
Abstract: {abstract}
""")

structured_llm = llm.with_structured_output(_ClaimsExtraction)
chain = prompt | structured_llm


def extract_claims(paper: dict) -> PaperClaims:
    """
    Takes a paper dict and extracts the core claim, method, and key result.
    """
    response = chain.invoke({
        "title": paper["title"],
        "abstract": paper["abstract"]
    })

    return PaperClaims(
        paper_id=paper["paperId"],
        core_claim=response.core_claim,
        method=response.method,
        key_result=response.key_result
    )