import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from agents.reader import PaperClaims

llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

initial_prompt = ChatPromptTemplate.from_template("""
You are a research analyst. Read the following paper claims and synthesise them 
into a comprehensive, multi-paragraph literature review.

Paper Claims:
{papers_context}

Create a well-structured literature review that:
1. Explicitly names papers and their key findings
2. Explains relationships and connections between claims
3. Flows naturally from one topic to the next
4. Synthesises insights into a coherent narrative

Provide the multi-paragraph literature review:
""")

# Prompt for rewriting based on feedback
rewrite_prompt = ChatPromptTemplate.from_template("""
You are a research analyst. A previous literature review was scored below the quality threshold.
Please rewrite it to address the specific feedback provided.

Paper Claims:
{papers_context}

Previous Feedback:
{feedback}

Create an improved literature review that addresses all the feedback points. 
Ensure:
1. Explicitly name papers and findings
2. Clearly explain relationships between claims
3. Improve narrative flow and coherence
4. Strengthen weak areas identified in the feedback

Provide the improved multi-paragraph literature review:
""")

def _extract_text(content) -> str:
    """Normalise LLM response content to a plain string.
    Gemini 3 Flash returns content as either a str or list[dict] with a 'text' key."""
    if isinstance(content, list):
        return content[0]["text"]
    return content


def synthesise_paper(papers: list[PaperClaims], feedback=None) -> str:
    """
    Synthesises paper claims into a literature review.
    If feedback is provided, rewrites the draft based on critic feedback.
    """
    papers_context = "\n".join([
        f"- Claim: {p.core_claim}\n  Method: {p.method}\n  Result: {p.key_result}"
        for p in papers
    ])

    if feedback:
        chain = rewrite_prompt | llm
        draft = chain.invoke({
            "papers_context": papers_context,
            "feedback": feedback
        }).content
    else:
        chain = initial_prompt | llm
        draft = chain.invoke({"papers_context": papers_context}).content

    return _extract_text(draft)