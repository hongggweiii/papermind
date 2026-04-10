from dotenv import load_dotenv

from agents.retriever import fetch_papers
from agents.reader import extract_claims

load_dotenv()


def main():
    topic = "transformer attention mechanisms"

    print(f"Fetching papers for topic: '{topic}'...")
    papers = fetch_papers(topic)
    print(f"Retrieved {len(papers)} papers.\n")

    print("Extracting claims from abstracts...")
    claims = [extract_claims(paper) for paper in papers]

    for claim in claims:
        print(f"\nPaper ID : {claim.paper_id}")
        print(f"Claim    : {claim.core_claim}")
        print(f"Method   : {claim.method}")
        print(f"Result   : {claim.key_result}")


if __name__ == "__main__":
    main()
