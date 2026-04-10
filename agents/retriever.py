import os 
import requests
from dotenv import load_dotenv

load_dotenv()

MOCK_PAPER_DATA = [
    {
        "paperId": "bb595596e2f8f7bad0f5ea7f0f4ccedf3bbd0e78",
        "title": "Neural Logic Network Learning Using Genetic Programming",
        "abstract": "Neural Logic Networks or Neulonets are hybrids of neural networks and expert systems capable of representing complex human logic in decision making",
        "year": 2001,
        "citationCount": 15,
        "authors": [{"name": "Henry Wai Kit Chia"}]
    },
    {
        "paperId": "5c5751d45e298cea054f32b392c12c61027d2fe7",
        "title": "Construction of the Literature Graph in Semantic Scholar",
        "abstract": "We describe a deployed scalable system for organizing published scientific literature into a heterogeneous graph to facilitate algorithmic manipulation and discovery.",
        "year": 1997,
        "citationCount": 453,
        "authors": [{"name": "Oren Etzioni"}]
    }
]

def fetch_papers(topic: str) -> list[dict]:
    """
    Fetch papers related to the given topic from Semantic Scholar.
    """
    base_url = f"https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": topic,
        "limit": 5,
        "fields": "title,abstract,authors,venue,year"
    }
    headers = {
        "x-api-key": os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    }
    
    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
        data = response.json()
        
        # Filter out papers without abstracts
        return [paper for paper in data.get("data", []) if paper.get("abstract") is not None]  
    except requests.exceptions.RequestException as e:
        print(f"Error fetching papers: {e}")
        return MOCK_PAPER_DATA
