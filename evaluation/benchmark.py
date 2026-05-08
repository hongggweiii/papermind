from dotenv import load_dotenv

load_dotenv()

from agents.reader import extract_claims  # noqa: E402
from agents.synthesiser import synthesise_paper  # noqa: E402
from agents.critic import critic_score  # noqa: E402

# Fixed benchmark papers — kept constant so results reflect pipeline quality,
# not variation in Semantic Scholar API responses across runs
BENCHMARK_PAPERS = [
    {
        "paperId": "paper_001",
        "title": "Attention Is All You Need",
        "abstract": (
            "We propose a new simple network architecture, the Transformer, based solely on "
            "attention mechanisms, dispensing with recurrence and convolutions entirely. "
            "Experiments on two machine translation tasks show these models to be superior "
            "in quality while being more parallelisable and requiring significantly less time "
            "to train. On the WMT 2014 English-to-German translation task, our best model "
            "outperforms the best previously reported models by more than 2 BLEU."
        ),
        "year": 2017,
        "authors": [{"name": "Vaswani et al."}],
    },
    {
        "paperId": "paper_002",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
        "abstract": (
            "We introduce BERT, which stands for Bidirectional Encoder Representations from "
            "Transformers. BERT is designed to pre-train deep bidirectional representations by "
            "jointly conditioning on both left and right context in all layers. As a result, "
            "the pre-trained BERT model can be fine-tuned with just one additional output layer "
            "to create state-of-the-art models for a wide range of tasks, achieving a GLUE score "
            "of 80.5%, a MultiNLI accuracy of 86.7%, and SQuAD v1.1 F1 of 93.2."
        ),
        "year": 2018,
        "authors": [{"name": "Devlin et al."}],
    },
    {
        "paperId": "paper_003",
        "title": "Vision Transformer (ViT): Image Recognition at Scale",
        "abstract": (
            "We show that a pure transformer applied directly to sequences of image patches "
            "can perform very well on image classification tasks. When pre-trained on large "
            "amounts of data and transferred to multiple mid-sized or small image recognition "
            "benchmarks, Vision Transformer attains excellent results compared to "
            "state-of-the-art convolutional networks while requiring substantially fewer "
            "computational resources to train."
        ),
        "year": 2020,
        "authors": [{"name": "Dosovitskiy et al."}],
    },
    {
        "paperId": "paper_004",
        "title": "GPT-3: Language Models are Few-Shot Learners",
        "abstract": (
            "We train GPT-3, an autoregressive language model with 175 billion parameters, "
            "and test its performance in the few-shot setting. GPT-3 achieves strong performance "
            "on many NLP datasets, including translation, question-answering, and cloze tasks, "
            "as well as several tasks that require on-the-fly reasoning or domain adaptation, "
            "often matching or exceeding fine-tuned models without any gradient updates."
        ),
        "year": 2020,
        "authors": [{"name": "Brown et al."}],
    },
    {
        "paperId": "paper_005",
        "title": "Longformer: The Long-Document Transformer",
        "abstract": (
            "Transformer-based models are unable to process long sequences due to their "
            "self-attention operation, which scales quadratically with the sequence length. "
            "We introduce the Longformer with an attention mechanism that scales linearly "
            "with sequence length, making it easy to process documents of thousands of tokens. "
            "Longformer consistently outperforms RoBERTa on long document tasks."
        ),
        "year": 2020,
        "authors": [{"name": "Beltagy et al."}],
    },
]

# Keyword extraction — pulls distinctive words from a claim, filtering out
# common stop words that would produce false positives in substring matching
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "this", "that", "these", "those", "and",
    "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "we", "our", "it", "its", "as", "which", "can", "show",
    "achieve", "also", "new", "large", "both", "well",
}


def extract_keywords(claim: str, top_n: int = 4) -> list[str]:
    """Extract the top_n most distinctive words from a claim."""
    words = claim.lower().replace(",", "").replace(".", "").split()
    keywords = [w for w in words if w not in STOP_WORDS and len(w) > 3]
    return keywords[:top_n]


def claim_found_in_draft(claim: str, draft: str) -> tuple[bool, list[str]]:
    """Return True if at least half the extracted keywords appear in the draft."""
    keywords = extract_keywords(claim)
    draft_lower = draft.lower()
    matched = [kw for kw in keywords if kw in draft_lower]
    found = len(matched) >= max(1, len(keywords) // 2)
    return found, keywords

# Benchmark runner
def run_benchmark():
    print("\n" + "=" * 70)
    print("PAPERMIND BENCHMARK — Claim Recall Evaluation")
    print("=" * 70)
    print(f"Papers: {len(BENCHMARK_PAPERS)} fixed benchmark papers")
    print("=" * 70 + "\n")

    # 1: Extract claims from all benchmark papers using the Reader
    print("Extracting claims from papers...")
    claims = [extract_claims(paper) for paper in BENCHMARK_PAPERS]

    # 2: Run Synthesiser → Critic loop (mirrors graph.py conditional edge logic)
    print("Running Synthesiser and Critic loop (max 3 iterations)...\n")
    feedback = None
    draft = None
    score = 0.0
    iterations = 0

    while iterations < 3:
        draft = synthesise_paper(claims, feedback=feedback)
        score, feedback = critic_score(draft)
        iterations += 1
        print(f"  Iteration {iterations}: critic score = {score:.2f}")
        if score >= 0.8:
            break

    print(f"\nFinal score: {score:.2f} after {iterations} iteration(s)\n")

    # 3: Measure claim recall via keyword substring matching
    print("-" * 70)
    print(f"{'#':<4} {'Paper':<38} {'Keywords':<18} {'Found'}")
    print("-" * 70)

    found_count = 0
    for i, (paper, claim) in enumerate(zip(BENCHMARK_PAPERS, claims), 1):
        found, keywords = claim_found_in_draft(claim.core_claim, draft)
        if found:
            found_count += 1
        status = "YES" if found else "NO "
        title = paper["title"][:36] + ".." if len(paper["title"]) > 36 else paper["title"]
        kw_str = ", ".join(keywords[:3])
        print(f"{i:<4} {title:<38} {kw_str:<18} {status}")

    recall = found_count / len(BENCHMARK_PAPERS)
    print("-" * 70)
    print(f"\nCLAIM RECALL : {found_count}/{len(BENCHMARK_PAPERS)} papers covered")
    print(f"RECALL SCORE : {recall:.0%}")
    print(f"CRITIC SCORE : {score:.2f}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_benchmark()
