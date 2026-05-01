from dotenv import load_dotenv

load_dotenv()

from pipeline.graph import app, initialize_state

def main():
    topic = "transformer attention mechanisms"

    print(f"Fetching papers for topic: '{topic}'...")
    result = app.invoke(initialize_state(topic))

    print("\nFinal Draft:\n")
    print(result["draft"][0]["text"])

    with open("review.md", "w") as f:
        f.write(result["draft"][0]["text"])
        
    print("\nReview written to review.md")

if __name__ == "__main__":
    main()
