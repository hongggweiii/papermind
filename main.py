import os
from dotenv import load_dotenv

load_dotenv()

from pipeline.graph import app, initialize_state  # noqa: E402

folder = "reviews"
base_name = "review"

counter = 0
while True:
    # review.md for the first one, then review1.md, review2.md...
    suffix = "" if counter == 0 else str(counter)
    file_name = f"review{suffix}.md"
    full_path = os.path.join("reviews", file_name)
    
    if not os.path.exists(full_path):
        break
    counter += 1

def main():
    topic = "transformer attention mechanisms"

    print(f"Fetching papers for topic: '{topic}'...")
    result = app.invoke(initialize_state(topic))

    print("\nFinal Draft:\n")
    print(result["draft"][0]["text"])

    with open(full_path, "w") as f:
        f.write(result["draft"][0]["text"])
        
    print(f"\nReview written to {file_name}")

if __name__ == "__main__":
    main()
