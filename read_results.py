
import json
from pathlib import Path

file_path = Path("search_results.json")

if not file_path.exists():
    print("Search results file not found.")

else:
    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    print("Search word:", data["search_word"])
    print("Total matching pages:", data["total_matching_pages"])

    print("\nSaved results:")

    for result in data["displayed_results"]:
        print("\nManual:", result["manual"])
        print("Page:", result["page"])
        print("Score:", result["score"])
        print("Snippet:", result["snippet"])
