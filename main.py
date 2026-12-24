




import pymupdf
import json
from pathlib import Path

data_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals"
)


def search_manuals(data_path):
    if not data_path.exists():
        print(f"Error: Folder not found at {data_path}")
        return

    search_word = input(
        "Enter a word to search in the manuals: "
    ).strip()

    if not search_word:
        print("Please enter a search word.")
        return

    pdf_files = list(data_path.glob("*.pdf"))

    if not pdf_files:
        print("No PDF manuals found in the folder.")
        return

    search_results = []

    for pdf_file in pdf_files:
        print(f"\nSearching in: {pdf_file.name}")

        document = pymupdf.open(pdf_file)

        try:
            for page_num, page in enumerate(document, start=1):
                text = page.get_text()

                if search_word.lower() in text.lower():
                    position = text.lower().find(search_word.lower())

                    start = max(0, position - 150)
                    end = position + len(search_word) + 150

                    snippet = text[start:end]

                    match_count = text.lower().count(
                        search_word.lower()
                    )

                    result = {
                        "manual": pdf_file.name,
                        "page": page_num,
                        "snippet": snippet,
                        "score": match_count
                    }

                    search_results.append(result)

        finally:
            document.close()

    # SORT RESULTS
    search_results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    total_results = len(search_results)

    # KEEP TOP 5 RESULTS
    search_results = search_results[:5]

    # DISPLAY RESULTS
    print("\n" + "=" * 50)
    print("SEARCH RESULTS SUMMARY")
    print("=" * 50)

    print(f"Search word: {search_word}")
    print(f"Total matching pages: {total_results}")
    print(f"Displaying top results: {len(search_results)}")

    for result in search_results:
        print("\nManual:", result["manual"])
        print("Page:", result["page"])
        print("Relevance score:", result["score"])
        print("Relevant text:")
        print(result["snippet"])
        print("-" * 50)

    # SAVE SEARCH RESULTS
    output_data = {
        "search_word": search_word,
        "total_matching_pages": total_results,
        "displayed_results": search_results
    }

    with open(
        "search_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nSearch results saved to search_results.json")


if __name__ == "__main__":
    search_manuals(data_path)



