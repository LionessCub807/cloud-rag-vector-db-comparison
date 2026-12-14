import json
from pathlib import Path


DATA_DIR = Path("data")
CORPUS_FILE = DATA_DIR / "corpus.json"
OUTPUT_DIR = DATA_DIR / "documents"


def prepare_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with CORPUS_FILE.open("r", encoding="utf-8") as file:
        corpus = json.load(file)

    for index, article in enumerate(corpus, start=1):
        document_id = f"doc_{index:04d}"

        document = {
            **article,
            "document_id": document_id
        }

        output_file = OUTPUT_DIR / f"{document_id}.json"

        with output_file.open("w", encoding="utf-8") as file:
            json.dump(
                document,
                file,
                ensure_ascii=False,
                indent=2
            )

    print(f"Documents prepared: {len(corpus)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    prepare_dataset()