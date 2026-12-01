from pathlib import Path
from collections import Counter
import re

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = ROOT / "knowledge_base" / "sources"
RESULTS_DIR = ROOT / "results" / "rag"

KEYWORDS = [
    "fraud",
    "unauthorized",
    "card-not-present",
    "card-present",
    "authentication",
    "transaction monitoring",
    "velocity",
    "unusual activity",
    "suspicious transaction",
    "risk assessment",
    "cardholder verification",
    "account takeover",
    "compromised credentials",
    "false positive",
    "investigation",
    "fraud prevention",
    "fraud detection",
    "e-commerce",
    "dispute",
    "chargeback",
]


def clean_text(text):
    return " ".join(text.split())


def extract_outline(reader, items, level=0):

    results = []

    for item in items:

        if isinstance(item, list):

            results.extend(
                extract_outline(
                    reader,
                    item,
                    level + 1,
                )
            )

        else:

            title = getattr(
                item,
                "title",
                str(item),
            )

            try:

                page = (
                    reader.get_destination_page_number(
                        item
                    ) + 1
                )

            except Exception:

                page = None

            results.append({
                "title": title,
                "page": page,
                "level": level,
            })

    return results


def inspect_document(path):

    reader = PdfReader(path)

    lines = []

    def log(message=""):

        print(message)
        lines.append(message)

    log("\n" + "=" * 65)
    log(f"DOCUMENT: {path.name}")
    log("=" * 65)

    log(f"Total pages: {len(reader.pages)}")

    log("\nFIRST PAGES")

    for i in range(min(3, len(reader.pages))):

        text = clean_text(
            reader.pages[i].extract_text() or ""
        )

        log(f"\nPage {i + 1}:")
        log(text[:1800])

    log("\nDOCUMENT OUTLINE")

    outline = extract_outline(
        reader,
        reader.outline,
    )

    log(f"Total bookmarks: {len(outline)}")

    relevant_outline = []

    for item in outline:

        title = item["title"].lower()

        if any(
            keyword in title
            for keyword in KEYWORDS
        ):

            relevant_outline.append(item)

    log(
        f"Relevant bookmarks: "
        f"{len(relevant_outline)}"
    )

    for item in relevant_outline:

        indent = "  " * item["level"]

        log(
            f"{indent}Page {item['page']}: "
            f"{item['title']}"
        )

    log("\nKEYWORD PAGE ANALYSIS")

    page_scores = []
    keyword_totals = Counter()

    for i, page in enumerate(reader.pages):

        text = clean_text(
            page.extract_text() or ""
        ).lower()

        counts = {}

        for keyword in KEYWORDS:

            pattern = (
                r"\b"
                + re.escape(keyword)
                + r"\b"
            )

            count = len(
                re.findall(pattern, text)
            )

            if count > 0:

                counts[keyword] = count

        keyword_totals.update(counts)

        score = sum(counts.values())

        if score > 0:

            page_scores.append({
                "page": i + 1,
                "score": score,
                "keywords": counts,
            })

    page_scores.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    log(
        f"Pages containing keywords: "
        f"{len(page_scores)}"
    )

    log("\nKEYWORD FREQUENCIES")

    for keyword, count in (
        keyword_totals.most_common()
    ):

        log(f"{keyword}: {count}")

    log("\nTOP 20 CANDIDATE PAGES")

    for item in page_scores[:20]:

        keywords = ", ".join(
            f"{key}={value}"
            for key, value in
            item["keywords"].items()
        )

        log(
            f"Page {item['page']:4d} | "
            f"Score {item['score']:4d} | "
            f"{keywords}"
        )

    log("\n[PASS] Document inspection completed")

    return lines


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(
        SOURCE_DIR.glob("*.pdf")
    )

    assert len(files) == 5

    all_lines = []

    for path in files:

        lines = inspect_document(path)

        all_lines.extend(lines)

    output_path = (
        RESULTS_DIR /
        "knowledge_source_inspection.txt"
    )

    output_path.write_text(
        "\n".join(all_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("SOURCE INSPECTION SUMMARY")
    print("=" * 65)

    print(f"Inspected documents: {len(files)}")
    print(f"Saved report: {output_path}")

    print("[PASS] Source inspection completed")


if __name__ == "__main__":
    main()