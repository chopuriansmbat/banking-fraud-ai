import json
import re

from pathlib import Path
from hashlib import sha256
from time import perf_counter

import pandas as pd

from pypdf import PdfReader
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[2]

KB_DIR = ROOT / "knowledge_base"
SOURCE_DIR = KB_DIR / "sources"
PROCESSED_DIR = KB_DIR / "processed"
REVIEW_DIR = PROCESSED_DIR / "review"

RESULTS_DIR = ROOT / "results" / "rag"

REGISTRY_PATH = KB_DIR / "source_registry.json"


def normalize_text(text):

    text = text.replace("\u00ad", "")
    text = text.replace("\u00a0", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def verify_integrity(path, source):

    actual_hash = sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_hash != source["sha256"]:

        raise ValueError(
            f"Source integrity mismatch: {path.name}"
        )


def extract_pdf(path, source):

    reader = PdfReader(path)

    records = []

    for page_number in source["candidate_pages"]:

        page = reader.pages[page_number - 1]

        raw_text = page.extract_text() or ""

        text = normalize_text(raw_text)

        records.append({
            "source_id": source["source_id"],
            "organization": source["organization"],
            "title": source["title"],
            "publication_date": source["publication_date"],
            "source_url": source["source_url"],
            "filename": source["filename"],
            "pdf_page": page_number,
            "article_number": None,
            "text": text,
            "characters": len(text),
            "review_status": "pending",
        })

    return records


def extract_html(path, source):

    soup = BeautifulSoup(
        path.read_bytes(),
        "html.parser",
    )

    for tag in soup([
        "script",
        "style",
        "nav",
        "header",
        "footer",
        "noscript",
    ]):

        tag.decompose()

    text = soup.get_text(
        separator=" ",
        strip=True,
    )

    text = " ".join(text.split())

    heading = (
        "Are merchants allowed to request "
        "card-verification codes/values from cardholders?"
    )

    start = text.lower().find(
        heading.lower()
    )

    if start < 0:

        raise ValueError(
            "FAQ heading not found"
        )

    end_marker = "Article Number: 1319"

    end = text.find(
        end_marker,
        start,
    )

    if end < 0:

        raise ValueError(
            "FAQ end marker not found"
        )

    end += len(end_marker)

    content = text[start:end].strip()

    required_markers = [
        "3.3.1.2",
        "authorization",
        "Sensitive Authentication Data",
    ]

    for marker in required_markers:

        if marker.lower() not in content.lower():

            raise ValueError(
                f"Missing FAQ marker: {marker}"
            )

    return [{
        "source_id": source["source_id"],
        "organization": source["organization"],
        "title": source["title"],
        "publication_date": source["publication_date"],
        "source_url": source["source_url"],
        "filename": source["filename"],
        "pdf_page": None,
        "article_number": source["article_number"],
        "text": content,
        "characters": len(content),
        "review_status": "pending",
    }]


def save_review_file(records, source):

    output_path = (
        REVIEW_DIR /
        f"{source['source_id']}_review.txt"
    )

    lines = [
        "=" * 75,
        source["title"],
        source["organization"],
        f"Source ID: {source['source_id']}",
        f"Publication: {source['publication_date']}",
        f"URL: {source['source_url']}",
        "=" * 75,
    ]

    for record in records:

        lines.append("\n" + "-" * 75)

        if record["pdf_page"] is not None:

            lines.append(
                f"PDF PAGE: {record['pdf_page']}"
            )

        else:

            lines.append(
                f"FAQ ARTICLE: {record['article_number']}"
            )

        lines.append("-" * 75)
        lines.append(record["text"])

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return output_path


def main():

    start_time = perf_counter()

    REVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    registry = json.loads(
        REGISTRY_PATH.read_text(
            encoding="utf-8"
        )
    )

    print("=" * 65)
    print("KNOWLEDGE CONTENT EXTRACTION")
    print("=" * 65)

    all_records = []
    summary = []

    for source in registry["sources"]:

        path = SOURCE_DIR / source["filename"]

        verify_integrity(
            path,
            source,
        )

        if source["document_type"] == "pdf":

            records = extract_pdf(
                path,
                source,
            )

        elif source["document_type"] == "html":

            records = extract_html(
                path,
                source,
            )

        else:

            raise ValueError(
                "Unsupported document type"
            )

        readable = sum(
            record["characters"] >= 50
            for record in records
        )

        characters = sum(
            record["characters"]
            for record in records
        )

        review_path = save_review_file(
            records,
            source,
        )

        all_records.extend(records)

        summary.append({
            "Source_ID": source["source_id"],
            "Organization": source["organization"],
            "Extracted_Units": len(records),
            "Readable_Units": readable,
            "Characters": characters,
            "Review_File": review_path.name,
            "Content_Review": "pending",
        })

        print(
            f"\n{source['source_id']} | "
            f"{source['organization']}"
        )

        print(f"Extracted units: {len(records)}")
        print(f"Readable units: {readable}")
        print(f"Characters: {characters:,}")
        print(f"Review file: {review_path.name}")

        print("[PASS] Source extraction")

    pdf_records = [
        record
        for record in all_records
        if record["pdf_page"] is not None
    ]

    html_records = [
        record
        for record in all_records
        if record["pdf_page"] is None
    ]

    record_ids = [
        (
            record["source_id"],
            record["pdf_page"],
            record["article_number"],
        )
        for record in all_records
    ]

    checks = {
        "Source count": len(summary) == 6,
        "PDF page count": len(pdf_records) == 95,
        "HTML article count": len(html_records) == 1,
        "Total extracted units": len(all_records) == 96,
        "Unique content units": (
            len(record_ids) == len(set(record_ids))
        ),
        "Readable content": all(
            record["characters"] >= 50
            for record in all_records
        ),
        "Source traceability": all(
            record["source_id"]
            and record["source_url"]
            for record in all_records
        ),
        "Pending content review": all(
            record["review_status"] == "pending"
            for record in all_records
        ),
    }

    print("\n" + "=" * 65)
    print("EXTRACTION VERIFICATION")
    print("=" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    if not all(checks.values()):

        raise RuntimeError(
            "Content extraction verification failed"
        )

    output_path = (
        REVIEW_DIR /
        "candidate_content.json"
    )

    output_path.write_text(
        json.dumps(
            all_records,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    loaded = json.loads(
        output_path.read_text(
            encoding="utf-8"
        )
    )

    assert loaded == all_records

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        RESULTS_DIR /
        "knowledge_extraction_summary.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("CONTENT EXTRACTION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(index=False)
    )

    print(f"\nSources: {len(summary)}")
    print(f"PDF pages: {len(pdf_records)}")
    print(f"HTML articles: {len(html_records)}")
    print(f"Total content units: {len(all_records)}")

    print(
        f"Total characters: "
        f"{sum(r['characters'] for r in all_records):,}"
    )

    print(
        f"Verification: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        f"Execution time: "
        f"{perf_counter() - start_time:.2f} seconds"
    )

    print("[PASS] JSON round trip")
    print("[PASS] Knowledge content extraction completed")


if __name__ == "__main__":
    main()