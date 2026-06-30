import fitz

def extract_pages(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            pages.append((i, text))

    doc.close()
    return pages


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        print("Usage: python3 extractor.py yourfile.pdf")
        sys.exit(1)

    pages = extract_pages(path)
    print(f"\nExtracted {len(pages)} pages\n")

    for num, text in pages[:2]:
        print(f"--- Page {num} ---")
        print(text[:400])
        print()
