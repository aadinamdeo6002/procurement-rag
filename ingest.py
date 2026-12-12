from pathlib import Path
from pypdf import PdfReader

DATA_DIR = Path("data")


def load_pdfs(data_dir=DATA_DIR):
    """Read every PDF and return one record per page."""
    pages = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append({"source": pdf_path.name, "page": i + 1, "text": text})
    return pages


if __name__ == "__main__":
    pages = load_pdfs()

    # Summary per file: pages, characters, and pages with almost no text
    stats = {}
    for p in pages:
        s = stats.setdefault(p["source"], {"pages": 0, "chars": 0, "empty": 0})
        s["pages"] += 1
        s["chars"] += len(p["text"])
        if len(p["text"].strip()) < 50:
            s["empty"] += 1

    for name, s in stats.items():
        print(f"{name:28} pages={s['pages']:4}  chars={s['chars']:9,}  near-empty={s['empty']}")

    print("\n--- Sample: page 10 of the first file ---\n")
    print(pages[9]["text"][:800])