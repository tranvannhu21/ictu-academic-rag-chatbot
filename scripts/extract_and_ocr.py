"""
Stage 2.1 - Extract text layer & run Vietnamese OCR on raw ICTU PDF documents.

Reads data/raw/sources_manifest.json, skips known blank pages, fixes swapped
scan pages, extracts native text layers when present or runs Tesseract (vie+eng)
at 250 DPI for scanned pages, strips digital-signature watermarks, and saves
per-document raw extraction JSONs to data/processed/_ocr_cache/ (gitignored).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf
import pytesseract
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "sources_manifest.json"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "_ocr_cache"

TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
TESSDATA_DIR = os.environ.get(
    "TESSDATA_DIR", str(REPO_ROOT / "tools" / "tessdata")
)

# 1-indexed pages to skip (blank / bleed-through)
BLANK_PAGES: dict[str, set[int]] = {
    "DOC-38": {4},
    "DOC-39": {10},
    "DOC-49": {143},
    "DOC-51": {160},
    "DOC-64": {28},
}

# 1-indexed page pairs to swap in reading order
SWAP_PAGES: dict[str, list[tuple[int, int]]] = {
    "DOC-67": [(12, 13)],
}

WATERMARK_PATTERNS = [
    re.compile(r"(?:Pham Thi Huong|Hieu truong Phung Trung Nghia)\s*da ky[^\n]*", re.IGNORECASE),
    re.compile(r"Bui Thi Huong Thom[^\n]*", re.IGNORECASE),
    re.compile(r"Ban Giam hieu Do Dinh Cuong[^\n]*", re.IGNORECASE),
    re.compile(r"Số và ký hiệu:\s*\S+\s*\n?Ngày ban hành:\s*\d{2}/\d{2}/\d{4}", re.IGNORECASE),
    re.compile(r"Tài liệu này thuộc sở hữu của Đại học Thái Nguyên\. Việc phát tán, sử dụng trái phép bị nghiêm cấm\.?", re.IGNORECASE),
]


def strip_watermarks(text: str) -> str:
    """Remove repeated digital-signature watermarks and normalize Unicode."""
    text = unicodedata.normalize("NFC", text)
    for pat in WATERMARK_PATTERNS:
        text = pat.sub("", text)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ocr_page(page: pymupdf.Page, dpi: int = 250) -> str:
    """Render a PDF page to grayscale PIL image and run Tesseract vie+eng."""
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    os.environ["TESSDATA_PREFIX"] = TESSDATA_DIR
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
    return pytesseract.image_to_string(img, lang="vie+eng", config="--psm 6")


def process_document(item: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Extract all pages for a single manifest entry and cache JSON."""
    doc_id = item["id"]
    out_path = CACHE_DIR / f"{doc_id}.json"
    if out_path.exists() and not force:
        return {"id": doc_id, "status": "cached", "pages": 0}

    pdf_path = REPO_ROOT / item["file_path"]
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    skip_set = BLANK_PAGES.get(doc_id, set())

    pages_out: list[dict[str, Any]] = []
    ocr_count = 0
    text_count = 0

    for idx in range(total_pages):
        page_num = idx + 1
        if page_num in skip_set:
            continue
        page = doc[idx]
        raw_text = page.get_text("text").strip()
        if len(raw_text) >= 80:
            method = "text_layer"
            text_count += 1
            cleaned = strip_watermarks(raw_text)
        else:
            method = "ocr"
            ocr_count += 1
            cleaned = strip_watermarks(ocr_page(page))

        # Skip auto-detected empty/noise pages
        if len(re.sub(r"\s+", "", cleaned)) < 20:
            continue

        pages_out.append(
            {
                "page": page_num,
                "method": method,
                "text": cleaned,
            }
        )

    doc.close()

    # Apply known scan page swaps
    if doc_id in SWAP_PAGES:
        by_num = {p["page"]: p for p in pages_out}
        for a, b in SWAP_PAGES[doc_id]:
            if a in by_num and b in by_num:
                ia = pages_out.index(by_num[a])
                ib = pages_out.index(by_num[b])
                pages_out[ia], pages_out[ib] = pages_out[ib], pages_out[ia]

    payload = {
        "id": doc_id,
        "mang": item["mang"],
        "ten_tai_lieu": item["ten_tai_lieu"],
        "file_path": item["file_path"],
        "hieu_luc": item["hieu_luc"],
        "ghi_chu": item.get("ghi_chu", ""),
        "total_pdf_pages": total_pages,
        "extracted_pages": len(pages_out),
        "pages": pages_out,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "id": doc_id,
        "status": "ok",
        "text_pages": text_count,
        "ocr_pages": ocr_count,
        "kept_pages": len(pages_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text & OCR raw PDFs.")
    parser.add_argument("--doc-ids", nargs="*", help="Optional subset of DOC IDs.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--force", action="store_true", help="Re-process cached documents.")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if args.doc_ids:
        target = set(args.doc_ids)
        manifest = [m for m in manifest if m["id"] in target]

    print(f"Processing {len(manifest)} documents with {args.workers} workers...")
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_document, item, args.force): item["id"] for item in manifest}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  [{res['id']}] {res}")

    print(f"Done: {len(results)} documents processed.")


if __name__ == "__main__":
    main()
