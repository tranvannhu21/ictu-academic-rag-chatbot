"""
Stage 2.2 - Clean extracted text, strip student PII, normalize Unicode, and
chunk into structure-aware segments sized for Vietnamese bi-encoder (<=256 tok)
and BGE-M3.

Outputs (committed to git, PII-free):
  - data/processed/documents.jsonl
  - data/processed/chunks.jsonl
  - data/processed/bieu_mau_index.jsonl
  - data/processed/preprocessing_report.json
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "sources_manifest.json"
CATALOG_PATH = REPO_ROOT / "data" / "raw" / "bieu_mau_catalog.json"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "_ocr_cache"
OUT_DIR = REPO_ROOT / "data" / "processed"

# Chunking parameters tuned for bkai-foundation-models/vietnamese-bi-encoder (256 tokens)
TARGET_CHARS = 850
MAX_CHARS = 1050
OVERLAP_CHARS = 120

MSV_RE = re.compile(r"\bDTC\d{6,15}[A-Z0-9]*\b", re.IGNORECASE)
BANK_ACC_RE = re.compile(r"\b\d{11,16}\b")
DOB_RE = re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b")
STUDENT_ROW_HEADER_RE = re.compile(
    r"(?:Mã\s*(?:SV|sinh\s*viên)|Số\s*tài\s*khoản|Vietinbank|DANH\s*SÁCH\s*SINH\s*VIÊN)",
    re.IGNORECASE,
)
CLASS_TOKEN_RE = re.compile(
    r"\b(?:CNTT|KTPM|HTTT|KTMT|ATTT|TMĐT|ĐTVT|KTĐĐT|CNTĐH|K\d{2}[A-Z]?)\b"
)
HEADING_RE = re.compile(
    r"^(?:CHƯƠNG\s+[IVX\d]+|Điều\s+\d+[\.:]|MỤC\s+\d+|[IVX]+\.\s+[^\n]+|\d+\.\s+[A-ZÀ-Ỹ][^\n]{3,80})$"
)


def is_student_pii_line(line: str, doc_id: str) -> bool:
    """Detect lines belonging to student payout/sample tables containing PII."""
    if MSV_RE.search(line):
        return True
    if doc_id == "DOC-51" and ("Nguyễn Hữu Bắc" in line or "DTC21H4802010269" in line):
        return True
    # In scholarship award decisions (DOC-13..DOC-39), drop student table rows
    if doc_id.startswith("DOC-") and doc_id[4:].isdigit() and 13 <= int(doc_id[4:]) <= 39:
        if BANK_ACC_RE.search(line):
            return True
        if DOB_RE.search(line) and (CLASS_TOKEN_RE.search(line) or len(line.split()) >= 5):
            return True
        # Numbered row with Vietnamese name + class/money, e.g. "12 Nguyễn Văn A CNTT K22 ..."
        if re.match(r"^\s*\d{1,3}\s+[A-ZÀ-Ỹ][a-zà-ỹ]+", line) and (
            CLASS_TOKEN_RE.search(line) or re.search(r"\d{1,3}(?:[.,]\d{3}){2}", line)
        ):
            return True
    # In DOC-73 (QD 223/2019), drop sample student rows in KT_02/KT_03/KT_05
    if doc_id == "DOC-73":
        if DOB_RE.search(line) and re.search(r"\b(?:Nguyễn|Trần|Lê|Phạm|Hoàng|Đỗ|Vũ)\b", line):
            return True
    return False


def clean_page_text(text: str, doc_id: str) -> tuple[str, int, int]:
    """Normalize text and strip/mask student PII. Returns (cleaned, removed_lines, masked_tokens)."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    kept_lines: list[str] = []
    removed_lines = 0
    masked_tokens = 0
    in_pii_table = False

    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            if not in_pii_table:
                kept_lines.append("")
            continue

        # Detect start of student payout list in DOC-13..DOC-39
        if doc_id.startswith("DOC-") and doc_id[4:].isdigit() and 13 <= int(doc_id[4:]) <= 39:
            if STUDENT_ROW_HEADER_RE.search(line) and not re.search(
                r"Tổng\s*hợp|Khối\s*ngành|Mức\s*tiền", line, re.IGNORECASE
            ):
                in_pii_table = True
                removed_lines += 1
                continue
            # Exit PII table mode if we reach an aggregate summary or signature block
            if in_pii_table and re.search(
                r"^(?:Tổng\s*(?:cộng|số|kinh\s*phí)|BẢNG\s*TỔNG\s*HỢP|KT\.\s*HIỆU\s*TRƯỞNG|HIỆU\s*TRƯỞNG|Nơi\s*nhận)",
                line,
                re.IGNORECASE,
            ):
                in_pii_table = False

        if is_student_pii_line(line, doc_id):
            removed_lines += 1
            continue

        if in_pii_table:
            removed_lines += 1
            continue

        # Global safeguard masking
        line, n_msv = MSV_RE.subn("[MSV_REDACTED]", line)
        line, n_bank = BANK_ACC_RE.subn("[STK_REDACTED]", line)
        masked_tokens += n_msv + n_bank
        kept_lines.append(line)

    joined = "\n".join(kept_lines)
    # Fix soft hyphenated line breaks and collapse blank lines
    joined = re.sub(r"-\n(?=[a-zà-ỹ])", "", joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined, removed_lines, masked_tokens


def split_sections(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group cleaned page texts into heading-aware blocks with page spans."""
    blocks: list[dict[str, Any]] = []
    cur_heading = ""
    cur_lines: list[str] = []
    p_start = pages[0]["page"] if pages else 1
    p_end = p_start

    for p in pages:
        pno = p["page"]
        for line in p["text"].split("\n"):
            if HEADING_RE.match(line.strip()) and len("\n".join(cur_lines)) >= 120:
                blocks.append(
                    {
                        "section_title": cur_heading,
                        "page_start": p_start,
                        "page_end": p_end,
                        "text": "\n".join(cur_lines).strip(),
                    }
                )
                cur_heading = line.strip()
                cur_lines = [line]
                p_start = pno
                p_end = pno
            else:
                if not cur_lines:
                    p_start = pno
                cur_lines.append(line)
                p_end = pno

    if cur_lines:
        text = "\n".join(cur_lines).strip()
        if text:
            blocks.append(
                {
                    "section_title": cur_heading,
                    "page_start": p_start,
                    "page_end": p_end,
                    "text": text,
                }
            )
    return blocks


def chunk_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split heading blocks into retrieval chunks <= MAX_CHARS with overlap."""
    chunks: list[dict[str, Any]] = []
    for blk in blocks:
        text = blk["text"]
        if len(text) <= MAX_CHARS:
            if len(text) >= 40:
                chunks.append(blk)
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        buf = ""
        for para in paragraphs:
            if len(para) > MAX_CHARS:
                # Sentence/line split for very long paragraphs
                parts = re.split(r"(?<=[\.\;\!\?])\s+|\n", para)
            else:
                parts = [para]

            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if len(buf) + len(part) + 1 <= TARGET_CHARS:
                    buf = f"{buf}\n{part}".strip() if buf else part
                else:
                    if len(buf) >= 40:
                        chunks.append(
                            {
                                "section_title": blk["section_title"],
                                "page_start": blk["page_start"],
                                "page_end": blk["page_end"],
                                "text": buf,
                            }
                        )
                    overlap = buf[-OVERLAP_CHARS:] if len(buf) > OVERLAP_CHARS else buf
                    buf = f"{overlap}\n{part}".strip() if overlap else part
                    while len(buf) > MAX_CHARS:
                        chunks.append(
                            {
                                "section_title": blk["section_title"],
                                "page_start": blk["page_start"],
                                "page_end": blk["page_end"],
                                "text": buf[:MAX_CHARS],
                            }
                        )
                        buf = buf[MAX_CHARS - OVERLAP_CHARS :]

        if len(buf) >= 40:
            chunks.append(
                {
                    "section_title": blk["section_title"],
                    "page_start": blk["page_start"],
                    "page_end": blk["page_end"],
                    "text": buf,
                }
            )
    return chunks


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    docs_out = []
    chunks_out = []
    total_pii_lines = 0
    total_pii_masked = 0
    missing_cache = []

    for item in manifest:
        doc_id = item["id"]
        cache_file = CACHE_DIR / f"{doc_id}.json"
        if not cache_file.exists():
            missing_cache.append(doc_id)
            continue

        raw_doc = json.loads(cache_file.read_text(encoding="utf-8"))
        cleaned_pages: list[dict[str, Any]] = []
        doc_pii_lines = 0
        doc_pii_masked = 0

        for p in raw_doc["pages"]:
            cleaned_txt, rm_lines, masked = clean_page_text(p["text"], doc_id)
            doc_pii_lines += rm_lines
            doc_pii_masked += masked
            if len(re.sub(r"\s+", "", cleaned_txt)) >= 25:
                cleaned_pages.append({"page": p["page"], "method": p["method"], "text": cleaned_txt})

        total_pii_lines += doc_pii_lines
        total_pii_masked += doc_pii_masked

        if not cleaned_pages:
            continue

        full_text = "\n\n".join(p["text"] for p in cleaned_pages)
        docs_out.append(
            {
                "doc_id": doc_id,
                "mang": item["mang"],
                "ten_tai_lieu": item["ten_tai_lieu"],
                "file_path": item["file_path"],
                "hieu_luc": item["hieu_luc"],
                "kept_pages": len(cleaned_pages),
                "char_count": len(full_text),
                "pii_lines_removed": doc_pii_lines,
                "pii_tokens_masked": doc_pii_masked,
                "text": full_text,
            }
        )

        blocks = split_sections(cleaned_pages)
        doc_chunks = chunk_blocks(blocks)
        for idx, ch in enumerate(doc_chunks, start=1):
            chunks_out.append(
                {
                    "chunk_id": f"{doc_id}_C{idx:03d}",
                    "doc_id": doc_id,
                    "mang": item["mang"],
                    "ten_tai_lieu": item["ten_tai_lieu"],
                    "hieu_luc": item["hieu_luc"],
                    "file_path": item["file_path"],
                    "page_start": ch["page_start"],
                    "page_end": ch["page_end"],
                    "section_title": ch["section_title"],
                    "char_count": len(ch["text"]),
                    "text": ch["text"],
                }
            )

    (OUT_DIR / "documents.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in docs_out) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks_out) + "\n",
        encoding="utf-8",
    )

    # Export forms index
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    bm_lines = []
    for bm in catalog:
        search_text = (
            f"{bm['ten_bieu_mau']}. {bm['mo_ta_muc_dich']} "
            f"Đơn vị tiếp nhận: {bm['don_vi_tiep_nhan']}."
        )
        bm_lines.append(json.dumps({**bm, "search_text": search_text}, ensure_ascii=False))
    (OUT_DIR / "bieu_mau_index.jsonl").write_text("\n".join(bm_lines) + "\n", encoding="utf-8")

    report = {
        "total_manifest_docs": len(manifest),
        "processed_docs": len(docs_out),
        "missing_cache_docs": missing_cache,
        "total_chunks": len(chunks_out),
        "avg_chunk_chars": round(sum(c["char_count"] for c in chunks_out) / max(1, len(chunks_out)), 1),
        "total_pii_lines_removed": total_pii_lines,
        "total_pii_tokens_masked": total_pii_masked,
        "total_bieu_mau": len(catalog),
    }
    (OUT_DIR / "preprocessing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
