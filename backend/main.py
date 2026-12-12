"""
FastAPI backend for ICTU Academic RAG Chatbot.

Provides:
  - Public Q&A chat endpoint with source citations and official form links.
  - Form catalog search/listing API (33 ICTU forms).
  - Stage 3 experiment benchmark results endpoint.
  - Admin endpoints (protected by X-Admin-Token) to update form URLs, verify
    live HTTP links, and upload new PDF documents with SHA-256 deduplication.
  - Static file serving for the minimalist frontend at /.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.rag_engine import (
    BM_INDEX_PATH,
    CATALOG_PATH,
    MANIFEST_PATH,
    REPO_ROOT,
    AcademicRAGEngine,
)
from scripts.clean_and_chunk import chunk_blocks, clean_page_text, split_sections
from scripts.extract_and_ocr import process_document

FRONTEND_OUT_DIR = REPO_ROOT / "frontend" / "out"
RESULTS_PATH = REPO_ROOT / "results" / "embedding_comparison.json"
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()
VALID_MANG = {"hoc_phi", "hoc_bong", "quy_che"}

app = FastAPI(
    title="ICTU Academic RAG Chatbot API",
    version="1.0.0",
    description="Hệ thống hỏi đáp học vụ ICTU dựa trên RAG (Học phí, Học bổng, Quy chế, Biểu mẫu).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = AcademicRAGEngine()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mang: str | None = None
    top_k: int = Field(default=3, ge=1, le=8)


class FormUpdateRequest(BaseModel):
    url_tai: str | None = None
    mo_ta_muc_dich: str | None = None
    don_vi_tiep_nhan: str | None = None
    trang_thai_duyet: str | None = None


def require_admin(x_admin_token: str = Header(default="")) -> None:
    if not ADMIN_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Chức năng quản trị đang bị khóa vì chưa cấu hình biến môi trường ADMIN_TOKEN.",
        )
    if x_admin_token.strip() != ADMIN_TOKEN:
        raise HTTPException(
            status_code=401,
            detail="Sai hoặc thiếu mã xác thực Admin (X-Admin-Token).",
        )


def slugify_filename(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", norm.lower()).strip("_")
    return slug[:60] or "tai_lieu_moi"


def check_url_status(url: str) -> int:
    if not url:
        return 0
    try:
        with httpx.Client(follow_redirects=True, timeout=10.0) as client:
            r = client.head(url, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code in (400, 405):
                r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            return r.status_code
    except Exception:
        return 0


def sync_bieu_mau_index(catalog: list[dict[str, Any]]) -> None:
    lines = []
    for bm in catalog:
        search_text = (
            f"{bm['ten_bieu_mau']}. {bm.get('mo_ta_muc_dich', '')} "
            f"Đơn vị tiếp nhận: {bm.get('don_vi_tiep_nhan', '')}."
        )
        lines.append(json.dumps({**bm, "search_text": search_text}, ensure_ascii=False))
    BM_INDEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if engine.is_ready else "degraded",
        "total_docs": len(engine.manifest),
        "total_chunks": len(engine.chunks),
        "total_forms": len(engine.forms),
        "llm_mode": engine.llm_model if engine.llm_base_url else "extractive_fallback",
        "embedding_model": engine.embedding_model,
        "vector_store_ready": engine.is_ready,
        "retrieval_error": engine.retrieval_error,
    }


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    try:
        return engine.answer(req.question, mang=req.mang, top_k=req.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/forms")
def list_forms(q: str = "", nhom: str = "") -> dict[str, Any]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    ql = q.strip().lower()
    items = []
    for f in catalog:
        if nhom and nhom != "all" and f.get("nhom") != nhom:
            continue
        if ql:
            hay = f"{f['id']} {f['ten_bieu_mau']} {f.get('mo_ta_muc_dich', '')} {f.get('don_vi_tiep_nhan', '')}".lower()
            if ql not in hay:
                continue
        items.append(f)
    return {"total": len(items), "items": items}


@app.get("/api/experiments")
def get_experiments() -> dict[str, Any]:
    if not RESULTS_PATH.exists():
        return {"items": []}
    return {"items": json.loads(RESULTS_PATH.read_text(encoding="utf-8"))}


@app.post("/api/admin/verify")
def admin_verify(_: None = Depends(require_admin)) -> dict[str, bool]:
    return {"verified": True}


@app.get("/api/admin/sources")
def admin_sources(_: None = Depends(require_admin)) -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"total": len(manifest), "items": manifest}


@app.patch("/api/admin/forms/{bm_id}")
def admin_update_form(
    bm_id: str, body: FormUpdateRequest, _: None = Depends(require_admin)
) -> dict[str, Any]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    target = next((x for x in catalog if x["id"] == bm_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy biểu mẫu {bm_id}.")

    if body.url_tai is not None:
        target["url_tai"] = body.url_tai.strip()
        target["http_status"] = check_url_status(target["url_tai"])
        target["last_checked"] = datetime.date.today().isoformat()
    if body.mo_ta_muc_dich is not None:
        target["mo_ta_muc_dich"] = body.mo_ta_muc_dich.strip()
    if body.don_vi_tiep_nhan is not None:
        target["don_vi_tiep_nhan"] = body.don_vi_tiep_nhan.strip()
    if body.trang_thai_duyet is not None:
        target["trang_thai_duyet"] = body.trang_thai_duyet.strip()

    CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    sync_bieu_mau_index(catalog)
    engine.reload_index(rebuild_forms=True)
    return {"updated": target}


@app.post("/api/admin/forms/check-links")
def admin_check_links(
    bm_id: str | None = None, _: None = Depends(require_admin)
) -> dict[str, Any]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    today = datetime.date.today().isoformat()
    checked = []
    for item in catalog:
        if bm_id and item["id"] != bm_id:
            continue
        code = check_url_status(item.get("url_tai", ""))
        item["http_status"] = code
        item["last_checked"] = today
        if code == 200:
            item["trang_thai_duyet"] = "da_duyet"
        checked.append({"id": item["id"], "http_status": code})

    CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    sync_bieu_mau_index(catalog)
    engine.reload_index()
    ok_count = sum(1 for c in checked if c["http_status"] == 200)
    return {"checked": len(checked), "http_200": ok_count, "details": checked}


@app.post("/api/admin/documents/upload")
async def admin_upload_document(
    mang: str = Form(...),
    ten_tai_lieu: str = Form(...),
    hieu_luc: str = Form("con_hieu_luc"),
    url_nguon: str = Form(""),
    file: UploadFile = File(...),
    _: None = Depends(require_admin),
) -> dict[str, Any]:
    if mang not in VALID_MANG:
        raise HTTPException(status_code=400, detail=f"Mảng không hợp lệ. Chọn một trong: {sorted(VALID_MANG)}")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tải lên file PDF.")

    raw_bytes = await file.read()
    new_hash = hashlib.sha256(raw_bytes).hexdigest()

    # Check SHA-256 duplicate against data/raw/
    raw_dir = REPO_ROOT / "data" / "raw"
    for existing in raw_dir.rglob("*.pdf"):
        if hashlib.sha256(existing.read_bytes()).hexdigest() == new_hash:
            raise HTTPException(
                status_code=409,
                detail=f"File bị trùng SHA-256 với tài liệu đã có: {existing.relative_to(REPO_ROOT).as_posix()}",
            )

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    max_num = max(
        (int(x["id"].split("-")[1]) for x in manifest if x["id"].startswith("DOC-") and x["id"][4:].isdigit()),
        default=0,
    )
    new_id = f"DOC-{max_num + 1:02d}"
    safe_name = f"{new_id.lower()}_{slugify_filename(ten_tai_lieu)}.pdf"
    rel_path = f"data/raw/{mang}/{safe_name}"
    dest = REPO_ROOT / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw_bytes)

    entry = {
        "id": new_id,
        "mang": mang,
        "ten_tai_lieu": ten_tai_lieu.strip(),
        "file_path": rel_path,
        "url_nguon": url_nguon.strip(),
        "ngay_tai": datetime.date.today().isoformat(),
        "dinh_dang": "pdf",
        "hieu_luc": hieu_luc,
        "trang_thai_duyet": "da_tai",
        "ghi_chu": "Tải lên qua trang Admin Web App; đã kiểm tra không trùng SHA-256.",
    }
    manifest.append(entry)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Extract, clean, and append chunks immediately
    process_document(entry, force=True)
    cache_path = REPO_ROOT / "data" / "processed" / "_ocr_cache" / f"{new_id}.json"
    raw_doc = json.loads(cache_path.read_text(encoding="utf-8"))
    cleaned_pages = []
    for p in raw_doc["pages"]:
        cleaned_txt, _, _ = clean_page_text(p["text"], new_id)
        if len(re.sub(r"\s+", "", cleaned_txt)) >= 25:
            cleaned_pages.append({"page": p["page"], "method": p["method"], "text": cleaned_txt})

    blocks = split_sections(cleaned_pages)
    new_chunks = chunk_blocks(blocks)
    chunks_path = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
    with chunks_path.open("a", encoding="utf-8") as fh:
        for idx, ch in enumerate(new_chunks, start=1):
            rec = {
                "chunk_id": f"{new_id}_C{idx:03d}",
                "doc_id": new_id,
                "mang": mang,
                "ten_tai_lieu": entry["ten_tai_lieu"],
                "hieu_luc": hieu_luc,
                "file_path": rel_path,
                "page_start": ch["page_start"],
                "page_end": ch["page_end"],
                "section_title": ch["section_title"],
                "char_count": len(ch["text"]),
                "text": ch["text"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = engine.reload_index(rebuild_chunks=True)
    return {
        "document": entry,
        "added_chunks": len(new_chunks),
        "index_stats": stats,
    }


if FRONTEND_OUT_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_OUT_DIR), html=True), name="frontend")
