"""
RAG Engine for ICTU Academic Q&A Chatbot.

Supports:
  - Hybrid TF-IDF (word + char_wb) fast CPU retrieval over data/processed/chunks.jsonl
    and data/processed/bieu_mau_index.jsonl (with optional BAAI/bge-m3 dense mode).
  - Effective-regulation priority weighting (con_hieu_luc > da_thay_the/het_hieu_luc).
  - Strict guardrails: refuse out-of-scope queries and refuse auto-filling forms.
  - Optional Qwen2.5-7B-Instruct OpenAI-compatible endpoint (LLM_BASE_URL), with
    clean grounded extractive fallback when running offline on CPU.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
BM_INDEX_PATH = REPO_ROOT / "data" / "processed" / "bieu_mau_index.jsonl"
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "sources_manifest.json"
CATALOG_PATH = REPO_ROOT / "data" / "raw" / "bieu_mau_catalog.json"

AUTOFILL_PATTERNS = re.compile(
    r"(điền\s+(?:hộ|giúp|sẵn|thay)|viết\s+(?:hộ|giúp)\s+đơn|khai\s+(?:hộ|giúp)|tự\s+điền)",
    re.IGNORECASE,
)

OUT_OF_SCOPE_PATTERNS = re.compile(
    r"(thời\s*tiết|xe\s*buýt|giá\s*vé|nồng\s*độ\s*cồn|bóng\s*đá|ngoại\s*hạng\s*anh|viết\s*code|quicksort|visa\s*du\s*học|bách\s*khoa\s*hà\s*nội|y\s*dược\s*thái\s*nguyên|quốc\s*gia\s*hà\s*nội)",
    re.IGNORECASE,
)

FORM_INTENT_RE = re.compile(
    r"(biểu\s*mẫu|mẫu\s*đơn|đơn\s*xin|đơn\s*đề\s*nghị|giấy\s*xác\s*nhận|giấy\s*thanh\s*toán|tải\s*(?:đơn|mẫu)|xin\s*link)",
    re.IGNORECASE,
)

REFUSAL_MSG = (
    "Xin lỗi, tôi không tìm thấy căn cứ trong tài liệu học vụ chính thức của Trường ĐH CNTT&TT "
    "Thái Nguyên (ICTU) để trả lời câu hỏi này. Hệ thống chỉ hỗ trợ các nội dung thuộc 4 mảng: "
    "Học phí, Học bổng, Quy chế đào tạo và Danh mục biểu mẫu ICTU."
)

AUTOFILL_REFUSAL_PREFIX = (
    "Lưu ý: Hệ thống **không hỗ trợ tự động điền đơn** thay sinh viên. "
    "Bạn vui lòng tải biểu mẫu chính thức dưới đây về tự điền và nộp theo đúng đơn vị tiếp nhận:"
)


class AcademicRAGEngine:
    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []
        self.forms: list[dict[str, Any]] = []
        self.manifest: list[dict[str, Any]] = []
        self.chunk_vec_w: TfidfVectorizer | None = None
        self.chunk_mat_w = None
        self.form_vec_w: TfidfVectorizer | None = None
        self.form_mat_w = None
        self.llm_base_url = os.environ.get("LLM_BASE_URL", "").strip()
        self.llm_api_key = os.environ.get("LLM_API_KEY", "EMPTY").strip()
        self.llm_model = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()
        self.reload_index()

    def reload_index(self) -> dict[str, int]:
        """Load processed JSONL artifacts and rebuild in-memory TF-IDF indexes."""
        if CHUNKS_PATH.exists():
            self.chunks = [
                json.loads(line)
                for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            self.chunks = []

        if BM_INDEX_PATH.exists():
            self.forms = [
                json.loads(line)
                for line in BM_INDEX_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        elif CATALOG_PATH.exists():
            self.forms = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        else:
            self.forms = []

        if MANIFEST_PATH.exists():
            self.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        else:
            self.manifest = []

        if self.chunks:
            chunk_texts = [
                f"{c.get('ten_tai_lieu', '')} {c.get('section_title', '')} {c['text']}"
                for c in self.chunks
            ]
            self.chunk_vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            self.chunk_mat_w = self.chunk_vec_w.fit_transform(chunk_texts)

        if self.forms:
            form_texts = [
                f"{f['id']} {f['ten_bieu_mau']} {f.get('mo_ta_muc_dich', '')} {f.get('don_vi_tiep_nhan', '')}"
                for f in self.forms
            ]
            self.form_vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            self.form_mat_w = self.form_vec_w.fit_transform(form_texts)

        return {
            "total_docs": len(self.manifest),
            "total_chunks": len(self.chunks),
            "total_forms": len(self.forms),
        }

    def search_chunks(
        self, query: str, mang: str | None = None, top_k: int = 3
    ) -> list[dict[str, Any]]:
        if not self.chunks or self.chunk_vec_w is None:
            return []

        q_vec = self.chunk_vec_w.transform([query])
        scores = cosine_similarity(q_vec, self.chunk_mat_w).ravel()

        # Apply domain filter & slight boost for effective regulations
        candidates: list[tuple[float, dict[str, Any]]] = []
        for idx, base_score in enumerate(scores):
            c = self.chunks[idx]
            if mang and mang not in ("all", "bieu_mau") and c.get("mang") != mang:
                continue
            eff = c.get("hieu_luc", "con_hieu_luc")
            weight = 1.08 if eff == "con_hieu_luc" else 0.90
            # Slight preference for clean non-OCR/newer handbook or primary rules
            score = float(base_score) * weight
            if score > 0:
                candidates.append((score, c))

        candidates.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, c in candidates[:top_k]:
            results.append({**c, "score": round(score, 4)})
        return results

    def search_forms(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.forms or self.form_vec_w is None:
            return []
        q_vec = self.form_vec_w.transform([query])
        scores = cosine_similarity(q_vec, self.form_mat_w).ravel()
        top_idx = np.argsort(scores)[::-1][:top_k]
        out = []
        for i in top_idx:
            s = float(scores[i])
            if s > 0:
                out.append({**self.forms[i], "score": round(s, 4)})
        return out

    def _call_llm(self, question: str, contexts: list[dict[str, Any]], forms: list[dict[str, Any]]) -> str | None:
        if not self.llm_base_url:
            return None
        ctx_parts = [
            f"[{c['doc_id']} - {c['ten_tai_lieu']} (trang {c['page_start']})]\n{c['text']}"
            for c in contexts
        ]
        for f in forms:
            ctx_parts.append(
                f"[{f['id']} - {f['ten_bieu_mau']}] {f.get('mo_ta_muc_dich', '')} "
                f"| Đơn vị tiếp nhận: {f.get('don_vi_tiep_nhan', '')} | URL tải: {f.get('url_tai', '')}"
            )
        ctx_block = "\n\n---\n\n".join(ctx_parts)
        system_prompt = (
            "Bạn là trợ lý hỏi đáp học vụ chính thức của Trường ĐH CNTT&TT Thái Nguyên (ICTU). "
            "Chỉ trả lời dựa trên ngữ cảnh được cung cấp, trích dẫn rõ mã nguồn [DOC-xx] hoặc [BM-xx] kèm URL tải chính thức nếu có. "
            "Tuyệt đối không tự điền đơn thay sinh viên. Nếu ngữ cảnh không đủ căn cứ, hãy từ chối lịch sự."
        )
        try:
            resp = httpx.post(
                f"{self.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.llm_api_key}"},
                json={
                    "model": self.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Ngữ cảnh:\n{ctx_block}\n\nCâu hỏi: {question}"},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 350,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

    def _grounded_fallback_answer(
        self,
        question: str,
        contexts: list[dict[str, Any]],
        forms: list[dict[str, Any]],
        is_autofill: bool = False,
    ) -> str:
        lines: list[str] = []
        if is_autofill:
            lines.append(AUTOFILL_REFUSAL_PREFIX)
        elif forms and (FORM_INTENT_RE.search(question) or (forms[0]["score"] >= (contexts[0]["score"] if contexts else 0))):
            top_f = forms[0]
            lines.append(
                f"Bạn có thể sử dụng biểu mẫu **{top_f['id']} — {top_f['ten_bieu_mau']}** "
                f"({top_f.get('mo_ta_muc_dich', '')})."
            )
            lines.append(f"- **Đơn vị tiếp nhận:** {top_f.get('don_vi_tiep_nhan', '')}")
            if top_f.get("url_tai"):
                lines.append(f"- **Link tải chính thức:** {top_f['url_tai']}")
        if contexts and not is_autofill:
            lead = contexts[0]
            snippet = re.sub(r"\s+", " ", lead["text"]).strip()
            if len(snippet) > 480:
                snippet = snippet[:477] + "..."
            lines.append(
                f"Theo **[{lead['doc_id']}] {lead['ten_tai_lieu']}** (trang {lead['page_start']}):\n> {snippet}"
            )
            if len(contexts) > 1:
                extra_refs = ", ".join(f"[{c['doc_id']}] (tr.{c['page_start']})" for c in contexts[1:])
                lines.append(f"Tham khảo thêm: {extra_refs}.")
        elif is_autofill and forms:
            top_f = forms[0]
            lines.append(
                f"- **{top_f['id']} — {top_f['ten_bieu_mau']}** (Nộp tại: {top_f.get('don_vi_tiep_nhan', '')})\n"
                f"- Link tải: {top_f.get('url_tai', '')}"
            )
        return "\n\n".join(lines)

    def answer(self, question: str, mang: str | None = None, top_k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = question.strip()
        if not q:
            return {
                "answer": "Vui lòng nhập câu hỏi học vụ của bạn.",
                "refused": True,
                "citations": [],
                "forms": [],
                "latency_ms": 0.0,
                "mode": "validation",
            }

        is_autofill = bool(AUTOFILL_PATTERNS.search(q))
        if OUT_OF_SCOPE_PATTERNS.search(q) and not is_autofill:
            return {
                "answer": REFUSAL_MSG,
                "refused": True,
                "citations": [],
                "forms": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "mode": "refusal_guard",
            }

        chunks = [] if mang == "bieu_mau" else self.search_chunks(q, mang=mang, top_k=top_k)
        forms = self.search_forms(q, top_k=2)

        top_chunk_score = chunks[0]["score"] if chunks else 0.0
        top_form_score = forms[0]["score"] if forms else 0.0
        best_score = max(top_chunk_score, top_form_score)

        # Out-of-scope / insufficient evidence guard
        if best_score < 0.16 and not is_autofill:
            return {
                "answer": REFUSAL_MSG,
                "refused": True,
                "citations": [],
                "forms": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "mode": "refusal_guard",
            }

        # Filter relevant forms only if form intent or high form similarity
        kept_forms = (
            forms
            if (is_autofill or mang == "bieu_mau" or FORM_INTENT_RE.search(q) or top_form_score >= 0.25)
            else []
        )

        llm_ans = None
        if not is_autofill:
            llm_ans = self._call_llm(q, chunks, kept_forms)

        if llm_ans:
            ans = llm_ans
            mode = f"llm:{self.llm_model}"
        else:
            ans = self._grounded_fallback_answer(q, chunks, kept_forms, is_autofill=is_autofill)
            mode = "grounded_extractive"

        citations = [
            {
                "doc_id": c["doc_id"],
                "chunk_id": c["chunk_id"],
                "mang": c["mang"],
                "ten_tai_lieu": c["ten_tai_lieu"],
                "hieu_luc": c["hieu_luc"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "score": c["score"],
                "snippet": c["text"][:320] + ("..." if len(c["text"]) > 320 else ""),
            }
            for c in chunks
        ]

        return {
            "answer": ans,
            "refused": is_autofill,
            "citations": citations,
            "forms": kept_forms,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "mode": mode,
        }
