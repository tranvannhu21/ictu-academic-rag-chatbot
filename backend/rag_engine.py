"""
Dense RAG Engine for ICTU Academic Q&A Chatbot.

Supports:
  - Dense retrieval using SentenceTransformers (default: BAAI/bge-m3, configurable
    via EMBEDDING_MODEL) over data/processed/chunks.jsonl and
    data/processed/bieu_mau_index.jsonl.
  - Persistent vector embeddings in vector_store/ (can be precomputed on Colab
    and copied locally, and automatically updated when documents or forms change).
  - Effective-regulation priority weighting (con_hieu_luc > da_thay_the/het_hieu_luc).
  - Similarity-threshold refusal guard (calibrated on dev data, not test_set.json)
    plus autofill refusal guard.
  - Qwen2.5-7B-Instruct via OpenAI-compatible LLM_BASE_URL, with explicit
    extractive fallback status when LLM is unavailable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
BM_INDEX_PATH = REPO_ROOT / "data" / "processed" / "bieu_mau_index.jsonl"
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "sources_manifest.json"
CATALOG_PATH = REPO_ROOT / "data" / "raw" / "bieu_mau_catalog.json"
DEFAULT_VECTOR_STORE_DIR = REPO_ROOT / "vector_store"

AUTOFILL_PATTERNS = re.compile(
    r"(điền\s+(?:hộ|giúp|sẵn|thay)|viết\s+(?:hộ|giúp)\s+đơn|khai\s+(?:hộ|giúp)|tự\s+điền)",
    re.IGNORECASE,
)

FORM_INTENT_RE = re.compile(
    r"(biểu\s*mẫu|mẫu\s*đơn|đơn\s*xin|đơn\s*đề\s*nghị|giấy\s*xác\s*nhận|giấy\s*thanh\s*toán|tải\s*(?:đơn|mẫu)|xin\s*link)",
    re.IGNORECASE,
)

REFUSAL_MSG = (
    "Xin lỗi, tôi chưa đủ căn cứ trong tài liệu học vụ chính thức của Trường ĐH CNTT&TT "
    "Thái Nguyên (ICTU) để trả lời câu hỏi này. Hệ thống chỉ hỗ trợ các nội dung thuộc 4 mảng: "
    "Học phí, Học bổng, Quy chế đào tạo và Danh mục biểu mẫu ICTU."
)

AUTOFILL_REFUSAL_PREFIX = (
    "Lưu ý: Hệ thống **không hỗ trợ tự động điền đơn** thay sinh viên. "
    "Bạn vui lòng tải biểu mẫu chính thức dưới đây về tự điền và nộp theo đúng đơn vị tiếp nhận:"
)


def format_chunk_text(chunk: dict[str, Any]) -> str:
    """Match chunk text formatting in notebooks/02_rag_eval_colab.ipynb."""
    return f"[{chunk['doc_id']} - {chunk.get('ten_tai_lieu', '')}]\n{chunk['text']}"


def format_form_text(bm: dict[str, Any]) -> str:
    """Match form text formatting in notebooks/02_rag_eval_colab.ipynb."""
    return (
        f"[{bm['id']} - {bm['ten_bieu_mau']}] {bm.get('mo_ta_muc_dich', '')} "
        f"(Nộp tại: {bm.get('don_vi_tiep_nhan', '')}). Link tải: {bm.get('url_tai', '')}"
    )


def _hash_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class AcademicRAGEngine:
    def __init__(self, encoder: Any | None = None) -> None:
        self.chunks: list[dict[str, Any]] = []
        self.forms: list[dict[str, Any]] = []
        self.manifest: list[dict[str, Any]] = []

        self.embedding_model = (
            os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3"
        )
        self.vector_store_dir = Path(
            os.environ.get("VECTOR_STORE_DIR", str(DEFAULT_VECTOR_STORE_DIR))
        )
        self.similarity_threshold = float(
            os.environ.get("SIMILARITY_THRESHOLD", "0.35")
        )
        self.form_similarity_threshold = float(
            os.environ.get("FORM_SIMILARITY_THRESHOLD", "0.38")
        )

        self.llm_base_url = os.environ.get("LLM_BASE_URL", "").strip()
        self.llm_api_key = os.environ.get("LLM_API_KEY", "EMPTY").strip()
        self.llm_model = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()

        self._encoder = encoder
        self.chunk_embeddings: np.ndarray | None = None
        self.form_embeddings: np.ndarray | None = None
        self.retrieval_error: str | None = None

        self.reload_index()

    @property
    def is_ready(self) -> bool:
        has_chunks = (len(self.chunks) == 0) or (self.chunk_embeddings is not None)
        has_forms = (len(self.forms) == 0) or (self.form_embeddings is not None)
        return self.retrieval_error is None and has_chunks and has_forms

    def _get_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài đặt thư viện `sentence-transformers` để chạy dense retrieval. "
                "Vui lòng cài đặt các gói trong requirements.txt."
            ) from exc

        try:
            self._encoder = SentenceTransformer(self.embedding_model)
        except Exception as exc:
            raise RuntimeError(
                f"Không thể nạp mô hình embedding '{self.embedding_model}': {exc}"
            ) from exc
        return self._encoder

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype="float32")
        encoder = self._get_encoder()
        vecs = encoder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vecs, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def _load_data_files(self) -> None:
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

    def reload_index(
        self,
        rebuild_chunks: bool = False,
        rebuild_forms: bool = False,
    ) -> dict[str, int]:
        """Load JSONL artifacts and load/build dense embeddings in vector_store/."""
        self._load_data_files()
        self.retrieval_error = None

        chunk_texts = [format_chunk_text(c) for c in self.chunks]
        form_texts = [format_form_text(f) for f in self.forms]
        chunk_ids = [c["chunk_id"] for c in self.chunks]
        form_ids = [f["id"] for f in self.forms]
        chunks_hash = _hash_texts(chunk_texts)
        forms_hash = _hash_texts(form_texts)

        meta_path = self.vector_store_dir / "metadata.json"
        chunks_vec_path = self.vector_store_dir / "chunks_embeddings.npy"
        forms_vec_path = self.vector_store_dir / "forms_embeddings.npy"

        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        same_model = meta.get("embedding_model") == self.embedding_model

        chunks_cache_valid = (
            not rebuild_chunks
            and same_model
            and chunks_vec_path.exists()
            and (
                meta.get("chunks_hash") == chunks_hash
                or meta.get("chunk_ids") == chunk_ids
            )
        )
        forms_cache_valid = (
            not rebuild_forms
            and same_model
            and forms_vec_path.exists()
            and (
                meta.get("forms_hash") == forms_hash
                or meta.get("form_ids") == form_ids
            )
        )

        # Load cached chunk embeddings if valid
        if not self.chunks:
            self.chunk_embeddings = np.zeros((0, 0), dtype="float32")
        elif chunks_cache_valid:
            arr = np.load(chunks_vec_path)
            if arr.shape[0] == len(self.chunks):
                self.chunk_embeddings = np.asarray(arr, dtype="float32")
            else:
                chunks_cache_valid = False

        # Load cached form embeddings if valid
        if not self.forms:
            self.form_embeddings = np.zeros((0, 0), dtype="float32")
        elif forms_cache_valid:
            arr = np.load(forms_vec_path)
            if arr.shape[0] == len(self.forms):
                self.form_embeddings = np.asarray(arr, dtype="float32")
            else:
                forms_cache_valid = False

        need_encode_chunks = bool(self.chunks) and not chunks_cache_valid
        need_encode_forms = bool(self.forms) and not forms_cache_valid

        if need_encode_chunks or need_encode_forms:
            try:
                self.vector_store_dir.mkdir(parents=True, exist_ok=True)
                if need_encode_chunks:
                    self.chunk_embeddings = self._encode_texts(chunk_texts)
                    np.save(chunks_vec_path, self.chunk_embeddings)
                if need_encode_forms:
                    self.form_embeddings = self._encode_texts(form_texts)
                    np.save(forms_vec_path, self.form_embeddings)

                meta_out = {
                    "embedding_model": self.embedding_model,
                    "chunk_ids": chunk_ids,
                    "form_ids": form_ids,
                    "chunks_hash": chunks_hash,
                    "forms_hash": forms_hash,
                    "total_chunks": len(self.chunks),
                    "total_forms": len(self.forms),
                }
                meta_path.write_text(
                    json.dumps(meta_out, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                self.retrieval_error = str(exc)

        return {
            "total_docs": len(self.manifest),
            "total_chunks": len(self.chunks),
            "total_forms": len(self.forms),
        }

    def _encode_query(self, query: str) -> np.ndarray:
        vecs = self._encode_texts([query])
        return vecs[0]

    def search_chunks(
        self,
        query: str,
        mang: str | None = None,
        top_k: int = 3,
        query_vec: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        if not self.chunks or self.chunk_embeddings is None or self.chunk_embeddings.size == 0:
            return []

        q_vec = query_vec if query_vec is not None else self._encode_query(query)
        scores = self.chunk_embeddings @ q_vec

        candidates: list[tuple[float, dict[str, Any]]] = []
        for idx, base_score in enumerate(scores):
            c = self.chunks[idx]
            if mang and mang not in ("all", "bieu_mau") and c.get("mang") != mang:
                continue
            eff = c.get("hieu_luc", "con_hieu_luc")
            weight = 1.05 if eff == "con_hieu_luc" else 0.90
            score = float(base_score) * weight
            if score > 0:
                candidates.append((score, c))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [{**c, "score": round(score, 4)} for score, c in candidates[:top_k]]

    def search_forms(
        self,
        query: str,
        top_k: int = 3,
        query_vec: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        if not self.forms or self.form_embeddings is None or self.form_embeddings.size == 0:
            return []

        q_vec = query_vec if query_vec is not None else self._encode_query(query)
        scores = self.form_embeddings @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        out = []
        for i in top_idx:
            s = float(scores[i])
            if s > 0:
                out.append({**self.forms[i], "score": round(s, 4)})
        return out

    def _call_llm(
        self,
        question: str,
        contexts: list[dict[str, Any]],
        forms: list[dict[str, Any]],
    ) -> str | None:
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
        elif forms and (
            FORM_INTENT_RE.search(question)
            or (forms[0]["score"] >= (contexts[0]["score"] if contexts else 0))
        ):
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
                extra_refs = ", ".join(
                    f"[{c['doc_id']}] (tr.{c['page_start']})" for c in contexts[1:]
                )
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
                "llm_used": False,
            }

        if not self.is_ready:
            raise RuntimeError(
                self.retrieval_error
                or "Hệ thống dense retrieval chưa sẵn sàng. Vui lòng kiểm tra vector_store hoặc model embedding."
            )

        is_autofill = bool(AUTOFILL_PATTERNS.search(q))
        q_vec = self._encode_query(q)

        chunks = (
            []
            if mang == "bieu_mau"
            else self.search_chunks(q, mang=mang, top_k=top_k, query_vec=q_vec)
        )
        forms = self.search_forms(q, top_k=2, query_vec=q_vec)

        top_chunk_score = chunks[0]["score"] if chunks else 0.0
        top_form_score = forms[0]["score"] if forms else 0.0
        best_score = max(top_chunk_score, top_form_score)

        # Out-of-scope / insufficient evidence guard based on dense similarity threshold
        if best_score < self.similarity_threshold and not is_autofill:
            return {
                "answer": REFUSAL_MSG,
                "refused": True,
                "citations": [],
                "forms": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "mode": "refusal_guard",
                "llm_used": False,
            }

        kept_forms = (
            forms
            if (
                is_autofill
                or mang == "bieu_mau"
                or FORM_INTENT_RE.search(q)
                or top_form_score >= self.form_similarity_threshold
            )
            else []
        )

        llm_ans = None
        if not is_autofill:
            llm_ans = self._call_llm(q, chunks, kept_forms)

        if llm_ans:
            ans = llm_ans
            mode = f"llm:{self.llm_model}"
            llm_used = True
        else:
            ans = self._grounded_fallback_answer(
                q, chunks, kept_forms, is_autofill=is_autofill
            )
            mode = "extractive_fallback"
            llm_used = False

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
            "llm_used": llm_used,
        }
