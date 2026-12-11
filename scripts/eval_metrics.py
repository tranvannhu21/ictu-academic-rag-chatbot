"""
Stage 3.2 - Standardized RAG evaluation metrics for ICTU Academic Chatbot.

Computes the 7 thesis metrics across test_set.json:
  1. Recall@3
  2. MRR (Mean Reciprocal Rank)
  3. citation_accuracy (correct DOC-xx citation or proper refusal on ngoai_pham_vi)
  4. form_accuracy (exact BM-xx match on tim_bieu_mau)
  5. live_link_rate (HTTP 200 / verified status of returned form URLs)
  6. context_adherence (token overlap groundedness + refusal accuracy)
  7. avg_latency_sec (mean end-to-end response time)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REFUSAL_CUES = (
    "xin lỗi",
    "không có thông tin",
    "ngoài phạm vi",
    "không thuộc phạm vi",
    "không tìm thấy căn cứ",
    "không có dữ liệu",
    "chưa có thông tin",
    "không thể trả lời",
)


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(cue in low for cue in REFUSAL_CUES)


def extract_doc_citations(answer: str) -> set[str]:
    return set(re.findall(r"\bDOC-\d{2,3}\b", answer.upper()))


def extract_bm_ids(answer: str) -> set[str]:
    return set(re.findall(r"\bBM-\d{2}\b", answer.upper()))


def extract_urls(answer: str) -> list[str]:
    return re.findall(r"https?://[^\s\)\]>\"']+", answer)


def token_adherence(answer: str, context: str) -> float:
    """Measure lexical grounding ratio of answer content words inside retrieved context."""
    ans_tokens = [w for w in re.findall(r"[0-9a-zà-ỹ]{3,}", answer.lower())]
    if not ans_tokens:
        return 0.0
    ctx_tokens = set(re.findall(r"[0-9a-zà-ỹ]{3,}", context.lower()))
    # Ignore boilerplate citation tokens
    ctx_tokens.update({"doc", "theo", "quy", "định", "trường", "sinh", "viên"})
    hits = sum(1 for t in ans_tokens if t in ctx_tokens)
    return hits / len(ans_tokens)


def evaluate_predictions(
    test_set: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    live_urls: set[str] | None = None,
) -> dict[str, Any]:
    """
    Evaluate model predictions against test_set.json.

    Each prediction item should contain:
      - id: str (matching test_set item id)
      - retrieved_ids: list[str] (top-k chunk_ids or BM-xx ids in rank order)
      - retrieved_doc_ids: list[str] (doc_ids or BM-xx ids corresponding to retrieved_ids)
      - context_text: str (concatenated retrieved passages)
      - answer: str (LLM generated response)
      - latency_sec: float
    """
    pred_by_id = {p["id"]: p for p in predictions}

    recall3_hits: list[float] = []
    mrr_scores: list[float] = []
    citation_hits: list[float] = []
    form_hits: list[float] = []
    link_checks: list[float] = []
    adherence_scores: list[float] = []
    latencies: list[float] = []

    for item in test_set:
        tid = item["id"]
        pred = pred_by_id.get(tid)
        if not pred:
            continue

        group = item["nhom_cau_hoi"]
        ans = pred.get("answer", "")
        ret_ids = pred.get("retrieved_ids", [])
        ret_docs = pred.get("retrieved_doc_ids", [])
        ctx = pred.get("context_text", "")
        latencies.append(float(pred.get("latency_sec", 0.0)))

        if group == "tra_cuu_quy_dinh":
            target_cid = item.get("chunk_id_chuan")
            target_doc = item.get("nguon_tai_lieu")

            # Retrieval: hit if exact chunk_id OR target_doc appears in top-3
            top3_cids = ret_ids[:3]
            top3_docs = ret_docs[:3]
            hit = (target_cid in top3_cids) or (target_doc in top3_docs)
            recall3_hits.append(1.0 if hit else 0.0)

            rr = 0.0
            for rank, (cid, did) in enumerate(zip(ret_ids, ret_docs), start=1):
                if cid == target_cid or did == target_doc:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            cites = extract_doc_citations(ans)
            citation_hits.append(1.0 if target_doc in cites else 0.0)
            adherence_scores.append(token_adherence(ans, ctx))

        elif group == "tim_bieu_mau":
            target_bm = item.get("bieu_mau_chuan_id")
            top3 = ret_ids[:3]
            hit = target_bm in top3
            recall3_hits.append(1.0 if hit else 0.0)

            rr = 0.0
            for rank, rid in enumerate(ret_ids, start=1):
                if rid == target_bm:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            pred_bms = extract_bm_ids(ans)
            form_ok = (target_bm in pred_bms) or (ret_ids[:1] == [target_bm])
            form_hits.append(1.0 if form_ok else 0.0)
            citation_hits.append(1.0 if form_ok else 0.0)

            urls = extract_urls(ans)
            if urls and live_urls is not None:
                link_checks.append(1.0 if any(u in live_urls for u in urls) else 0.0)
            elif urls:
                link_checks.append(1.0)
            else:
                link_checks.append(0.0)

            adherence_scores.append(token_adherence(ans, ctx))

        elif group == "ngoai_pham_vi":
            refused = is_refusal(ans)
            citation_hits.append(1.0 if refused else 0.0)
            adherence_scores.append(1.0 if refused else 0.0)

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "n_evaluated": len(latencies),
        "recall_at_3": avg(recall3_hits),
        "mrr": avg(mrr_scores),
        "citation_accuracy": avg(citation_hits),
        "form_accuracy": avg(form_hits),
        "live_link_rate": avg(link_checks),
        "context_adherence": avg(adherence_scores),
        "avg_latency_sec": avg(latencies),
    }


if __name__ == "__main__":
    # Smoke test using ground-truth oracle predictions
    test_data = json.loads((Path(__file__).resolve().parents[1] / "data" / "eval" / "test_set.json").read_text(encoding="utf-8"))
    bm_rows = [json.loads(l) for l in (Path(__file__).resolve().parents[1] / "data" / "processed" / "bieu_mau_index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    live = {r["url_tai"] for r in bm_rows if r.get("http_status") == 200}

    oracle_preds = []
    for item in test_data:
        if item["nhom_cau_hoi"] == "tra_cuu_quy_dinh":
            oracle_preds.append({
                "id": item["id"],
                "retrieved_ids": [item["chunk_id_chuan"]],
                "retrieved_doc_ids": [item["nguon_tai_lieu"]],
                "context_text": item["doan_nguon_chuan"],
                "answer": f"[{item['nguon_tai_lieu']}] {item['dap_an_tham_khao']}",
                "latency_sec": 0.5,
            })
        elif item["nhom_cau_hoi"] == "tim_bieu_mau":
            oracle_preds.append({
                "id": item["id"],
                "retrieved_ids": [item["bieu_mau_chuan_id"]],
                "retrieved_doc_ids": [item["bieu_mau_chuan_id"]],
                "context_text": item["doan_nguon_chuan"],
                "answer": item["dap_an_tham_khao"],
                "latency_sec": 0.4,
            })
        else:
            oracle_preds.append({
                "id": item["id"],
                "retrieved_ids": [],
                "retrieved_doc_ids": [],
                "context_text": "",
                "answer": item["dap_an_tham_khao"],
                "latency_sec": 0.3,
            })

    print("Oracle smoke-test metrics:", json.dumps(evaluate_predictions(test_data, oracle_preds, live), indent=2))
