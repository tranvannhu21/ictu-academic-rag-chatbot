"""
Stage 3.2 - Standardized RAG evaluation metrics for ICTU Academic Chatbot.

Computes thesis metrics across test_set.json:
  1. Recall@3 (strict chunk-level `recall_at_3_chunk` AND doc-level `recall_at_3_doc`)
  2. MRR (strict chunk-level `mrr_chunk` AND doc-level `mrr_doc`)
  3. citation_accuracy (correct DOC-xx citation or proper refusal on ngoai_pham_vi)
  4. form_accuracy (exact BM-xx match on tim_bieu_mau)
  5. live_link_rate (ratio of live HTTP 200 URLs among all URLs returned in answers)
     and form_with_live_link_rate (ratio of tim_bieu_mau answers containing >=1 live URL)
  6. lexical_adherence_auto (automatic token-overlap reference; official 3-level
     context adherence is graded manually via export_manual_grading_sheet)
  7. avg_latency_sec (mean end-to-end response time)
"""

from __future__ import annotations

import csv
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
    "chưa đủ căn cứ",
)


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(cue in low for cue in REFUSAL_CUES)


def extract_doc_citations(answer: str) -> set[str]:
    return set(re.findall(r"\bDOC-\d{2,3}\b", answer.upper()))


def extract_bm_ids(answer: str) -> set[str]:
    return set(re.findall(r"\bBM-\d{2}\b", answer.upper()))


def extract_urls(answer: str) -> list[str]:
    return [u.rstrip(".,;:") for u in re.findall(r"https?://[^\s\)\]>\"']+", answer)]


def token_adherence(answer: str, context: str) -> float:
    """Measure lexical grounding ratio of answer content words inside retrieved context."""
    ans_tokens = [w for w in re.findall(r"[0-9a-zà-ỹ]{3,}", answer.lower())]
    if not ans_tokens:
        return 0.0
    ctx_tokens = set(re.findall(r"[0-9a-zà-ỹ]{3,}", context.lower()))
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

    recall3_chunk_hits: list[float] = []
    recall3_doc_hits: list[float] = []
    mrr_chunk_scores: list[float] = []
    mrr_doc_scores: list[float] = []
    citation_hits: list[float] = []
    form_hits: list[float] = []
    form_live_link_hits: list[float] = []
    total_returned_urls = 0
    total_live_returned_urls = 0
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

        urls_in_ans = extract_urls(ans)
        if urls_in_ans:
            total_returned_urls += len(urls_in_ans)
            if live_urls is not None:
                total_live_returned_urls += sum(1 for u in urls_in_ans if u in live_urls)
            else:
                total_live_returned_urls += len(urls_in_ans)

        if group == "tra_cuu_quy_dinh":
            target_cid = item.get("chunk_id_chuan")
            target_doc = item.get("nguon_tai_lieu")

            top3_cids = ret_ids[:3]
            top3_docs = ret_docs[:3]
            chunk_hit = bool(target_cid and target_cid in top3_cids)
            doc_hit = chunk_hit or bool(target_doc and target_doc in top3_docs)
            recall3_chunk_hits.append(1.0 if chunk_hit else 0.0)
            recall3_doc_hits.append(1.0 if doc_hit else 0.0)

            rr_chunk = 0.0
            for rank, cid in enumerate(ret_ids, start=1):
                if target_cid and cid == target_cid:
                    rr_chunk = 1.0 / rank
                    break
            mrr_chunk_scores.append(rr_chunk)

            rr_doc = 0.0
            for rank, (cid, did) in enumerate(zip(ret_ids, ret_docs), start=1):
                if (target_cid and cid == target_cid) or (target_doc and did == target_doc):
                    rr_doc = 1.0 / rank
                    break
            mrr_doc_scores.append(rr_doc)

            cites = extract_doc_citations(ans)
            citation_hits.append(1.0 if target_doc in cites else 0.0)
            adherence_scores.append(token_adherence(ans, ctx))

        elif group == "tim_bieu_mau":
            target_bm = item.get("bieu_mau_chuan_id")
            top3 = ret_ids[:3]
            hit = bool(target_bm and target_bm in top3)
            recall3_chunk_hits.append(1.0 if hit else 0.0)
            recall3_doc_hits.append(1.0 if hit else 0.0)

            rr = 0.0
            for rank, rid in enumerate(ret_ids, start=1):
                if target_bm and rid == target_bm:
                    rr = 1.0 / rank
                    break
            mrr_chunk_scores.append(rr)
            mrr_doc_scores.append(rr)

            pred_bms = extract_bm_ids(ans)
            form_ok = (target_bm in pred_bms) or (ret_ids[:1] == [target_bm])
            form_hits.append(1.0 if form_ok else 0.0)
            citation_hits.append(1.0 if form_ok else 0.0)

            if urls_in_ans and live_urls is not None:
                form_live_link_hits.append(1.0 if any(u in live_urls for u in urls_in_ans) else 0.0)
            elif urls_in_ans:
                form_live_link_hits.append(1.0)
            else:
                form_live_link_hits.append(0.0)

            adherence_scores.append(token_adherence(ans, ctx))

        elif group == "ngoai_pham_vi":
            refused = is_refusal(ans)
            citation_hits.append(1.0 if refused else 0.0)
            adherence_scores.append(1.0 if refused else 0.0)

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    live_link_rate = (
        round(total_live_returned_urls / total_returned_urls, 4)
        if total_returned_urls > 0
        else 0.0
    )

    return {
        "n_evaluated": len(latencies),
        "recall_at_3": avg(recall3_chunk_hits),
        "recall_at_3_chunk": avg(recall3_chunk_hits),
        "recall_at_3_doc": avg(recall3_doc_hits),
        "mrr": avg(mrr_chunk_scores),
        "mrr_chunk": avg(mrr_chunk_scores),
        "mrr_doc": avg(mrr_doc_scores),
        "citation_accuracy": avg(citation_hits),
        "form_accuracy": avg(form_hits),
        "live_link_rate": live_link_rate,
        "form_with_live_link_rate": avg(form_live_link_hits),
        "returned_urls_total": total_returned_urls,
        "context_adherence": avg(adherence_scores),
        "avg_latency_sec": avg(latencies),
    }


def export_manual_grading_sheet(
    test_set: list[dict[str, Any]],
    predictions_by_config: dict[str, list[dict[str, Any]]],
    out_dir: str | Path = "results",
) -> dict[str, str]:
    """
    Export all model answers & retrieved contexts across configurations to CSV/JSON
    for manual 3-level context adherence grading:
      2 = Đúng và bám nguồn
      1 = Đúng một phần
      0 = Không có căn cứ / Sai
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = out_path / "manual_grading_sheet.csv"
    json_path = out_path / "predictions_by_config.json"

    test_by_id = {item["id"]: item for item in test_set}
    fieldnames = [
        "config",
        "id",
        "nhom_cau_hoi",
        "cau_hoi",
        "nguon_tai_lieu_chuan",
        "chunk_id_chuan",
        "bieu_mau_chuan_id",
        "doan_nguon_chuan",
        "retrieved_ids",
        "context_text",
        "answer",
        "human_score_0_1_2",
        "notes",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for cfg_name, preds in predictions_by_config.items():
            for p in preds:
                item = test_by_id.get(p["id"], {})
                writer.writerow(
                    {
                        "config": cfg_name,
                        "id": p["id"],
                        "nhom_cau_hoi": item.get("nhom_cau_hoi", ""),
                        "cau_hoi": item.get("cau_hoi", ""),
                        "nguon_tai_lieu_chuan": item.get("nguon_tai_lieu", ""),
                        "chunk_id_chuan": item.get("chunk_id_chuan", ""),
                        "bieu_mau_chuan_id": item.get("bieu_mau_chuan_id", ""),
                        "doan_nguon_chuan": item.get("doan_nguon_chuan", ""),
                        "retrieved_ids": "|".join(p.get("retrieved_ids", [])),
                        "context_text": p.get("context_text", ""),
                        "answer": p.get("answer", ""),
                        "human_score_0_1_2": "",
                        "notes": "",
                    }
                )

    json_path.write_text(
        json.dumps(predictions_by_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"csv": str(csv_path), "json": str(json_path)}


def summarize_manual_grading(csv_path: str | Path) -> dict[str, Any]:
    """Summarize 3-level human grading scores (2 / 1 / 0) per configuration."""
    path = Path(csv_path)
    stats: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cfg = row["config"]
            raw = (row.get("human_score_0_1_2") or "").strip()
            if raw not in {"0", "1", "2"}:
                continue
            score = int(raw)
            bucket = stats.setdefault(
                cfg,
                {"n_graded": 0, "score_2": 0, "score_1": 0, "score_0": 0, "sum": 0},
            )
            bucket["n_graded"] += 1
            bucket[f"score_{score}"] += 1
            bucket["sum"] += score

    for cfg, bucket in stats.items():
        n = bucket["n_graded"]
        bucket["mean_score_0_to_2"] = round(bucket["sum"] / n, 4) if n else 0.0
        bucket["normalized_rate"] = round(bucket["sum"] / (2 * n), 4) if n else 0.0
        del bucket["sum"]
    return stats


if __name__ == "__main__":
    # Smoke test using ground-truth oracle predictions
    root = Path(__file__).resolve().parents[1]
    test_data = json.loads((root / "data" / "eval" / "test_set.json").read_text(encoding="utf-8"))
    bm_rows = [
        json.loads(l)
        for l in (root / "data" / "processed" / "bieu_mau_index.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    live = {r["url_tai"] for r in bm_rows if r.get("http_status") == 200}

    oracle_preds = []
    for item in test_data:
        if item["nhom_cau_hoi"] == "tra_cuu_quy_dinh":
            oracle_preds.append(
                {
                    "id": item["id"],
                    "retrieved_ids": [item["chunk_id_chuan"]],
                    "retrieved_doc_ids": [item["nguon_tai_lieu"]],
                    "context_text": item["doan_nguon_chuan"],
                    "answer": f"[{item['nguon_tai_lieu']}] {item['dap_an_tham_khao']}",
                    "latency_sec": 0.5,
                }
            )
        elif item["nhom_cau_hoi"] == "tim_bieu_mau":
            oracle_preds.append(
                {
                    "id": item["id"],
                    "retrieved_ids": [item["bieu_mau_chuan_id"]],
                    "retrieved_doc_ids": [item["bieu_mau_chuan_id"]],
                    "context_text": item["doan_nguon_chuan"],
                    "answer": item["dap_an_tham_khao"],
                    "latency_sec": 0.4,
                }
            )
        else:
            oracle_preds.append(
                {
                    "id": item["id"],
                    "retrieved_ids": [],
                    "retrieved_doc_ids": [],
                    "context_text": "",
                    "answer": item["dap_an_tham_khao"],
                    "latency_sec": 0.3,
                }
            )

    print(
        "Oracle smoke-test metrics:",
        json.dumps(evaluate_predictions(test_data, oracle_preds, live), indent=2),
    )
