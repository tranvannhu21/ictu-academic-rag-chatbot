"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, ExternalLink, Search } from "lucide-react";
import type { FormItem } from "@/types/rag";

export default function FormsView({
  onFormsLoaded,
}: {
  onFormsLoaded?: (forms: FormItem[]) => void;
}) {
  const [query, setQuery] = useState("");
  const [nhom, setNhom] = useState("all");
  const [items, setItems] = useState<FormItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    fetch(`/api/forms?q=${encodeURIComponent(query)}&nhom=${encodeURIComponent(nhom)}`)
      .then(async (r) => {
        if (!r.ok) {
          throw new Error(`Không tải được danh mục biểu mẫu (HTTP ${r.status}).`);
        }
        return r.json();
      })
      .then((data) => {
        if (!active) return;
        const list = data.items || [];
        setItems(list);
        if (query === "" && nhom === "all" && onFormsLoaded) {
          onFormsLoaded(list);
        }
      })
      .catch((err) => {
        if (active) {
          setItems([]);
          setError(
            err instanceof Error
              ? err.message
              : "Lỗi kết nối máy chủ khi tải danh mục biểu mẫu."
          );
        }
      })
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [query, nhom, onFormsLoaded]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            Danh mục Biểu mẫu Sinh viên ICTU ({items.length})
          </h2>
          <p className="text-sm text-slate-600">
            Tra cứu mục đích, đơn vị tiếp nhận và tải trực tiếp từ cổng thông tin chính thức (không tự điền đơn).
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm theo mã BM, tên đơn..."
              className="rounded-xl border border-slate-200 bg-white py-2 pl-9 pr-3 text-sm outline-none focus:border-blue-500"
            />
          </div>
          <select
            value={nhom}
            onChange={(e) => setNhom(e.target.value)}
            className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none focus:border-blue-500"
          >
            <option value="all">Tất cả nhóm</option>
            <option value="hoc_vu">Học vụ</option>
            <option value="hssv">Công tác sinh viên (HSSV)</option>
            <option value="hoc_phi">Học phí</option>
          </select>
        </div>
      </div>

      {loading ? (
        <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Đang tải danh mục biểu mẫu...
        </div>
      ) : error ? (
        <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {error}
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Không tìm thấy biểu mẫu phù hợp với bộ lọc hiện tại.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {items.map((f) => (
            <div
              key={f.id}
              className="flex flex-col justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs"
            >
              <div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-xs font-bold text-blue-800">
                    {f.id}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                      f.http_status === 200
                        ? "bg-emerald-50 text-emerald-700"
                        : "bg-amber-50 text-amber-700"
                    }`}
                  >
                    {f.http_status === 200 && <CheckCircle2 className="h-3 w-3" />}
                    {f.http_status === 200 ? "HTTP 200 • Link sống" : "Chưa xác minh"}
                  </span>
                </div>
                <h3 className="mt-2 text-sm font-bold text-slate-900">{f.ten_bieu_mau}</h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">{f.mo_ta_muc_dich}</p>
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs">
                <span className="text-slate-500">Nộp: {f.don_vi_tiep_nhan}</span>
                {f.url_tai ? (
                  <a
                    href={f.url_tai}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-blue-700 px-3 py-1.5 font-semibold text-white hover:bg-blue-800"
                  >
                    Tải về
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                ) : (
                  <span className="text-slate-400">Chưa có link</span>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
