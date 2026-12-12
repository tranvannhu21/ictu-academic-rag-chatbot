"use client";

import React, { useEffect, useMemo, useState } from "react";
import { AlertTriangle, ExternalLink, Search } from "lucide-react";
import type { FormItem } from "@/types/rag";

const GROUP_ORDER = [
  { id: "hoc_vu", label: "Học vụ" },
  { id: "hssv", label: "Công tác sinh viên (HSSV)" },
  { id: "hoc_phi", label: "Học phí" },
] as const;

function getLinkWarning(f: FormItem): string | null {
  if (!f.url_tai) {
    return "Chưa có link tải";
  }
  if (f.http_status == null || f.http_status === 0) {
    return "Link chưa xác minh";
  }
  if (f.http_status !== 200) {
    return `Link hỏng (HTTP ${f.http_status})`;
  }
  return null;
}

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

  const grouped = useMemo(() => {
    const map = new Map<string, FormItem[]>();
    for (const item of items) {
      const key = item.nhom || "khac";
      const list = map.get(key) || [];
      list.push(item);
      map.set(key, list);
    }
    const ordered: { id: string; label: string; rows: FormItem[] }[] = [];
    for (const g of GROUP_ORDER) {
      const rows = map.get(g.id);
      if (rows && rows.length > 0) {
        ordered.push({ id: g.id, label: g.label, rows });
        map.delete(g.id);
      }
    }
    for (const [k, rows] of map.entries()) {
      ordered.push({ id: k, label: k, rows });
    }
    return ordered;
  }, [items]);

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            Danh mục Biểu mẫu Sinh viên ({items.length})
          </h2>
          <p className="text-sm text-slate-600">
            Tra cứu mục đích, đơn vị tiếp nhận và tải trực tiếp từ cổng thông tin chính thức.
          </p>
        </div>

        <div className="flex flex-col gap-2 sm:flex-row">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="search"
              aria-label="Tìm kiếm biểu mẫu"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm theo mã BM, tên đơn..."
              className="w-full rounded-xl border border-slate-200 bg-white py-2 pl-9 pr-3 text-sm sm:w-64"
            />
          </div>
          <select
            aria-label="Lọc theo nhóm biểu mẫu"
            value={nhom}
            onChange={(e) => setNhom(e.target.value)}
            className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm sm:w-auto"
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
        <div className="space-y-5">
          {grouped.map((group) => (
            <section
              key={group.id}
              aria-labelledby={`group-${group.id}`}
              className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs"
            >
              <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-4 py-2.5">
                <h3 id={`group-${group.id}`} className="text-sm font-bold text-slate-900">
                  {group.label}
                </h3>
                <span className="text-xs font-medium text-slate-500">
                  {group.rows.length} biểu mẫu
                </span>
              </div>

              <ul className="divide-y divide-slate-200">
                {group.rows.map((f) => {
                  const warning = getLinkWarning(f);
                  return (
                    <li
                      key={f.id}
                      className="flex flex-col gap-3 px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between"
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="rounded-md bg-blue-50 px-2 py-0.5 text-xs font-bold text-blue-800">
                            {f.id}
                          </span>
                          <span className="text-sm font-semibold text-slate-900">
                            {f.ten_bieu_mau}
                          </span>
                          {warning && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800">
                              <AlertTriangle className="h-3 w-3" />
                              {warning}
                            </span>
                          )}
                        </div>
                        <p className="text-xs leading-relaxed text-slate-600">
                          {f.mo_ta_muc_dich}
                        </p>
                        <p className="text-xs text-slate-500">
                          Đơn vị tiếp nhận: {f.don_vi_tiep_nhan}
                        </p>
                      </div>

                      <div className="shrink-0">
                        {f.url_tai ? (
                          <a
                            href={f.url_tai}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1.5 rounded-lg bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-blue-800"
                          >
                            Tải về
                            <ExternalLink className="h-3.5 w-3.5" />
                          </a>
                        ) : (
                          <span className="text-xs text-slate-400">Chưa có link</span>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            </section>
          ))}
        </div>
      )}
    </div>
  );
}
