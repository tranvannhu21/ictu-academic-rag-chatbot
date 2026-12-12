"use client";

import React, { useEffect, useState } from "react";
import { Lock, RefreshCw, UploadCloud } from "lucide-react";
import type { ExperimentRow, FormItem } from "@/types/rag";

export default function AdminView({
  forms,
  onDataChanged,
}: {
  forms: FormItem[];
  onDataChanged: () => void;
}) {
  const [experiments, setExperiments] = useState<ExperimentRow[]>([]);
  const [expLoading, setExpLoading] = useState(true);
  const [expError, setExpError] = useState("");
  const [tokenInput, setTokenInput] = useState("");
  const [adminToken, setAdminToken] = useState("");
  const [authMsg, setAuthMsg] = useState("Chưa xác thực");
  const [verifying, setVerifying] = useState(false);

  const [checkMsg, setCheckMsg] = useState("");
  const [checkingLinks, setCheckingLinks] = useState(false);
  const [editBmId, setEditBmId] = useState("BM-01");
  const [editUrl, setEditUrl] = useState("");
  const [editMsg, setEditMsg] = useState("");
  const [updatingUrl, setUpdatingUrl] = useState(false);

  const [uploadMang, setUploadMang] = useState("quy_che");
  const [uploadHieuLuc, setUploadHieuLuc] = useState("con_hieu_luc");
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadUrl, setUploadUrl] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadMsg, setUploadMsg] = useState("");
  const [uploadingDoc, setUploadingDoc] = useState(false);

  useEffect(() => {
    if (!adminToken) {
      setExperiments([]);
      return;
    }
    let active = true;
    setExpLoading(true);
    setExpError("");
    fetch("/api/experiments")
      .then(async (r) => {
        if (!r.ok) {
          throw new Error(`Không tải được dữ liệu thực nghiệm (HTTP ${r.status}).`);
        }
        return r.json();
      })
      .then((d) => {
        if (active) setExperiments(d.items || []);
      })
      .catch((err) => {
        if (active) {
          setExpError(
            err instanceof Error
              ? err.message
              : "Không thể kết nối máy chủ để tải kết quả thực nghiệm."
          );
        }
      })
      .finally(() => {
        if (active) setExpLoading(false);
      });
    return () => {
      active = false;
    };
  }, [adminToken]);

  useEffect(() => {
    if (forms.length > 0 && !forms.some((f) => f.id === editBmId)) {
      setEditBmId(forms[0].id);
    }
  }, [forms, editBmId]);

  const handleUnlock = async () => {
    const trimmed = tokenInput.trim();
    if (!trimmed) {
      setAuthMsg("Vui lòng nhập mã xác thực quản trị.");
      return;
    }
    setVerifying(true);
    setAuthMsg("Đang xác thực...");
    try {
      const res = await fetch("/api/admin/verify", {
        method: "POST",
        headers: { "X-Admin-Token": trimmed },
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setAdminToken(trimmed);
        setAuthMsg("Đã mở khóa quản trị");
      } else {
        setAdminToken("");
        setAuthMsg(data.detail || `Xác thực thất bại (HTTP ${res.status}).`);
      }
    } catch {
      setAdminToken("");
      setAuthMsg("Lỗi kết nối máy chủ khi xác thực quản trị.");
    } finally {
      setVerifying(false);
    }
  };

  const handleCheckLinks = async () => {
    setCheckingLinks(true);
    setCheckMsg("Đang kiểm tra HTTP status toàn bộ 33 link...");
    try {
      const res = await fetch("/api/admin/forms/check-links", {
        method: "POST",
        headers: { "X-Admin-Token": adminToken },
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setCheckMsg(`Lỗi: ${data.detail || `Không kiểm tra được liên kết (HTTP ${res.status}).`}`);
        return;
      }
      setCheckMsg(`Hoàn tất: ${data.http_200}/${data.checked} link trả về HTTP 200.`);
      onDataChanged();
    } catch {
      setCheckMsg("Lỗi kết nối máy chủ khi kiểm tra liên kết.");
    } finally {
      setCheckingLinks(false);
    }
  };

  const handleUpdateUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    setUpdatingUrl(true);
    setEditMsg("Đang cập nhật & kiểm tra link...");
    try {
      const res = await fetch(`/api/admin/forms/${encodeURIComponent(editBmId)}`, {
        method: "PATCH",
        headers: {
          "Content-Type": "application/json",
          "X-Admin-Token": adminToken,
        },
        body: JSON.stringify({ url_tai: editUrl.trim() }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setEditMsg(`Đã cập nhật ${editBmId} (HTTP ${data.updated.http_status}).`);
        setEditUrl("");
        onDataChanged();
      } else {
        setEditMsg(`Lỗi: ${data.detail || `Không cập nhật được (HTTP ${res.status}).`}`);
      }
    } catch {
      setEditMsg("Lỗi kết nối máy chủ khi cập nhật URL.");
    } finally {
      setUpdatingUrl(false);
    }
  };

  const handleUploadDoc = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    setUploadingDoc(true);
    setUploadMsg("Đang kiểm tra SHA-256, trích xuất và chunking...");
    const fd = new FormData();
    fd.append("mang", uploadMang);
    fd.append("hieu_luc", uploadHieuLuc);
    fd.append("ten_tai_lieu", uploadTitle.trim());
    fd.append("url_nguon", uploadUrl.trim());
    fd.append("file", uploadFile);

    try {
      const res = await fetch("/api/admin/documents/upload", {
        method: "POST",
        headers: { "X-Admin-Token": adminToken },
        body: fd,
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setUploadMsg(
          `Đã thêm ${data.document.id} (+${data.added_chunks} chunks). Tổng kho: ${data.index_stats.total_docs} tài liệu.`
        );
        setUploadTitle("");
        setUploadUrl("");
        setUploadFile(null);
        onDataChanged();
      } else {
        setUploadMsg(`Từ chối: ${data.detail || `Lỗi tải lên (HTTP ${res.status}).`}`);
      }
    } catch {
      setUploadMsg("Lỗi kết nối máy chủ khi tải lên tài liệu.");
    } finally {
      setUploadingDoc(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex items-center gap-2">
          <Lock className="h-4 w-4 text-blue-700" />
          <h2 className="text-base font-bold text-slate-900">Xác thực Quản trị viên</h2>
        </div>
        <p className="mt-0.5 text-xs text-slate-600">
          Nhập mã xác thực quản trị (<code>X-Admin-Token</code> từ biến môi trường <code>ADMIN_TOKEN</code>) để xem bảng thực nghiệm, cập nhật link biểu mẫu hoặc tải lên PDF mới.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <input
            type="password"
            aria-label="Mã xác thực quản trị"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="Nhập mã xác thực quản trị..."
            className="rounded-xl border border-slate-200 px-3 py-2 text-sm"
          />
          <button
            type="button"
            disabled={verifying}
            onClick={handleUnlock}
            className="cursor-pointer rounded-xl bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {verifying ? "Đang xác thực..." : "Mở khóa Quản trị"}
          </button>
          <span
            className={`text-xs font-semibold ${
              adminToken ? "text-emerald-700" : "text-slate-500"
            }`}
          >
            {authMsg}
          </span>
        </div>
      </div>

      {adminToken && (
        <>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <h2 className="text-base font-bold text-slate-900">
              Kết quả Thực nghiệm 03 Cấu hình Embedding (120 câu test)
            </h2>
            <p className="mt-0.5 text-xs text-slate-600">
              LLM cố định: <code>Qwen2.5-7B-Instruct</code> • Đánh giá trên tập kiểm thử tách biệt hoàn toàn với tập train.
            </p>
            {expLoading ? (
              <p className="mt-3 text-xs text-slate-500">Đang tải kết quả thực nghiệm...</p>
            ) : expError ? (
              <p className="mt-3 rounded-lg bg-red-50 p-2.5 text-xs text-red-700">{expError}</p>
            ) : (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-700">
                      <th className="px-3 py-2">Cấu hình Embedding</th>
                      <th className="px-3 py-2">Recall@3</th>
                      <th className="px-3 py-2">MRR</th>
                      <th className="px-3 py-2">Citation Acc</th>
                      <th className="px-3 py-2">Form Acc</th>
                      <th className="px-3 py-2">Live Link</th>
                      <th className="px-3 py-2">Context Adh.</th>
                      <th className="px-3 py-2">Latency (s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {experiments.map((r) => (
                      <tr
                        key={r.config}
                        className={`border-b border-slate-100 ${
                          r.config === "bge-m3" ? "bg-blue-50/70 font-semibold text-blue-950" : ""
                        }`}
                      >
                        <td className="px-3 py-2">{r.config}</td>
                        <td className="px-3 py-2">{r.recall_at_3}</td>
                        <td className="px-3 py-2">{r.mrr}</td>
                        <td className="px-3 py-2">{r.citation_accuracy}</td>
                        <td className="px-3 py-2">{r.form_accuracy}</td>
                        <td className="px-3 py-2">{r.live_link_rate}</td>
                        <td className="px-3 py-2">{r.context_adherence}</td>
                        <td className="px-3 py-2">{r.avg_latency_sec}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Cập nhật URL &amp; Kiểm tra Link sống
                </h3>
                <p className="text-xs text-slate-500">
                  Đồng bộ trực tiếp vào <code>bieu_mau_catalog.json</code>.
                </p>
              </div>
              <button
                type="button"
                disabled={checkingLinks}
                onClick={handleCheckLinks}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-slate-100 px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-200 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${checkingLinks ? "animate-spin" : ""}`} />
                {checkingLinks ? "Đang kiểm tra..." : "Kiểm tra 33 link"}
              </button>
            </div>
            {checkMsg && (
              <div className="mt-2.5 rounded-lg bg-blue-50 p-2.5 text-xs text-blue-900">
                {checkMsg}
              </div>
            )}

            <form onSubmit={handleUpdateUrl} className="mt-3 space-y-2.5">
              <select
                value={editBmId}
                onChange={(e) => setEditBmId(e.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
              >
                {forms.map((f) => (
                  <option key={f.id} value={f.id}>
                    {f.id} - {f.ten_bieu_mau}
                  </option>
                ))}
              </select>
              <input
                type="url"
                value={editUrl}
                onChange={(e) => setEditUrl(e.target.value)}
                placeholder="URL tải chính thức mới (https://...)"
                required
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
              />
              <button
                type="submit"
                disabled={updatingUrl}
                className="cursor-pointer rounded-xl bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {updatingUrl ? "Đang cập nhật..." : "Cập nhật URL"}
              </button>
            </form>
            {editMsg && (
              <div className="mt-2.5 rounded-lg bg-blue-50 p-2.5 text-xs text-blue-900">
                {editMsg}
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex items-center gap-2">
              <UploadCloud className="h-4 w-4 text-blue-700" />
              <h3 className="text-sm font-bold text-slate-900">
                Tải lên Tài liệu PDF mới (Chống trùng SHA-256)
              </h3>
            </div>
            <form onSubmit={handleUploadDoc} className="mt-3 space-y-2.5">
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={uploadMang}
                  onChange={(e) => setUploadMang(e.target.value)}
                  className="rounded-xl border border-slate-200 px-3 py-2 text-sm"
                >
                  <option value="quy_che">Quy chế (quy_che)</option>
                  <option value="hoc_phi">Học phí (hoc_phi)</option>
                  <option value="hoc_bong">Học bổng (hoc_bong)</option>
                </select>
                <select
                  value={uploadHieuLuc}
                  onChange={(e) => setUploadHieuLuc(e.target.value)}
                  className="rounded-xl border border-slate-200 px-3 py-2 text-sm"
                >
                  <option value="con_hieu_luc">Còn hiệu lực</option>
                  <option value="het_hieu_luc">Hết hiệu lực</option>
                </select>
              </div>
              <input
                type="text"
                value={uploadTitle}
                onChange={(e) => setUploadTitle(e.target.value)}
                placeholder="Tên văn bản (VD: Quyết định 123/QĐ-ĐHCNTT&TT...)"
                required
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
              />
              <input
                type="url"
                value={uploadUrl}
                onChange={(e) => setUploadUrl(e.target.value)}
                placeholder="URL nguồn tham chiếu (không bắt buộc)"
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm"
              />
              <input
                type="file"
                accept=".pdf"
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                required
                className="w-full rounded-xl border border-slate-200 px-3 py-1.5 text-sm"
              />
              <button
                type="submit"
                disabled={uploadingDoc}
                className="cursor-pointer rounded-xl bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {uploadingDoc ? "Đang tải lên..." : "Tải lên & Cập nhật Index"}
              </button>
            </form>
            {uploadMsg && (
              <div className="mt-2.5 rounded-lg bg-blue-50 p-2.5 text-xs text-blue-900">
                {uploadMsg}
              </div>
            )}
          </div>
        </div>
        </>
      )}
    </div>
  );
}
