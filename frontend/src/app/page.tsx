"use client";

import React, { useCallback, useEffect, useState } from "react";
import { FileSpreadsheet, MessageSquare, ShieldCheck } from "lucide-react";
import ChatView from "@/components/ChatView";
import FormsView from "@/components/FormsView";
import AdminView from "@/components/AdminView";
import type { FormItem, HealthResponse } from "@/types/rag";

type TabId = "chat" | "forms" | "admin";

export default function HomePage() {
  const [tab, setTab] = useState<TabId>("chat");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [forms, setForms] = useState<FormItem[]>([]);

  const refreshHealth = useCallback(() => {
    fetch("/api/health")
      .then((r) => {
        if (!r.ok) throw new Error("Health check failed");
        return r.json();
      })
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white px-4 py-3 sm:px-6">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-700 px-3 py-2 text-sm font-bold tracking-wide text-white">
              ICTU
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight text-slate-900">
                Trợ lý Hỏi đáp Học vụ ICTU
              </h1>
              <p className="text-xs text-slate-500">
                Trường ĐH CNTT&amp;TT Thái Nguyên
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {health && (
              <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
                {health.total_docs} văn bản • {health.total_forms} biểu mẫu
              </span>
            )}
            <nav aria-label="Điều hướng chính" className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => setTab("chat")}
                aria-current={tab === "chat" ? "page" : undefined}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  tab === "chat"
                    ? "bg-blue-700 text-white"
                    : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                }`}
              >
                <MessageSquare className="h-3.5 w-3.5" />
                Hỏi đáp học vụ
              </button>
              <button
                type="button"
                onClick={() => setTab("forms")}
                aria-current={tab === "forms" ? "page" : undefined}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  tab === "forms"
                    ? "bg-blue-700 text-white"
                    : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                }`}
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                Biểu mẫu ({health?.total_forms ?? 33})
              </button>
              <button
                type="button"
                onClick={() => setTab("admin")}
                aria-current={tab === "admin" ? "page" : undefined}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  tab === "admin"
                    ? "bg-blue-700 text-white"
                    : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                }`}
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                Quản trị
              </button>
            </nav>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-5 sm:px-6">
        <div className={tab === "chat" ? "block" : "hidden"}>
          <ChatView />
        </div>
        <div className={tab === "forms" ? "block" : "hidden"}>
          <FormsView onFormsLoaded={setForms} />
        </div>
        <div className={tab === "admin" ? "block" : "hidden"}>
          <AdminView forms={forms} onDataChanged={refreshHealth} />
        </div>
      </main>
    </div>
  );
}
