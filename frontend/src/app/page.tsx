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
    <div className="min-h-screen bg-[#f4f7fb]">
      <header className="bg-[#0d2b5c] px-6 py-3.5 text-white shadow-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-600 px-3 py-2 text-sm font-bold tracking-wide text-white">
              ICTU
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight">
                Trợ lý Hỏi đáp Học vụ ICTU
              </h1>
              <p className="text-xs text-blue-200">
                assistant-ui + Next.js • Qwen2.5-7B-Instruct + BAAI/bge-m3
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {health && (
              <span className="rounded-full bg-emerald-500/20 px-3 py-1 text-xs font-semibold text-emerald-100">
                {health.total_docs} văn bản • {health.total_chunks} đoạn • {health.total_forms} biểu mẫu
              </span>
            )}
            <nav className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => setTab("chat")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  tab === "chat"
                    ? "bg-white text-[#0d2b5c]"
                    : "bg-white/10 text-blue-100 hover:bg-white/20"
                }`}
              >
                <MessageSquare className="h-3.5 w-3.5" />
                Hỏi đáp học vụ
              </button>
              <button
                type="button"
                onClick={() => setTab("forms")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  tab === "forms"
                    ? "bg-white text-[#0d2b5c]"
                    : "bg-white/10 text-blue-100 hover:bg-white/20"
                }`}
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                Danh mục biểu mẫu (33)
              </button>
              <button
                type="button"
                onClick={() => setTab("admin")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  tab === "admin"
                    ? "bg-white text-[#0d2b5c]"
                    : "bg-white/10 text-blue-100 hover:bg-white/20"
                }`}
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                Quản trị &amp; Thực nghiệm
              </button>
            </nav>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-5">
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
