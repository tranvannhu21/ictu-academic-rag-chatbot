"use client";

import React, { useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AssistantRuntimeProvider,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  makeAssistantToolUI,
  useAui,
  useLocalRuntime,
  type ChatModelAdapter,
} from "@assistant-ui/react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  FileText,
  Loader2,
  Send,
  Sparkles,
} from "lucide-react";
import type { ChatApiResponse, CitationItem, FormItem } from "@/types/rag";

interface RagSourcesArgs {
  refused: boolean;
  citations: CitationItem[];
  forms: FormItem[];
  llm_used: boolean;
  is_extractive: boolean;
}

function formatHieuLuc(hieuLuc: string): { label: string; active: boolean } {
  if (hieuLuc === "con_hieu_luc") {
    return { label: "Còn hiệu lực", active: true };
  }
  if (hieuLuc === "da_thay_the") {
    return { label: "Đã thay thế", active: false };
  }
  return { label: "Hết hiệu lực", active: false };
}

function getFormLinkWarning(form: FormItem): string | null {
  if (!form.url_tai) {
    return "Chưa có link tải";
  }
  if (form.http_status == null || form.http_status === 0) {
    return "Link chưa xác minh";
  }
  if (form.http_status !== 200) {
    return `Link có thể hỏng (HTTP ${form.http_status})`;
  }
  return null;
}

const RagSourcesToolUI = makeAssistantToolUI<RagSourcesArgs, { ok: boolean }>({
  toolName: "rag_sources",
  render: ({ args }) => {
    if (!args) return null;
    const { refused, citations, forms, llm_used, is_extractive } = args;
    const isExtractiveOnly = !refused && (!llm_used || is_extractive);

    return (
      <div className="mt-3 space-y-2.5">
        {isExtractiveOnly && (
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
            <strong>Chế độ trích đoạn văn bản:</strong> Chưa kết nối được mô hình Qwen2.5-7B-Instruct, hệ thống đang hiển thị trực tiếp các đoạn tài liệu liên quan tìm được.
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-semibold ${
              refused
                ? "bg-amber-100 text-amber-900"
                : "bg-blue-50 text-blue-800"
            }`}
          >
            {refused ? (
              <AlertTriangle className="h-3.5 w-3.5" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5" />
            )}
            {refused ? "Chưa đủ căn cứ / Từ chối" : "Có căn cứ tài liệu ICTU"}
          </span>
        </div>

        {forms && forms.length > 0 && (
          <div className="space-y-2">
            {forms.map((f) => {
              const linkWarning = getFormLinkWarning(f);
              return (
                <div
                  key={f.id}
                  className="rounded-xl border border-slate-200 border-l-4 border-l-blue-700 bg-white p-3 text-sm"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5 font-semibold text-slate-900">
                        <FileText className="h-4 w-4 shrink-0 text-blue-700" />
                        <span>
                          {f.id} — {f.ten_bieu_mau}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-slate-600">
                        Đơn vị tiếp nhận: {f.don_vi_tiep_nhan}
                      </p>
                      {linkWarning && (
                        <p className="mt-1 inline-flex items-center gap-1 rounded-md bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-800">
                          <AlertTriangle className="h-3 w-3" />
                          {linkWarning}
                        </p>
                      )}
                    </div>
                    {f.url_tai && (
                      <a
                        href={f.url_tai}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-blue-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-blue-800"
                      >
                        Tải biểu mẫu
                        <ExternalLink className="h-3.5 w-3.5" />
                      </a>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {citations && citations.length > 0 && (
          <div className="space-y-1.5">
            {citations.map((c) => {
              const eff = formatHieuLuc(c.hieu_luc);
              const pageLabel =
                c.page_end && c.page_end !== c.page_start
                  ? `Trang ${c.page_start}–${c.page_end}`
                  : `Trang ${c.page_start}`;
              return (
                <details
                  key={c.chunk_id}
                  className="group rounded-xl border border-slate-200 bg-white text-xs"
                >
                  <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 rounded-xl p-2.5 font-medium text-slate-800 hover:bg-slate-50">
                    <span className="flex min-w-0 flex-1 items-center gap-1.5">
                      <BookOpen className="h-3.5 w-3.5 shrink-0 text-blue-700" />
                      <span className="truncate font-semibold">{c.ten_tai_lieu}</span>
                    </span>
                    <span className="flex shrink-0 flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                          eff.active
                            ? "bg-blue-50 text-blue-800"
                            : "bg-amber-50 text-amber-800"
                        }`}
                      >
                        {eff.label}
                      </span>
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700">
                        {pageLabel}
                      </span>
                    </span>
                  </summary>
                  <p className="border-t border-slate-100 px-3 py-2.5 leading-relaxed text-slate-600">
                    {c.snippet}
                  </p>
                </details>
              );
            })}
          </div>
        )}
      </div>
    );
  },
});

const UserMessage = () => (
  <MessagePrimitive.Root className="flex justify-end">
    <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-blue-700 px-4 py-2.5 text-sm text-white shadow-xs">
      <MessagePrimitive.Parts />
    </div>
  </MessagePrimitive.Root>
);

const MarkdownText = ({ text }: { text: string }) => (
  <div className="space-y-2 break-words [&>blockquote]:border-l-4 [&>blockquote]:border-blue-300 [&>blockquote]:bg-blue-50/50 [&>blockquote]:px-3 [&>blockquote]:py-1.5 [&>blockquote]:text-slate-700 [&>ol]:list-decimal [&>ol]:pl-5 [&>p]:leading-relaxed [&>ul]:list-disc [&>ul]:pl-5 [&_a]:text-blue-700 [&_a]:underline [&_strong]:font-semibold [&_strong]:text-slate-900">
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        a: ({ href, children }) => (
          <a href={href} target="_blank" rel="noopener noreferrer">
            {children}
          </a>
        ),
      }}
    >
      {text}
    </ReactMarkdown>
  </div>
);

const AssistantMessage = () => (
  <MessagePrimitive.Root className="flex justify-start">
    <div className="max-w-[92%] rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-4 py-3 text-sm leading-relaxed text-slate-800 shadow-xs">
      <MessagePrimitive.Parts
        components={{
          Text: MarkdownText,
        }}
      />
    </div>
  </MessagePrimitive.Root>
);

const QUICK_PROMPTS = [
  {
    label: "Điều kiện HBKKHT kỳ cuối",
    q: "Điều kiện xét học bổng khuyến khích học tập ở học kỳ cuối là gì?",
  },
  {
    label: "Hỗ trợ chi phí học tập",
    q: "Sinh viên dân tộc thiểu số hộ nghèo được hỗ trợ chi phí học tập bao nhiêu?",
  },
  {
    label: "Xét tốt nghiệp 2026",
    q: "Kế hoạch xét tốt nghiệp năm 2026 có mấy đợt và chuẩn đầu ra thế nào?",
  },
  {
    label: "Tìm đơn bảo lưu (BM-05)",
    q: "Em muốn xin nghỉ học tạm thời bảo lưu thì tải đơn nào?",
  },
];

const MANG_FILTERS = [
  { id: "all", label: "Tất cả phạm vi" },
  { id: "hoc_phi", label: "Học phí" },
  { id: "hoc_bong", label: "Học bổng" },
  { id: "quy_che", label: "Quy chế đào tạo" },
  { id: "bieu_mau", label: "Biểu mẫu" },
];

function QuickPromptBar() {
  const aui = useAui();
  const handleAsk = (q: string) => {
    aui.thread().append({
      role: "user",
      content: [{ type: "text", text: q }],
    });
  };
  return (
    <div className="flex flex-wrap items-center justify-center gap-2">
      <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-500">
        <Sparkles className="h-3.5 w-3.5 text-blue-700" />
        Gợi ý:
      </span>
      {QUICK_PROMPTS.map((item) => (
        <button
          key={item.label}
          type="button"
          onClick={() => handleAsk(item.q)}
          className="cursor-pointer rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-700 hover:bg-blue-50 hover:text-blue-800"
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}

function ChatComposer({
  mang,
  onMangChange,
  centered = false,
}: {
  mang: string;
  onMangChange: (v: string) => void;
  centered?: boolean;
}) {
  return (
    <ComposerPrimitive.Root
      className={
        centered
          ? "w-full rounded-2xl border border-slate-200 bg-white p-3 shadow-sm"
          : "flex flex-col gap-2 border-t border-slate-200 bg-slate-50/80 p-3 sm:flex-row sm:items-center rounded-b-2xl"
      }
    >
      <div className={centered ? "flex flex-col gap-2 sm:flex-row sm:items-center" : "flex w-full flex-col gap-2 sm:flex-row sm:items-center"}>
        <select
          aria-label="Phạm vi tìm kiếm"
          value={mang}
          onChange={(e) => onMangChange(e.target.value)}
          className="w-full shrink-0 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-xs font-medium text-slate-700 sm:w-40"
        >
          {MANG_FILTERS.map((f) => (
            <option key={f.id} value={f.id}>
              {f.label}
            </option>
          ))}
        </select>

        <div className="flex flex-1 items-center gap-2">
          <ComposerPrimitive.Input
            aria-label="Nhập câu hỏi học vụ"
            placeholder="Nhập câu hỏi học vụ (VD: Điều kiện học bổng, đơn bảo lưu...)"
            className="min-w-0 flex-1 resize-none rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400"
          />
          <ComposerPrimitive.Send
            aria-label="Gửi câu hỏi"
            className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-xl bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            <span>Gửi</span>
          </ComposerPrimitive.Send>
        </div>
      </div>
    </ComposerPrimitive.Root>
  );
}

export default function ChatView() {
  const [mang, setMang] = useState<string>("all");
  const mangRef = useRef<string>("all");
  mangRef.current = mang;

  const adapter = useMemo<ChatModelAdapter>(
    () => ({
      async run({ messages }) {
        const lastUser = [...messages].reverse().find((m) => m.role === "user");
        const question =
          lastUser?.content
            .filter((p): p is { type: "text"; text: string } => p.type === "text")
            .map((p) => p.text)
            .join(" ")
            .trim() || "";

        try {
          const resp = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              question,
              mang: mangRef.current,
              top_k: 3,
            }),
          });
          const raw = await resp.json().catch(() => null);
          if (!resp.ok || !raw) {
            const detail =
              raw && typeof raw.detail === "string"
                ? raw.detail
                : `Máy chủ trả về lỗi (HTTP ${resp.status}).`;
            return {
              content: [
                {
                  type: "text",
                  text: `Xin lỗi, không thể xử lý câu hỏi lúc này: ${detail}`,
                },
              ],
            };
          }
          const data: ChatApiResponse = raw;

          return {
            content: [
              { type: "text", text: data.answer },
              {
                type: "tool-call",
                toolCallId: `rag-${Date.now()}`,
                toolName: "rag_sources",
                args: {
                  refused: data.refused,
                  citations: data.citations,
                  forms: data.forms,
                  llm_used: Boolean(data.llm_used),
                  is_extractive:
                    data.mode === "extractive_fallback" ||
                    data.mode === "grounded_extractive",
                },
                argsText: JSON.stringify({
                  refused: data.refused,
                  citations: data.citations,
                  forms: data.forms,
                  llm_used: Boolean(data.llm_used),
                  is_extractive:
                    data.mode === "extractive_fallback" ||
                    data.mode === "grounded_extractive",
                }),
                result: { ok: true },
              },
            ],
          };
        } catch {
          return {
            content: [
              {
                type: "text",
                text: "Xin lỗi, không thể kết nối đến máy chủ hỏi đáp. Vui lòng kiểm tra kết nối và thử lại.",
              },
            ],
          };
        }
      },
    }),
    []
  );

  const runtime = useLocalRuntime(adapter);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <RagSourcesToolUI />

      <ThreadPrimitive.Root className="flex min-h-[70vh] flex-col rounded-2xl border border-slate-200 bg-white shadow-xs">
        <ThreadPrimitive.If empty>
          <div className="flex flex-1 flex-col items-center justify-center px-4 py-10">
            <div className="w-full max-w-2xl space-y-5 text-center">
              <div className="space-y-2">
                <h2 className="text-xl font-bold text-slate-900 sm:text-2xl">
                  Hỏi đáp học vụ sinh viên ICTU
                </h2>
                <p className="text-sm text-slate-600">
                  Tra cứu <strong>Học phí, Học bổng, Quy chế đào tạo</strong> và{" "}
                  <strong>Danh mục 33 biểu mẫu</strong> kèm nguồn trích dẫn chính thức.
                </p>
              </div>

              <ChatComposer mang={mang} onMangChange={setMang} centered />
              <QuickPromptBar />
            </div>
          </div>
        </ThreadPrimitive.If>

        <ThreadPrimitive.If empty={false}>
          <ThreadPrimitive.Viewport className="flex-1 space-y-4 overflow-y-auto p-4 sm:p-5">
            <ThreadPrimitive.Messages
              components={{
                UserMessage,
                AssistantMessage,
              }}
            />

            <ThreadPrimitive.If running>
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-700" />
                <span>Đang tìm tài liệu và tổng hợp câu trả lời...</span>
              </div>
            </ThreadPrimitive.If>
          </ThreadPrimitive.Viewport>

          <ChatComposer mang={mang} onMangChange={setMang} />
        </ThreadPrimitive.If>
      </ThreadPrimitive.Root>
    </AssistantRuntimeProvider>
  );
}
