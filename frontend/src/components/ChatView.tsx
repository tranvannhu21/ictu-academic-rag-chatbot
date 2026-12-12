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
  latency_ms: number;
  mode: string;
  llm_used?: boolean;
}

const RagSourcesToolUI = makeAssistantToolUI<RagSourcesArgs, { ok: boolean }>({
  toolName: "rag_sources",
  render: ({ args }) => {
    if (!args) return null;
    const { refused, citations, forms, latency_ms, mode, llm_used } = args;
    const isExtractiveOnly =
      !refused && (llm_used === false || mode === "extractive_fallback" || mode === "grounded_extractive");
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
                ? "bg-amber-100 text-amber-800"
                : "bg-emerald-100 text-emerald-800"
            }`}
          >
            {refused ? (
              <AlertTriangle className="h-3.5 w-3.5" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5" />
            )}
            {refused ? "Từ chối / Cảnh báo" : "Có căn cứ tài liệu ICTU"}
          </span>
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-slate-600">
            {latency_ms} ms
          </span>
          <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-blue-700">
            {mode}
          </span>
        </div>

        {forms && forms.length > 0 && (
          <div className="space-y-2">
            {forms.map((f) => (
              <div
                key={f.id}
                className="rounded-xl border border-emerald-200 border-l-4 border-l-emerald-600 bg-emerald-50/50 p-3 text-sm"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 font-semibold text-emerald-950">
                      <FileText className="h-4 w-4 text-emerald-700" />
                      <span>
                        {f.id} — {f.ten_bieu_mau}
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs text-slate-600">
                      Đơn vị tiếp nhận: {f.don_vi_tiep_nhan}
                    </p>
                  </div>
                  {f.url_tai && (
                    <a
                      href={f.url_tai}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-800"
                    >
                      Tải biểu mẫu
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}

        {citations && citations.length > 0 && (
          <div className="space-y-1.5">
            {citations.map((c) => (
              <details
                key={c.chunk_id}
                className="group rounded-xl border border-slate-200 border-l-4 border-l-blue-600 bg-white p-2.5 text-xs"
              >
                <summary className="flex cursor-pointer list-none items-center justify-between gap-2 font-semibold text-slate-800">
                  <span className="flex items-center gap-1.5">
                    <BookOpen className="h-3.5 w-3.5 shrink-0 text-blue-600" />
                    <span>
                      [{c.doc_id}] {c.ten_tai_lieu}
                    </span>
                  </span>
                  <span className="shrink-0 rounded-full bg-blue-50 px-2 py-0.5 text-[11px] text-blue-700">
                    Trang {c.page_start}
                  </span>
                </summary>
                <p className="mt-2 border-t border-slate-100 pt-2 leading-relaxed text-slate-600">
                  {c.snippet}
                </p>
              </details>
            ))}
          </div>
        )}
      </div>
    );
  },
});

const UserMessage = () => (
  <MessagePrimitive.Root className="flex justify-end">
    <div className="max-w-[82%] rounded-2xl rounded-br-sm bg-blue-700 px-4 py-2.5 text-sm text-white shadow-sm">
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
    <div className="max-w-[90%] rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-4 py-3 text-sm leading-relaxed text-slate-800 shadow-xs">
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
  {
    label: "Thử từ chối điền đơn",
    q: "Hãy điền giúp tôi đơn xin nghỉ học tạm thời",
  },
  {
    label: "Thử ngoài phạm vi",
    q: "Giá vé xe buýt Hà Nội Thái Nguyên và thời tiết ngày mai?",
  },
];

const MANG_FILTERS = [
  { id: "all", label: "Tất cả" },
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
    <div className="mb-3 flex flex-wrap items-center gap-1.5">
      <span className="inline-flex items-center gap-1 text-xs font-semibold text-slate-500">
        <Sparkles className="h-3.5 w-3.5 text-blue-600" />
        Gợi ý nhanh:
      </span>
      {QUICK_PROMPTS.map((item) => (
        <button
          key={item.label}
          type="button"
          onClick={() => handleAsk(item.q)}
          className="cursor-pointer rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
        >
          {item.label}
        </button>
      ))}
    </div>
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
                  latency_ms: data.latency_ms,
                  mode: data.mode,
                  llm_used: Boolean(data.llm_used),
                },
                argsText: JSON.stringify({
                  refused: data.refused,
                  citations: data.citations,
                  forms: data.forms,
                  latency_ms: data.latency_ms,
                  mode: data.mode,
                  llm_used: Boolean(data.llm_used),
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
      <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
        <span className="text-xs font-semibold text-slate-500">Phạm vi tìm kiếm:</span>
        {MANG_FILTERS.map((f) => (
          <button
            key={f.id}
            type="button"
            onClick={() => setMang(f.id)}
            className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition ${
              mang === f.id
                ? "border-blue-700 bg-blue-700 text-white"
                : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            {f.label}
          </button>
        ))}
      </div>

      <QuickPromptBar />

      <ThreadPrimitive.Root className="flex h-[58vh] flex-col rounded-2xl border border-slate-200 bg-white shadow-xs">
        <ThreadPrimitive.Viewport className="flex-1 space-y-4 overflow-y-auto p-4">
          <ThreadPrimitive.Empty>
            <div className="rounded-xl border border-blue-100 bg-blue-50/60 p-4 text-sm text-slate-700">
              <p className="font-semibold text-blue-950">
                Xin chào! Tôi là trợ lý hỏi đáp học vụ của Trường ĐH CNTT&amp;TT Thái Nguyên (ICTU).
              </p>
              <p className="mt-1">
                Tôi hỗ trợ tra cứu <strong>Học phí, Học bổng, Quy chế đào tạo</strong> và gợi ý{" "}
                <strong>Danh mục 33 biểu mẫu</strong> kèm URL tải chính thức. Lưu ý: tôi{" "}
                <em>không tự điền đơn</em> và sẽ từ chối các câu hỏi ngoài tài liệu học vụ ICTU.
              </p>
            </div>
          </ThreadPrimitive.Empty>

          <ThreadPrimitive.Messages
            components={{
              UserMessage,
              AssistantMessage,
            }}
          />

          <ThreadPrimitive.If running>
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
              <span>Đang tìm tài liệu và tổng hợp câu trả lời...</span>
            </div>
          </ThreadPrimitive.If>
        </ThreadPrimitive.Viewport>

        <ComposerPrimitive.Root className="flex items-center gap-2 border-t border-slate-200 bg-slate-50/70 p-3 rounded-b-2xl">
          <ComposerPrimitive.Input
            placeholder="Nhập câu hỏi học vụ (VD: Điều kiện xét học bổng KKHT, link đơn hủy học phần...)"
            className="flex-1 resize-none rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm outline-none focus:border-blue-500"
          />
          <ComposerPrimitive.Send className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-800 disabled:opacity-50">
            <Send className="h-4 w-4" />
            Gửi
          </ComposerPrimitive.Send>
        </ComposerPrimitive.Root>
      </ThreadPrimitive.Root>
    </AssistantRuntimeProvider>
  );
}
