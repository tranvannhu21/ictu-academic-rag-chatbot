import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ICTU Academic RAG Chatbot — Trợ lý Học vụ Sinh viên",
  description:
    "Hệ thống hỏi đáp học vụ ICTU dựa trên RAG (Học phí, Học bổng, Quy chế đào tạo, Danh mục biểu mẫu).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="vi">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
