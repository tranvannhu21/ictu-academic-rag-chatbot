import type { Metadata } from "next";
import { Be_Vietnam_Pro } from "next/font/google";
import "./globals.css";

const beVietnamPro = Be_Vietnam_Pro({
  subsets: ["vietnamese", "latin"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
  variable: "--font-be-vietnam-pro",
});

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
    <html lang="vi" className={beVietnamPro.variable}>
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
