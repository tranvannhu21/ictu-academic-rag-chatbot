export type CitationItem = {
  doc_id: string;
  chunk_id: string;
  mang: string;
  ten_tai_lieu: string;
  hieu_luc: string;
  page_start: number;
  page_end: number;
  score: number;
  snippet: string;
};

export type FormItem = {
  id: string;
  nhom: string;
  ten_bieu_mau: string;
  mo_ta_muc_dich: string;
  don_vi_tiep_nhan: string;
  file_local?: string;
  url_tai: string;
  http_status?: number | null;
  last_checked?: string | null;
  trang_thai_duyet?: string;
  score?: number;
};

export interface ChatApiResponse {
  answer: string;
  refused: boolean;
  citations: CitationItem[];
  forms: FormItem[];
  latency_ms: number;
  mode: string;
  llm_used?: boolean;
}

export interface HealthResponse {
  status: string;
  total_docs: number;
  total_chunks: number;
  total_forms: number;
  llm_mode: string;
  embedding_model?: string;
  vector_store_ready?: boolean;
  retrieval_error?: string | null;
}

export interface ExperimentRow {
  config: string;
  n_evaluated: number;
  recall_at_3: number;
  mrr: number;
  citation_accuracy: number;
  form_accuracy: number;
  live_link_rate: number;
  context_adherence: number;
  avg_latency_sec: number;
}
