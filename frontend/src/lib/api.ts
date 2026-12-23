export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export const WS_URL = API_BASE.replace(/^http/, "ws") + "/ws/live";

export type InspectionStatus = "PASS" | "DEFECT" | "UNCERTAIN";

export interface InspectionRecord {
  inspection_id: string;
  product_id: string;
  device_id: string;
  timestamp: string;
  status: InspectionStatus;
  is_defective: boolean;
  anomaly_score: number;
  threshold: number;
  uncertain_low: number;
  uncertain_high: number;
  confidence: number;
  inference_ms: number;
  total_latency_ms: number;
  source: string;
  model_runtime: string;
  image_filename: string;
  original_url: string;
  heatmap_url: string;
  label_hint?: string | null;
}

export interface ModelStatus {
  loaded: boolean;
  error?: string | null;
  category: string;
  backbone: string;
  img_size: number;
  active_runtime: "fp32" | "int8" | null;
  available_runtimes: Array<"fp32" | "int8">;
  model_size_mb: number | null;
  threshold: number | null;
  uncertain_margin_ratio: number;
  training_metrics: {
    image_auroc?: number;
    pixel_auroc?: number;
    best_f1?: number;
    youden_j?: number;
    best_train_loss?: number;
    best_epoch?: number;
  };
}

export interface HealthResponse {
  status: string;
  timestamp: string;
  hardware: string;
  model: ModelStatus;
}

export interface AnalyticsResponse {
  total: number;
  pass_count: number;
  defect_count: number;
  uncertain_count: number;
  pass_rate: number;
  defect_rate: number;
  avg_inference_ms: number;
  avg_total_latency_ms: number;
  avg_score: number;
  by_source: Record<string, number>;
  recent_trend: Array<{
    inspection_id: string;
    timestamp: string;
    status: InspectionStatus;
    anomaly_score: number;
    threshold: number;
    inference_ms: number;
    source: string;
  }>;
}

export interface DeviceMetric {
  metric_id?: number;
  device_id: string;
  device_name?: string;
  status?: string;
  timestamp: string;
  cpu_percent: number;
  memory_percent: number;
  memory_used_mb: number;
  temperature_c: number | null;
  fps: number;
  hardware_info?: string;
}

export interface DeviceRow {
  device_id: string;
  device_name: string;
  last_seen: string;
  status: string;
  hardware_info: string | null;
}

export interface MetricsResponse {
  current: DeviceMetric;
  history: DeviceMetric[];
  devices: DeviceRow[];
}

export interface BenchmarkRow {
  runtime: string;
  size_mb: number;
  mean_latency_ms: number;
  fps: number;
}

export interface BenchmarkResponse {
  model: ModelStatus;
  benchmark: {
    available: boolean;
    frames?: number;
    img_size?: number;
    score_drift_int8_vs_fp32?: number;
    max_map_diff_fp32?: number;
    rows: BenchmarkRow[];
  };
}

export interface SampleItem {
  sample_path: string;
  label: string;
  filename: string;
}

export interface ProductInfo {
  category: string;
  display_name: string;
  backbone: string;
  dataset: string;
  threshold: number | null;
  runtimes: Array<"fp32" | "int8">;
  is_active: boolean;
}

export interface ProductsResponse {
  active: string;
  products: ProductInfo[];
}

export async function fetchJSON<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store", ...init });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fullImageUrl(relativeUrl: string): string {
  if (!relativeUrl) return "";
  if (relativeUrl.startsWith("http")) return relativeUrl;
  return `${API_BASE}${relativeUrl}`;
}

export function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}
