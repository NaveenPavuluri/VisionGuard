"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Camera,
  CameraOff,
  Cpu,
  HardDrive,
  History,
  Layers,
  Plus,
  ScanSearch,
  Search,
  Sparkles,
} from "lucide-react";
import { StatusBadge } from "@/components/StatusBadge";
import { LiveCameraCard } from "@/components/LiveCameraCard";
import { InspectionViewer } from "@/components/InspectionViewer";
import { TrainProductModal } from "@/components/TrainProductModal";
import {
  BenchmarkBarChart,
  ScoreTrendChart,
  TelemetryChart,
} from "@/components/ChartsPanel";
import {
  WS_URL,
  fetchJSON,
  formatTime,
  type AnalyticsResponse,
  type BenchmarkResponse,
  type HealthResponse,
  type InspectionRecord,
  type InspectionStatus,
  type MetricsResponse,
  type ProductInfo,
  type ProductsResponse,
  type SampleItem,
} from "@/lib/api";

type TabId = "inspect" | "history" | "system";

const TABS: Array<{ id: TabId; label: string; icon: typeof ScanSearch }> = [
  { id: "inspect", label: "Live Inspect", icon: ScanSearch },
  { id: "history", label: "History", icon: History },
  { id: "system", label: "System", icon: Activity },
];

function formatSource(source: string): string {
  const map: Record<string, string> = {
    usb_camera: "USB Camera",
    webcam: "Live Stream",
    upload: "Upload",
    edge_folder: "Folder Stream",
    sample: "Sample",
  };
  return map[source] || source;
}

export default function VisionGuardPage() {
  const [activeTab, setActiveTab] = useState<TabId>("inspect");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [results, setResults] = useState<InspectionRecord[]>([]);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [products, setProducts] = useState<ProductInfo[]>([]);
  const [selected, setSelected] = useState<InspectionRecord | null>(null);

  const [streaming, setStreaming] = useState(false);
  const [trainModalOpen, setTrainModalOpen] = useState(false);
  const [intervalSec, setIntervalSec] = useState(2);
  const [wsConnected, setWsConnected] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [switchingRuntime, setSwitchingRuntime] = useState(false);

  const [historyFilter, setHistoryFilter] = useState<"ALL" | InspectionStatus>("ALL");
  const [searchTerm, setSearchTerm] = useState("");

  const refreshAll = useCallback(async () => {
    try {
      const [h, a, r, m, b, s, p] = await Promise.all([
        fetchJSON<HealthResponse>("/health"),
        fetchJSON<AnalyticsResponse>("/analytics"),
        fetchJSON<{ total: number; items: InspectionRecord[] }>("/results?limit=80"),
        fetchJSON<MetricsResponse>("/metrics?limit=40"),
        fetchJSON<BenchmarkResponse>("/model/benchmark"),
        fetchJSON<{ samples: SampleItem[] }>("/samples"),
        fetchJSON<ProductsResponse>("/products"),
      ]);
      setHealth(h);
      setAnalytics(a);
      setResults(r.items);
      setMetrics(m);
      setBenchmark(b);
      setSamples(s.samples);
      setProducts(p.products);
      setSelected((prev) => prev || r.items[0] || null);
      setApiError(null);
    } catch (err) {
      setApiError(
        err instanceof Error ? err.message : "Could not connect to VisionGuard API."
      );
    }
  }, []);

  useEffect(() => {
    refreshAll();
    const timer = setInterval(refreshAll, 15000);
    return () => clearInterval(timer);
  }, [refreshAll]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      try {
        ws = new WebSocket(WS_URL);
        ws.onopen = () => setWsConnected(true);
        ws.onclose = () => {
          setWsConnected(false);
          if (!closed) retryTimer = setTimeout(connect, 3000);
        };
        ws.onerror = () => setWsConnected(false);
        ws.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            if (msg.type === "inspection" && msg.payload) {
              const rec = msg.payload as InspectionRecord;
              setResults((prev) => [
                rec,
                ...prev.filter((x) => x.inspection_id !== rec.inspection_id),
              ]);
              setSelected(rec);
              fetchJSON<AnalyticsResponse>("/analytics")
                .then(setAnalytics)
                .catch(() => {});
            } else if (msg.type === "telemetry" && msg.payload) {
              setMetrics((prev) =>
                prev
                  ? {
                      ...prev,
                      current: { ...prev.current, ...msg.payload },
                      history: [...prev.history.slice(-39), msg.payload],
                    }
                  : prev
              );
            } else if (msg.type === "model_status" && msg.payload) {
              setHealth((prev) => (prev ? { ...prev, model: msg.payload } : prev));
            }
          } catch {
            /* ignore malformed frame */
          }
        };
      } catch {
        setWsConnected(false);
      }
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  const handleCaptureFrame = useCallback(async (blob: Blob) => {
    setInspecting(true);
    setApiError(null);
    try {
      const form = new FormData();
      form.append("file", blob, `stream-${Date.now()}.jpg`);
      form.append("source", "webcam");
      form.append("device_id", "LAPTOP-LOCAL");
      form.append("product_id", "PRODUCT-001");
      const rec = await fetchJSON<InspectionRecord>("/detect", {
        method: "POST",
        body: form,
      });
      setSelected(rec);
      setResults((prev) => [
        rec,
        ...prev.filter((x) => x.inspection_id !== rec.inspection_id),
      ]);
      fetchJSON<AnalyticsResponse>("/analytics")
        .then(setAnalytics)
        .catch(() => {});
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Frame inspection failed.");
    } finally {
      setInspecting(false);
    }
  }, []);

  const handleRunSample = async (samplePath: string) => {
    if (!samplePath) return;
    setInspecting(true);
    setApiError(null);
    try {
      const rec = await fetchJSON<InspectionRecord>("/detect/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_path: samplePath }),
      });
      setSelected(rec);
      setActiveTab("inspect");
      await refreshAll();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Sample inspection failed.");
    } finally {
      setInspecting(false);
    }
  };

  const handleSwitchRuntime = async (runtime: "fp32" | "int8") => {
    setSwitchingRuntime(true);
    try {
      await fetchJSON("/model/runtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ runtime }),
      });
      await refreshAll();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to switch runtime.");
    } finally {
      setSwitchingRuntime(false);
    }
  };

  const handleSelectProduct = async (category: string) => {
    setSwitchingRuntime(true);
    try {
      await fetchJSON("/products/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category }),
      });
      await refreshAll();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to switch product.");
    } finally {
      setSwitchingRuntime(false);
    }
  };

  const filteredHistory = useMemo(() => {
    return results.filter((r) => {
      if (historyFilter !== "ALL" && r.status !== historyFilter) return false;
      if (!searchTerm.trim()) return true;
      const q = searchTerm.toLowerCase();
      return (
        r.inspection_id.toLowerCase().includes(q) ||
        r.image_filename.toLowerCase().includes(q) ||
        r.source.toLowerCase().includes(q) ||
        (r.label_hint || "").toLowerCase().includes(q)
      );
    });
  }, [results, historyFilter, searchTerm]);

  const goodSample = samples.find((s) => s.label === "good");
  const defectSample = samples.find((s) => s.label !== "good");
  const model = health?.model;
  const featured = selected || results[0] || null;
  const benchmarkRows = benchmark?.benchmark?.rows ?? [];

  const tm = model?.training_metrics as Record<string, unknown> | undefined;
  const imageAuroc =
    typeof tm?.image_auroc === "number" ? (tm.image_auroc as number) : null;
  const pixelAuroc =
    typeof tm?.pixel_auroc === "number" ? (tm.pixel_auroc as number) : null;
  const bestF1 = typeof tm?.best_f1 === "number" ? (tm.best_f1 as number) : null;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Navigation */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 sm:px-6 h-14">
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
                <ScanSearch className="h-4 w-4" />
              </div>
              <span className="text-sm font-semibold tracking-tight text-slate-900">
                VisionGuard
              </span>
            </div>

            <nav className="flex items-center gap-1">
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? "bg-slate-100 text-slate-900"
                        : "text-slate-500 hover:text-slate-900 hover:bg-slate-50"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {tab.label}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2.5">
            {/* Product Selector + Train New Product */}
            <div className="hidden sm:flex items-center gap-1.5">
              <select
                aria-label="Active product model"
                value={model?.category || "bottle"}
                disabled={switchingRuntime}
                onChange={(e) => handleSelectProduct(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900/10"
              >
                {products.length === 0 ? (
                  <option value={model?.category || "bottle"}>
                    {model?.category || "Bottle"}
                  </option>
                ) : (
                  products.map((p) => (
                    <option key={p.category} value={p.category}>
                      {p.display_name}
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                onClick={() => {
                  setStreaming(false);
                  setTrainModalOpen(true);
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                title="Train a new industrial product from live camera"
              >
                <Plus className="h-3.5 w-3.5" />
                Train Product
              </button>
            </div>

            {/* Live WS status */}
            <div className="hidden lg:flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-600">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  wsConnected ? "bg-emerald-500" : "bg-slate-400"
                }`}
              />
              {wsConnected ? "Connected" : "Offline"}
            </div>

            {/* Runtime Switcher */}
            {model && model.available_runtimes.length > 0 && (
              <div className="hidden md:flex items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px] font-medium">
                {model.available_runtimes.map((rt) => {
                  const active = model.active_runtime === rt;
                  return (
                    <button
                      key={rt}
                      type="button"
                      disabled={switchingRuntime}
                      onClick={() => handleSwitchRuntime(rt)}
                      className={`rounded-md px-2 py-1 uppercase transition-colors ${
                        active
                          ? "bg-white text-slate-900 shadow-sm"
                          : "text-slate-500 hover:text-slate-900"
                      }`}
                    >
                      {rt}
                    </button>
                  );
                })}
              </div>
            )}

            <button
              type="button"
              onClick={() => {
                setActiveTab("inspect");
                setStreaming((s) => !s);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium text-white transition-colors ${
                streaming
                  ? "bg-rose-600 hover:bg-rose-700"
                  : "bg-slate-900 hover:bg-slate-800"
              }`}
            >
              {streaming ? (
                <>
                  <CameraOff className="h-3.5 w-3.5" />
                  Stop Stream
                </>
              ) : (
                <>
                  <Camera className="h-3.5 w-3.5" />
                  Start Stream
                </>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 sm:px-6 py-6 space-y-6">
        {apiError && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-800 flex items-center justify-between">
            <span>{apiError}</span>
            <button
              type="button"
              onClick={refreshAll}
              className="underline hover:no-underline ml-4"
            >
              Retry
            </button>
          </div>
        )}

        {/* LIVE INSPECT TAB */}
        {activeTab === "inspect" && (
          <div className="space-y-6">
            {/* Compact KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs text-slate-500">Total Checked</div>
                <div className="mt-1 text-2xl font-semibold tracking-tight tabular-nums">
                  {analytics?.total ?? 0}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs text-slate-500">Pass Rate</div>
                <div className="mt-1 text-2xl font-semibold tracking-tight text-emerald-600 tabular-nums">
                  {analytics ? `${analytics.pass_rate.toFixed(1)}%` : "—"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs text-slate-500">Defects Found</div>
                <div className="mt-1 text-2xl font-semibold tracking-tight text-rose-600 tabular-nums">
                  {analytics?.defect_count ?? 0}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs text-slate-500">Avg Speed</div>
                <div className="mt-1 text-2xl font-semibold tracking-tight tabular-nums">
                  {analytics && analytics.avg_inference_ms > 0
                    ? `${analytics.avg_inference_ms.toFixed(1)} ms`
                    : "—"}
                </div>
              </div>
            </div>

            {/* Side-by-Side: Live Camera + AI Result */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              <div className="lg:col-span-6">
                <LiveCameraCard
                  streaming={streaming}
                  intervalSec={intervalSec}
                  inspecting={inspecting}
                  onToggleStream={setStreaming}
                  onIntervalChange={setIntervalSec}
                  onCaptureFrame={handleCaptureFrame}
                />
              </div>

              <div className="lg:col-span-6">
                <InspectionViewer record={featured} />
              </div>
            </div>

            {/* Recent Detections & Quick Sample Test */}
            <div className="rounded-2xl border border-slate-200 bg-white overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-100">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Recent Detections
                </span>

                <div className="flex items-center gap-2">
                  {goodSample && (
                    <button
                      type="button"
                      disabled={inspecting}
                      onClick={() => handleRunSample(goodSample.sample_path)}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                    >
                      <Sparkles className="h-3 w-3 text-emerald-600" />
                      Test Good
                    </button>
                  )}
                  {defectSample && (
                    <button
                      type="button"
                      disabled={inspecting}
                      onClick={() => handleRunSample(defectSample.sample_path)}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                    >
                      <Sparkles className="h-3 w-3 text-rose-600" />
                      Test Defect
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setActiveTab("history")}
                    className="text-xs font-medium text-blue-600 hover:text-blue-700 ml-1"
                  >
                    View all
                  </button>
                </div>
              </div>

              {results.length === 0 ? (
                <div className="p-6 text-center text-xs text-slate-400">
                  No detections yet. Start the live stream above to begin inspecting.
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:gap-px bg-slate-100">
                  {results.slice(0, 8).map((row) => {
                    const isSelected = featured?.inspection_id === row.inspection_id;
                    return (
                      <button
                        key={row.inspection_id}
                        type="button"
                        onClick={() => setSelected(row)}
                        className={`p-3 text-left flex items-center justify-between gap-2 transition-colors ${
                          isSelected
                            ? "bg-blue-50/60"
                            : "bg-white hover:bg-slate-50"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-medium text-slate-900 truncate">
                            {row.inspection_id}
                          </div>
                          <div className="text-[11px] text-slate-400 mt-0.5 truncate">
                            {formatSource(row.source)} · {formatTime(row.timestamp)}
                          </div>
                        </div>
                        <div className="flex flex-col items-end gap-1 shrink-0">
                          <StatusBadge status={row.status} />
                          <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                            {row.anomaly_score.toFixed(3)}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {/* HISTORY TAB */}
        {activeTab === "history" && (
          <div className="rounded-2xl border border-slate-200 bg-white overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 p-4 border-b border-slate-100">
              <div className="flex items-center gap-1.5">
                {(["ALL", "PASS", "DEFECT", "UNCERTAIN"] as const).map((status) => (
                  <button
                    key={status}
                    type="button"
                    onClick={() => setHistoryFilter(status)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                      historyFilter === status
                        ? "bg-slate-900 text-white"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200/70"
                    }`}
                  >
                    {status === "ALL"
                      ? "All"
                      : status === "PASS"
                        ? "Pass"
                        : status === "DEFECT"
                          ? "Defect"
                          : "Review"}
                  </button>
                ))}
              </div>

              <div className="relative w-full sm:w-64">
                <Search className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Search ID or source..."
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-slate-900/10"
                />
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 border-b border-slate-100">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Status</th>
                    <th className="px-4 py-2.5 font-medium">Inspection</th>
                    <th className="px-4 py-2.5 font-medium">Score</th>
                    <th className="px-4 py-2.5 font-medium">Confidence</th>
                    <th className="px-4 py-2.5 font-medium">Speed</th>
                    <th className="px-4 py-2.5 font-medium">Source</th>
                    <th className="px-4 py-2.5 font-medium">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredHistory.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-10 text-center text-slate-400">
                        No matching inspections.
                      </td>
                    </tr>
                  ) : (
                    filteredHistory.map((row) => (
                      <tr
                        key={row.inspection_id}
                        onClick={() => {
                          setSelected(row);
                          setActiveTab("inspect");
                        }}
                        className="cursor-pointer hover:bg-slate-50 transition-colors"
                      >
                        <td className="px-4 py-2.5">
                          <StatusBadge status={row.status} />
                        </td>
                        <td className="px-4 py-2.5 font-medium text-slate-900">
                          {row.inspection_id}
                          <span className="ml-2 font-mono text-[11px] font-normal text-slate-400">
                            {row.image_filename}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums text-slate-700">
                          {row.anomaly_score.toFixed(4)}
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums text-slate-700">
                          {Math.round(row.confidence * 100)}%
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums text-slate-700">
                          {row.inference_ms.toFixed(1)} ms
                        </td>
                        <td className="px-4 py-2.5 text-slate-500">
                          {formatSource(row.source)}
                        </td>
                        <td className="px-4 py-2.5 text-slate-400">
                          {formatTime(row.timestamp)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* SYSTEM TAB */}
        {activeTab === "system" && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
                <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <Layers className="h-3.5 w-3.5" />
                  Active Model
                </div>
                <div className="flex items-baseline justify-between">
                  <div className="text-base font-semibold text-slate-900">
                    {model?.backbone || "Not loaded"}
                  </div>
                  <span className="font-mono text-xs text-slate-500 uppercase">
                    {model?.active_runtime || "—"} · {model?.model_size_mb ?? "—"} MB
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-100 text-xs">
                  <div>
                    <div className="text-slate-400">Image AUROC</div>
                    <div className="font-mono font-semibold text-slate-900 mt-0.5">
                      {imageAuroc !== null ? `${(imageAuroc * 100).toFixed(1)}%` : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Pixel AUROC</div>
                    <div className="font-mono font-semibold text-slate-900 mt-0.5">
                      {pixelAuroc !== null ? `${(pixelAuroc * 100).toFixed(1)}%` : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Best F1</div>
                    <div className="font-mono font-semibold text-slate-900 mt-0.5">
                      {bestF1 !== null ? `${(bestF1 * 100).toFixed(1)}%` : "—"}
                    </div>
                  </div>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
                <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <Cpu className="h-3.5 w-3.5" />
                  Host Machine
                </div>
                <div className="text-xs text-slate-600 truncate">
                  {health?.hardware || "Detecting hardware..."}
                </div>
                <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-100 text-xs">
                  <div>
                    <div className="text-slate-400">CPU</div>
                    <div className="font-mono font-semibold text-slate-900 mt-0.5">
                      {metrics?.current ? `${metrics.current.cpu_percent}%` : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Memory</div>
                    <div className="font-mono font-semibold text-slate-900 mt-0.5">
                      {metrics?.current ? `${metrics.current.memory_percent}%` : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Est. FPS</div>
                    <div className="font-mono font-semibold text-slate-900 mt-0.5">
                      {metrics?.current ? metrics.current.fps.toFixed(1) : "—"}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
                <div className="text-sm font-semibold text-slate-900">
                  Recent Anomaly Scores
                </div>
                <ScoreTrendChart
                  trend={analytics?.recent_trend ?? []}
                  threshold={model?.threshold}
                />
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
                <div className="text-sm font-semibold text-slate-900">
                  Runtime Latency Comparison
                </div>
                <BenchmarkBarChart rows={benchmarkRows} />
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <HardDrive className="h-4 w-4 text-slate-500" />
                Live CPU &amp; Memory
              </div>
              <TelemetryChart history={metrics?.history ?? []} />
            </div>
          </div>
        )}
      </main>

      <TrainProductModal
        open={trainModalOpen}
        onClose={() => setTrainModalOpen(false)}
        onTrained={refreshAll}
      />
    </div>
  );
}
