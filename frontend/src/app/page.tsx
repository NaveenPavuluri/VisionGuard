"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileUp,
  Info,
  ScanSearch,
  Search,
  Upload,
} from "lucide-react";
import { StatusBadge } from "@/components/StatusBadge";
import { HeatmapLegend, ScoreMeter } from "@/components/ScoreMeter";
import {
  BenchmarkBarChart,
  ScoreTrendChart,
  TelemetryChart,
} from "@/components/ChartsPanel";
import {
  API_BASE,
  WS_URL,
  fetchJSON,
  formatTime,
  fullImageUrl,
  type AnalyticsResponse,
  type BenchmarkResponse,
  type HealthResponse,
  type InspectionRecord,
  type InspectionStatus,
  type MetricsResponse,
  type SampleItem,
} from "@/lib/api";

type TabId = "overview" | "inspect" | "analytics" | "history" | "device";

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "inspect", label: "Check an Image" },
  { id: "analytics", label: "Accuracy & Speed" },
  { id: "history", label: "History" },
  { id: "device", label: "Laptop Health" },
];

const VERDICT_HEADLINES: Record<InspectionStatus, string> = {
  PASS: "Looks Good — No Damage Found",
  DEFECT: "Defect Found — Inspect Highlighted Area",
  UNCERTAIN: "Not Sure — Please Check Manually",
};

function friendlyRuntime(label: string): string {
  if (label === "ONNX FP32") return "Standard (ONNX FP32)";
  if (label === "ONNX INT8") return "Compact (ONNX INT8)";
  if (label === "PyTorch FP32") return "Original (PyTorch)";
  return label;
}

function friendlySource(source: string): string {
  if (source === "usb_camera") return "USB Camera";
  if (source === "webcam") return "Camera";
  if (source === "upload") return "Uploaded";
  if (source === "edge_folder") return "Folder Stream";
  if (source === "sample") return "Test Sample";
  return source;
}

function formatDefectLabel(label?: string | null): string {
  if (!label) return "";
  return label.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function VisionGuardDashboard() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [results, setResults] = useState<InspectionRecord[]>([]);
  const [totalResults, setTotalResults] = useState(0);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selected, setSelected] = useState<InspectionRecord | null>(null);

  const [wsConnected, setWsConnected] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [switchingRuntime, setSwitchingRuntime] = useState(false);

  const [historyFilter, setHistoryFilter] = useState<"ALL" | InspectionStatus>("ALL");
  const [searchTerm, setSearchTerm] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, a, r, m, b, s] = await Promise.all([
        fetchJSON<HealthResponse>("/health"),
        fetchJSON<AnalyticsResponse>("/analytics"),
        fetchJSON<{ total: number; items: InspectionRecord[] }>("/results?limit=80"),
        fetchJSON<MetricsResponse>("/metrics?limit=40"),
        fetchJSON<BenchmarkResponse>("/model/benchmark"),
        fetchJSON<{ samples: SampleItem[] }>("/samples"),
      ]);
      setHealth(h);
      setAnalytics(a);
      setResults(r.items);
      setTotalResults(r.total);
      setMetrics(m);
      setBenchmark(b);
      setSamples(s.samples);
      setSelected((prev) => prev || r.items[0] || null);
      setApiError(null);
    } catch (err) {
      setApiError(
        err instanceof Error ? err.message : "Could not reach VisionGuard API."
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
              setTotalResults((prev) => prev + 1);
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
            /* ignore malformed frames */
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

  const handleUpload = async (file: File) => {
    setInspecting(true);
    setApiError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("source", "upload");
      form.append("device_id", "LAPTOP-LOCAL");
      form.append("product_id", "PRODUCT-001");
      const rec = await fetchJSON<InspectionRecord>("/detect", {
        method: "POST",
        body: form,
      });
      setSelected(rec);
      await refreshAll();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Upload inspection failed.");
    } finally {
      setInspecting(false);
    }
  };

  const handleRunSample = async (samplePath: string) => {
    setInspecting(true);
    setApiError(null);
    try {
      const rec = await fetchJSON<InspectionRecord>("/detect/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_path: samplePath }),
      });
      setSelected(rec);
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
      setApiError(err instanceof Error ? err.message : "Failed to switch mode.");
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

  const isRowActiveRuntime = (runtimeLabel: string) => {
    const active = model?.active_runtime?.toUpperCase();
    if (!active) return false;
    return runtimeLabel.toUpperCase() === `ONNX ${active}`;
  };

  const tm = model?.training_metrics as Record<string, unknown> | undefined;
  const imageAuroc =
    typeof tm?.image_auroc === "number" ? (tm.image_auroc as number) : null;
  const pixelAuroc =
    typeof tm?.pixel_auroc === "number" ? (tm.pixel_auroc as number) : null;
  const bestF1 = typeof tm?.best_f1 === "number" ? (tm.best_f1 as number) : null;
  const accuracy = typeof tm?.accuracy === "number" ? (tm.accuracy as number) : null;
  const perDefect =
    tm?.per_defect && typeof tm.per_defect === "object"
      ? (tm.per_defect as Record<string, string>)
      : null;

  return (
    <div className="min-h-screen flex flex-col bg-vg-bg text-vg-ink">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUpload(f);
          e.target.value = "";
        }}
      />

      {/* Header */}
      <header className="bg-vg-surface border-b border-vg-border/60 sticky top-0 z-20">
        <div className="max-w-[1320px] mx-auto px-6 py-3 flex items-center justify-between gap-5">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-lg bg-vg-primary flex items-center justify-center shrink-0">
              <ScanSearch className="w-5 h-5 text-white" aria-hidden="true" />
            </div>
            <div className="flex flex-col min-w-0">
              <h1 className="font-headline text-[20px] font-semibold leading-tight tracking-[-0.15px] text-vg-ink">
                VisionGuard
              </h1>
              <p className="font-body text-xs text-vg-muted truncate">
                AI Product Defect Checker · Runs locally on your laptop
              </p>
            </div>
          </div>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  aria-current={active ? "page" : undefined}
                  className={`px-3 py-1.5 rounded-lg font-body text-sm font-medium whitespace-nowrap transition-colors duration-150 ${
                    active
                      ? "bg-vg-surfaceLow text-vg-primary"
                      : "text-vg-muted hover:text-vg-ink hover:bg-vg-surfaceLow"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <span
              role="status"
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap ${
                wsConnected
                  ? "bg-vg-passBg text-vg-passInk"
                  : "bg-vg-defectBg text-vg-defectInk"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  wsConnected ? "bg-vg-pass" : "bg-vg-defect"
                }`}
                aria-hidden="true"
              />
              {wsConnected ? "Connected Live" : "Disconnected"}
            </span>
          </div>
        </div>

        <div className="md:hidden px-4 pb-2 flex items-center gap-1 overflow-x-auto">
          {TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap ${
                  active
                    ? "bg-vg-surfaceLow text-vg-primary"
                    : "text-vg-muted hover:text-vg-ink"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="flex-1 w-full max-w-[1320px] mx-auto px-6 py-5 flex flex-col gap-4">
        {apiError && (
          <div className="rounded-xl border border-vg-defect/30 bg-vg-defectBg/70 px-4 py-2.5 text-xs text-vg-defectInk flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              Backend connection notice: {apiError} (API: <code>{API_BASE}</code>)
            </span>
          </div>
        )}

        {/* OVERVIEW TAB */}
        {activeTab === "overview" && (
          <>
            {/* Plain-English 5-Card Summary */}
            <section
              aria-label="Inspection Summary"
              className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4 items-stretch"
            >
              <MetricCard
                label="Total Checked"
                value={String(analytics?.total ?? 0)}
                hint="Items scanned so far"
              />
              <MetricCard
                label="Passed (Good)"
                value={String(analytics?.pass_count ?? 0)}
                hint="No damage found"
                valueClass="text-vg-pass"
              />
              <MetricCard
                label="Defects Found"
                value={String(analytics?.defect_count ?? 0)}
                hint="Damaged / rejected"
                valueClass="text-vg-defect"
              />
              <MetricCard
                label="Needs Review"
                value={String(analytics?.uncertain_count ?? 0)}
                hint="Close to cutoff — check by eye"
                valueClass="text-vg-uncertain"
              />
              <MetricCard
                label="Check Speed"
                value={`${(analytics?.avg_inference_ms ?? 0).toFixed(0)} ms`}
                hint="Avg time per image"
              />
            </section>

            {/* Quick Actions & Model Mode Switcher */}
            <section
              aria-label="Quick Actions"
              className="bg-vg-surface border border-vg-border/70 rounded-xl px-5 py-3 flex flex-wrap items-center justify-between gap-4"
            >
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={inspecting}
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-vg-primary text-white text-sm font-medium hover:bg-vg-primaryHover transition-colors duration-150 disabled:opacity-50"
                >
                  <FileUp className="w-4 h-4" aria-hidden="true" />
                  {inspecting ? "Checking..." : "Upload Image"}
                </button>

                <button
                  type="button"
                  disabled={inspecting || !goodSample}
                  onClick={() => goodSample && handleRunSample(goodSample.sample_path)}
                  className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-vg-surface border border-vg-border text-vg-ink text-sm font-medium hover:bg-vg-surfaceLow transition-colors duration-150 disabled:opacity-50"
                >
                  <CheckCircle2 className="w-4 h-4 text-vg-pass" aria-hidden="true" />
                  Try a Good Bottle
                </button>

                <button
                  type="button"
                  disabled={inspecting || !defectSample}
                  onClick={() =>
                    defectSample && handleRunSample(defectSample.sample_path)
                  }
                  className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-vg-surface border border-vg-border text-vg-ink text-sm font-medium hover:bg-vg-surfaceLow transition-colors duration-150 disabled:opacity-50"
                >
                  <AlertTriangle className="w-4 h-4 text-vg-defect" aria-hidden="true" />
                  Try a Broken Bottle
                </button>
              </div>

              <div className="flex items-center gap-2">
                <span className="text-xs font-medium text-vg-muted">Model Mode</span>
                <div
                  className="inline-flex items-center p-1 rounded-lg bg-vg-surfaceLow border border-vg-border/60"
                  role="group"
                  aria-label="Model Mode"
                >
                  {(["fp32", "int8"] as const).map((rt) => {
                    const isActive = model?.active_runtime === rt;
                    const available = model?.available_runtimes?.includes(rt);
                    return (
                      <button
                        key={rt}
                        type="button"
                        title={
                          rt === "fp32"
                            ? "Standard (FP32) — fastest on this laptop"
                            : "Compact (INT8) — 66% smaller file size"
                        }
                        disabled={switchingRuntime || !available}
                        onClick={() => handleSwitchRuntime(rt)}
                        className={`px-3 py-1 rounded-md text-xs transition-colors duration-150 disabled:opacity-40 ${
                          isActive
                            ? "bg-vg-surface text-vg-primary border border-vg-border/60 shadow-sm font-semibold"
                            : "text-vg-muted hover:text-vg-ink"
                        }`}
                      >
                        {rt === "fp32" ? "Standard (FP32)" : "Compact (INT8)"}
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>

            {/* Featured Inspection Result */}
            <article className="bg-vg-surface border border-vg-border/60 rounded-xl p-5 shadow-sm flex flex-col gap-4">
              {featured ? (
                <>
                  <header className="flex flex-wrap items-center justify-between gap-4 border-b border-vg-border/40 pb-3">
                    <div className="flex flex-col gap-1">
                      <div className="flex flex-wrap items-center gap-2.5">
                        <StatusBadge status={featured.status} size="lg" />
                        <h2 className="font-headline text-lg font-semibold text-vg-ink">
                          {VERDICT_HEADLINES[featured.status]}
                        </h2>
                      </div>
                      <p className="text-xs text-vg-muted">
                        Scan <span className="font-mono">{featured.inspection_id}</span> ·{" "}
                        {friendlySource(featured.source)} · checked in{" "}
                        <span className="font-mono">{featured.inference_ms.toFixed(0)} ms</span>
                        {featured.label_hint
                          ? ` · Real label: ${formatDefectLabel(featured.label_hint)}`
                          : ""}
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-5 text-right">
                      <div>
                        <div className="text-[11px] font-medium text-vg-muted">
                          Damage Score <span className="opacity-75">(lower = better)</span>
                        </div>
                        <div
                          className={`font-mono text-xl font-bold tabular-nums ${
                            featured.status === "DEFECT"
                              ? "text-vg-defect"
                              : featured.status === "UNCERTAIN"
                                ? "text-vg-uncertain"
                                : "text-vg-pass"
                          }`}
                        >
                          {featured.anomaly_score.toFixed(4)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] font-medium text-vg-muted">
                          Cutoff Limit <span className="opacity-75">(above = defect)</span>
                        </div>
                        <div className="font-mono text-xl font-bold text-vg-ink tabular-nums">
                          {featured.threshold.toFixed(4)}
                        </div>
                      </div>
                    </div>
                  </header>

                  {/* Side-by-side images + Heatmap color guide */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                    <div className="flex flex-col gap-1.5">
                      <span className="text-xs font-semibold text-vg-ink">
                        1. Camera / Original Photo
                      </span>
                      <div className="rounded-lg border border-vg-border/60 bg-vg-surfaceLow overflow-hidden h-[250px] flex items-center justify-center">
                        <img
                          src={fullImageUrl(featured.original_url)}
                          alt={`Original input ${featured.inspection_id}`}
                          className="h-full w-full object-contain"
                        />
                      </div>
                      <p className="text-[11px] text-vg-muted">
                        Exact photo received by the AI before checking.
                      </p>
                    </div>

                    <div className="flex flex-col gap-1.5">
                      <span className="text-xs font-semibold text-vg-ink">
                        2. Where the AI Found Damage (Heatmap)
                      </span>
                      <div className="rounded-lg border border-vg-border/60 bg-vg-surfaceLow overflow-hidden h-[250px] flex items-center justify-center">
                        <img
                          src={fullImageUrl(featured.heatmap_url)}
                          alt={`Damage heatmap overlay ${featured.inspection_id}`}
                          className="h-full w-full object-contain"
                        />
                      </div>
                      <HeatmapLegend />
                    </div>
                  </div>

                  {/* Visual Score Meter */}
                  <ScoreMeter
                    score={featured.anomaly_score}
                    threshold={featured.threshold}
                    uncertainLow={featured.uncertain_low}
                    uncertainHigh={featured.uncertain_high}
                    status={featured.status}
                  />
                </>
              ) : (
                <div className="py-12 text-center text-sm text-vg-muted">
                  Click <strong>Upload Image</strong> or <strong>Try a Broken Bottle</strong> above to see your first check.
                </div>
              )}
            </article>

            {/* Bottom Row: Plain-English Speed Table & Recent Checks */}
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-stretch">
              <article className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 flex flex-col gap-2 h-full">
                <header className="flex items-center justify-between">
                  <div>
                    <h3 className="font-headline text-base font-semibold text-vg-ink">
                      Speed Comparison (Your Laptop CPU)
                    </h3>
                    <p className="text-[11px] text-vg-muted">
                      Smaller file saves disk · Lower ms &amp; higher FPS = faster checking
                    </p>
                  </div>
                </header>

                <div className="w-full overflow-x-auto flex-1">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-vg-border/70">
                        <th className="py-2 pr-3 text-xs font-medium text-vg-muted">
                          Mode
                        </th>
                        <th className="py-2 px-3 text-xs font-medium text-vg-muted text-right">
                          File Size
                        </th>
                        <th className="py-2 px-3 text-xs font-medium text-vg-muted text-right">
                          Time / Image
                        </th>
                        <th className="py-2 pl-3 text-xs font-medium text-vg-muted text-right">
                          Images / Sec
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-vg-border/40">
                      {benchmarkRows.map((row) => {
                        const active = isRowActiveRuntime(row.runtime);
                        return (
                          <tr
                            key={row.runtime}
                            className={active ? "bg-vg-surfaceLow/70" : ""}
                          >
                            <td
                              className={`py-2.5 pr-3 text-sm ${
                                active ? "text-vg-primary font-semibold" : "text-vg-ink"
                              }`}
                            >
                              {friendlyRuntime(row.runtime)}
                              {active && (
                                <span className="ml-2 text-[10px] uppercase px-1.5 py-0.5 rounded bg-vg-primary/10 text-vg-primary font-semibold">
                                  Active
                                </span>
                              )}
                            </td>
                            <td className="py-2.5 px-3 font-mono text-xs text-vg-muted text-right tabular-nums">
                              {row.size_mb.toFixed(2)} MB
                            </td>
                            <td className="py-2.5 px-3 font-mono text-xs text-vg-ink text-right tabular-nums">
                              {row.mean_latency_ms.toFixed(1)} ms
                            </td>
                            <td
                              className={`py-2.5 pl-3 font-mono text-xs text-right tabular-nums ${
                                active ? "text-vg-pass font-bold" : "text-vg-muted"
                              }`}
                            >
                              {row.fps.toFixed(1)} FPS
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </article>

              <article className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 flex flex-col gap-2 h-full">
                <header className="flex items-center justify-between">
                  <div>
                    <h3 className="font-headline text-base font-semibold text-vg-ink">
                      Recent Scans
                    </h3>
                    <p className="text-[11px] text-vg-muted">
                      Click any row to view its photo and heatmap above
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setActiveTab("history")}
                    className="text-xs font-semibold text-vg-primary hover:underline"
                  >
                    See all ({totalResults})
                  </button>
                </header>

                <div className="w-full overflow-x-auto flex-1">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-vg-border/70">
                        <th className="py-2 pr-3 text-xs font-medium text-vg-muted">
                          Scan ID
                        </th>
                        <th className="py-2 px-3 text-xs font-medium text-vg-muted">
                          Result
                        </th>
                        <th className="py-2 px-3 text-xs font-medium text-vg-muted text-right">
                          Damage Score
                        </th>
                        <th className="py-2 pl-3 text-xs font-medium text-vg-muted text-right">
                          Time Taken
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-vg-border/40">
                      {results.slice(0, 4).map((row) => {
                        const isSel =
                          featured?.inspection_id === row.inspection_id;
                        return (
                          <tr
                            key={row.inspection_id}
                            onClick={() => setSelected(row)}
                            className={`cursor-pointer transition-colors duration-150 ${
                              isSel ? "bg-vg-surfaceLow/70" : "hover:bg-vg-surfaceLow/40"
                            }`}
                          >
                            <td className="py-2.5 pr-3 font-mono text-xs text-vg-ink tabular-nums">
                              {row.inspection_id}
                            </td>
                            <td className="py-2.5 px-3">
                              <StatusBadge status={row.status} />
                            </td>
                            <td className="py-2.5 px-3 font-mono text-xs text-vg-ink text-right tabular-nums">
                              {row.anomaly_score.toFixed(4)}
                            </td>
                            <td className="py-2.5 pl-3 font-mono text-xs text-vg-muted text-right tabular-nums">
                              {row.inference_ms.toFixed(0)} ms
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </article>
            </section>
          </>
        )}

        {/* CHECK AN IMAGE TAB */}
        {activeTab === "inspect" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="flex flex-col gap-4">
              <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 space-y-3">
                <h2 className="font-headline text-base font-semibold">
                  Upload Your Own Photo
                </h2>
                <button
                  type="button"
                  disabled={inspecting}
                  onClick={() => fileInputRef.current?.click()}
                  className="w-full py-8 px-4 rounded-lg border-2 border-dashed border-vg-border hover:border-vg-primary bg-vg-surfaceLow/50 hover:bg-vg-surfaceLow transition flex flex-col items-center gap-2 text-center disabled:opacity-50"
                >
                  <Upload className="w-6 h-6 text-vg-primary" />
                  <span className="text-sm font-medium text-vg-ink">
                    {inspecting ? "Checking photo..." : "Click to choose a photo"}
                  </span>
                  <span className="text-xs text-vg-muted">PNG, JPG, or BMP</span>
                </button>
              </div>

              <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 space-y-3">
                <div>
                  <h2 className="font-headline text-base font-semibold">
                    Try Real Test Bottles ({samples.length})
                  </h2>
                  <p className="text-xs text-vg-muted">
                    Green = actually good · Red = actually damaged
                  </p>
                </div>
                <div className="grid grid-cols-2 gap-2 max-h-[380px] overflow-y-auto pr-1">
                  {samples.map((s) => (
                    <button
                      key={s.sample_path}
                      type="button"
                      disabled={inspecting}
                      onClick={() => handleRunSample(s.sample_path)}
                      className={`text-left px-3 py-2 rounded-lg border text-xs transition disabled:opacity-50 ${
                        s.label === "good"
                          ? "bg-vg-passBg/50 border-vg-pass/25 hover:bg-vg-passBg text-vg-passInk"
                          : "bg-vg-defectBg/50 border-vg-defect/25 hover:bg-vg-defectBg text-vg-defectInk"
                      }`}
                    >
                      <div className="font-semibold text-[11px]">
                        {formatDefectLabel(s.label)}
                      </div>
                      <div className="truncate font-mono opacity-80">{s.filename}</div>
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="lg:col-span-2 bg-vg-surface border border-vg-border/70 rounded-xl p-5 shadow-sm flex flex-col gap-5">
              {featured ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-vg-border/40 pb-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2.5">
                        <StatusBadge status={featured.status} size="lg" />
                        <h2 className="font-headline text-lg font-semibold text-vg-ink">
                          {VERDICT_HEADLINES[featured.status]}
                        </h2>
                      </div>
                      <p className="text-xs text-vg-muted mt-1">
                        {featured.inspection_id} · {featured.image_filename} ·{" "}
                        {friendlySource(featured.source)} · {formatTime(featured.timestamp)}
                        {featured.label_hint
                          ? ` · Real label: ${formatDefectLabel(featured.label_hint)}`
                          : ""}
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <div className="text-xs font-semibold text-vg-ink">
                        1. Camera / Original Photo
                      </div>
                      <div className="rounded-lg border border-vg-border/60 bg-vg-surfaceLow overflow-hidden aspect-square flex items-center justify-center">
                        <img
                          src={fullImageUrl(featured.original_url)}
                          alt="Original inspection input"
                          className="w-full h-full object-contain"
                        />
                      </div>
                    </div>
                    <div className="space-y-1.5">
                      <div className="text-xs font-semibold text-vg-ink">
                        2. Damage Heatmap Overlay
                      </div>
                      <div className="rounded-lg border border-vg-border/60 bg-vg-surfaceLow overflow-hidden aspect-square flex items-center justify-center">
                        <img
                          src={fullImageUrl(featured.heatmap_url)}
                          alt="Anomaly localization heatmap"
                          className="w-full h-full object-contain"
                        />
                      </div>
                      <HeatmapLegend />
                    </div>
                  </div>

                  <ScoreMeter
                    score={featured.anomaly_score}
                    threshold={featured.threshold}
                    uncertainLow={featured.uncertain_low}
                    uncertainHigh={featured.uncertain_high}
                    status={featured.status}
                  />

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
                    <SubMetric
                      label="Damage Score"
                      hint="Lower = cleaner"
                      value={featured.anomaly_score.toFixed(4)}
                    />
                    <SubMetric
                      label="Cutoff Limit"
                      hint="Above = defect"
                      value={featured.threshold.toFixed(4)}
                    />
                    <SubMetric
                      label="AI Certainty"
                      hint="Distance from cutoff"
                      value={`${(featured.confidence * 100).toFixed(0)}%`}
                    />
                    <SubMetric
                      label="Check Time"
                      hint="Speed of AI scan"
                      value={`${featured.inference_ms.toFixed(0)} ms`}
                    />
                  </div>
                </>
              ) : (
                <div className="py-20 text-center text-sm text-vg-muted">
                  Choose a bottle on the left or upload a photo to inspect it.
                </div>
              )}
            </div>
          </div>
        )}

        {/* ACCURACY & SPEED TAB */}
        {activeTab === "analytics" && (
          <div className="flex flex-col gap-5">
            {/* Plain-English Accuracy Explainer Banner */}
            <div className="bg-vg-surfaceLow border border-vg-border/70 rounded-xl px-5 py-4 flex items-start gap-3">
              <Info className="w-5 h-5 text-vg-primary shrink-0 mt-0.5" />
              <div className="text-xs text-vg-ink space-y-1">
                <p className="font-semibold text-sm">
                  Quick Guide: What do these scores mean?
                </p>
                <p className="text-vg-muted leading-relaxed">
                  For every bottle photo, the AI outputs a <strong>Damage Score</strong>{" "}
                  (higher means more unusual/damaged). During testing on{" "}
                  <strong>83 real MVTec AD bottle photos</strong>, good bottles scored{" "}
                  <code className="font-mono text-vg-passInk">0.014 – 0.024</code> and broken
                  or dirty bottles scored{" "}
                  <code className="font-mono text-vg-defectInk">0.034 – 0.154</code>. So the{" "}
                  <strong>Cutoff Limit</strong> sits safely in the middle at{" "}
                  <code className="font-mono font-bold">0.0292</code>.
                </p>
              </div>
            </div>

            {/* Plain-English Test Score Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <ExplainScoreCard
                title="Correctly Sorted Bottles"
                bigValue={accuracy !== null ? `${(accuracy * 100).toFixed(0)}%` : "—"}
                plain="Sorted 83 out of 83 unseen test bottles into Good vs. Defect with zero mistakes."
                tech={`Technical: Accuracy ${accuracy !== null ? (accuracy * 100).toFixed(2) + "%" : "—"} · Image AUROC ${imageAuroc !== null ? imageAuroc.toFixed(4) : "—"}`}
              />
              <ExplainScoreCard
                title="Damage Highlight Accuracy"
                bigValue={pixelAuroc !== null ? `${(pixelAuroc * 100).toFixed(1)}%` : "—"}
                plain="How accurately the red heatmap lands right on top of the real crack or stain."
                tech={`Technical: Pixel AUROC ${pixelAuroc !== null ? pixelAuroc.toFixed(4) : "—"}`}
              />
              <ExplainScoreCard
                title="Reliability Score (F1)"
                bigValue={bestF1 !== null ? `${(bestF1 * 100).toFixed(0)}%` : "—"}
                plain="Balances catching real defects (no misses) and avoiding false alarms on good items."
                tech={`Technical: F1 Score ${bestF1 !== null ? bestF1.toFixed(4) : "—"}`}
              />
            </div>

            {perDefect && (
              <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 space-y-3">
                <h2 className="font-headline text-base font-semibold">
                  Test Results by Bottle Condition (83 Real Photos)
                </h2>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {Object.entries(perDefect).map(([name, resultText]) => {
                    const isGood = name === "good";
                    return (
                      <div
                        key={name}
                        className={`rounded-lg border px-4 py-3 ${
                          isGood
                            ? "bg-vg-passBg/40 border-vg-pass/25"
                            : "bg-vg-defectBg/40 border-vg-defect/25"
                        }`}
                      >
                        <div className="text-xs font-medium text-vg-muted">
                          {formatDefectLabel(name)}
                        </div>
                        <div
                          className={`font-headline text-lg font-bold mt-0.5 ${
                            isGood ? "text-vg-passInk" : "text-vg-defectInk"
                          }`}
                        >
                          {resultText}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h2 className="font-headline text-base font-semibold">
                      Speed Comparison (Lower ms = Faster)
                    </h2>
                    <p className="text-xs text-vg-muted">
                      Average time to check 1 photo on this laptop CPU
                    </p>
                  </div>
                </div>
                <BenchmarkBarChart rows={benchmarkRows} />
              </div>

              <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 space-y-3">
                <div>
                  <h2 className="font-headline text-base font-semibold">
                    Recent Scans vs. Cutoff Line
                  </h2>
                  <p className="text-xs text-vg-muted">
                    Points below the dashed line pass · Points above are flagged as defects
                  </p>
                </div>
                <ScoreTrendChart
                  trend={analytics?.recent_trend ?? []}
                  threshold={model?.threshold}
                />
              </div>
            </div>
          </div>
        )}

        {/* HISTORY TAB */}
        {activeTab === "history" && (
          <div className="bg-vg-surface border border-vg-border/70 rounded-xl overflow-hidden">
            <div className="p-4 border-b border-vg-border/60 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {(
                  [
                    ["ALL", "All"],
                    ["PASS", "Passed (Good)"],
                    ["DEFECT", "Defects Found"],
                    ["UNCERTAIN", "Needs Review"],
                  ] as const
                ).map(([val, label]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setHistoryFilter(val)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                      historyFilter === val
                        ? "bg-vg-surfaceLow border-vg-primary/40 text-vg-primary"
                        : "bg-vg-surface border-vg-border/70 text-vg-muted hover:text-vg-ink"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-vg-muted absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Search ID, file, label..."
                  className="pl-8 pr-3 py-1.5 rounded-lg bg-vg-bg border border-vg-border text-xs text-vg-ink focus:outline-none focus:border-vg-primary"
                />
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm border-collapse">
                <thead className="bg-vg-surfaceLow/60 border-b border-vg-border/70 text-vg-muted text-xs">
                  <tr>
                    <th className="px-4 py-3 text-left font-medium">Scan ID</th>
                    <th className="px-4 py-3 text-left font-medium">Result</th>
                    <th className="px-4 py-3 text-left font-medium">Real Label</th>
                    <th className="px-4 py-3 text-right font-medium">Damage Score</th>
                    <th className="px-4 py-3 text-right font-medium">Cutoff Limit</th>
                    <th className="px-4 py-3 text-right font-medium">Time Taken</th>
                    <th className="px-4 py-3 text-left font-medium">Source</th>
                    <th className="px-4 py-3 text-right font-medium">When</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-vg-border/40">
                  {filteredHistory.map((row) => (
                    <tr
                      key={row.inspection_id}
                      onClick={() => {
                        setSelected(row);
                        setActiveTab("inspect");
                      }}
                      className="hover:bg-vg-surfaceLow/50 cursor-pointer transition"
                    >
                      <td className="px-4 py-3 font-mono text-xs text-vg-primary tabular-nums">
                        {row.inspection_id}
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge status={row.status} />
                      </td>
                      <td className="px-4 py-3 text-xs text-vg-ink">
                        {formatDefectLabel(row.label_hint) || "—"}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs tabular-nums">
                        {row.anomaly_score.toFixed(4)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs text-vg-muted tabular-nums">
                        {row.threshold.toFixed(4)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs tabular-nums">
                        {row.inference_ms.toFixed(0)} ms
                      </td>
                      <td className="px-4 py-3 text-xs text-vg-muted">
                        {friendlySource(row.source)}
                      </td>
                      <td className="px-4 py-3 text-right text-xs text-vg-muted tabular-nums">
                        {formatTime(row.timestamp)}
                      </td>
                    </tr>
                  ))}
                  {!filteredHistory.length && (
                    <tr>
                      <td
                        colSpan={8}
                        className="px-4 py-10 text-center text-sm text-vg-muted"
                      >
                        No matching scans found.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* LAPTOP HEALTH TAB */}
        {activeTab === "device" && (
          <div className="flex flex-col gap-5">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <MetricCard
                label="CPU Usage"
                value={`${metrics?.current?.cpu_percent ?? 0}%`}
                hint="How busy the processor is"
              />
              <MetricCard
                label="Memory (RAM) Used"
                value={`${metrics?.current?.memory_percent ?? 0}%`}
                hint={`${Math.round(metrics?.current?.memory_used_mb ?? 0)} MB currently used`}
              />
              <MetricCard
                label="Est. Check Speed"
                value={`${metrics?.current?.fps ?? 0} / sec`}
                hint="Approx. images per second"
                valueClass="text-vg-primary"
              />
              <MetricCard
                label="CPU Temperature"
                value={
                  metrics?.current?.temperature_c != null
                    ? `${metrics.current.temperature_c} °C`
                    : "N/A"
                }
                hint="Windows doesn't share temp here"
              />
            </div>

            <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 space-y-3">
              <div>
                <h2 className="font-headline text-base font-semibold">
                  Live Laptop Resource Graph
                </h2>
                <p className="text-xs text-vg-muted">
                  Updates automatically while your USB camera or edge runner is streaming
                </p>
              </div>
              <TelemetryChart history={metrics?.history ?? []} />
            </div>

            <div className="bg-vg-surface border border-vg-border/70 rounded-xl overflow-hidden">
              <div className="px-5 py-4 border-b border-vg-border/60">
                <h2 className="font-headline text-base font-semibold">
                  Connected Cameras &amp; Devices
                </h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm border-collapse">
                  <thead className="bg-vg-surfaceLow/60 border-b border-vg-border/70 text-vg-muted text-xs">
                    <tr>
                      <th className="px-5 py-3 text-left font-medium">Device ID</th>
                      <th className="px-5 py-3 text-left font-medium">Name</th>
                      <th className="px-5 py-3 text-left font-medium">Hardware</th>
                      <th className="px-5 py-3 text-left font-medium">Status</th>
                      <th className="px-5 py-3 text-right font-medium">Last Active</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-vg-border/40">
                    {(metrics?.devices ?? []).map((dev) => (
                      <tr key={dev.device_id}>
                        <td className="px-5 py-3 font-mono text-xs text-vg-primary">
                          {dev.device_id}
                        </td>
                        <td className="px-5 py-3 text-xs">{dev.device_name}</td>
                        <td className="px-5 py-3 text-xs text-vg-muted">
                          {dev.hardware_info || "—"}
                        </td>
                        <td className="px-5 py-3">
                          <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-vg-passBg text-vg-passInk">
                            {dev.status}
                          </span>
                        </td>
                        <td className="px-5 py-3 text-right text-xs text-vg-muted tabular-nums">
                          {formatTime(dev.last_seen)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function MetricCard({
  label,
  value,
  hint,
  valueClass = "text-vg-ink",
}: {
  label: string;
  value: string;
  hint?: string;
  valueClass?: string;
}) {
  return (
    <article className="bg-vg-surface border border-vg-border/70 rounded-xl px-5 py-4 flex flex-col justify-between gap-1 h-full">
      <span className="font-body text-xs font-medium text-vg-muted">{label}</span>
      <span
        className={`font-headline text-[24px] font-semibold leading-tight tracking-[-0.25px] tabular-nums ${valueClass}`}
      >
        {value}
      </span>
      {hint && <span className="text-[11px] text-vg-muted">{hint}</span>}
    </article>
  );
}

function SubMetric({
  label,
  hint,
  value,
}: {
  label: string;
  hint?: string;
  value: string;
}) {
  return (
    <div className="rounded-lg bg-vg-surfaceLow/60 border border-vg-border/50 px-3 py-2.5">
      <div className="text-xs font-medium text-vg-muted">{label}</div>
      <div className="font-mono text-sm font-bold text-vg-ink mt-0.5 tabular-nums">
        {value}
      </div>
      {hint && <div className="text-[11px] text-vg-muted">{hint}</div>}
    </div>
  );
}

function ExplainScoreCard({
  title,
  bigValue,
  plain,
  tech,
}: {
  title: string;
  bigValue: string;
  plain: string;
  tech: string;
}) {
  return (
    <div className="bg-vg-surface border border-vg-border/70 rounded-xl p-5 flex flex-col gap-2">
      <div className="text-xs font-medium text-vg-muted">{title}</div>
      <div className="font-headline text-3xl font-bold text-vg-primary tabular-nums">
        {bigValue}
      </div>
      <p className="text-xs text-vg-ink leading-relaxed">{plain}</p>
      <p className="text-[11px] font-mono text-vg-muted pt-1 border-t border-vg-border/40">
        {tech}
      </p>
    </div>
  );
}
