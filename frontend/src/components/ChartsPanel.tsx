"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AnalyticsResponse, BenchmarkRow, DeviceMetric } from "@/lib/api";
import { formatTime } from "@/lib/api";

const TOOLTIP_STYLE = {
  backgroundColor: "#FFFFFF",
  border: "1px solid #E2E8F0",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#0F172A",
  boxShadow: "0 4px 12px rgba(15, 23, 42, 0.06)",
};

export function ScoreTrendChart({
  trend,
  threshold,
}: {
  trend: AnalyticsResponse["recent_trend"];
  threshold?: number | null;
}) {
  const data = trend.map((t) => ({
    id: t.inspection_id.replace("VG-", "#"),
    score: Number(t.anomaly_score.toFixed(4)),
    status: t.status,
  }));

  if (!data.length) {
    return (
      <div className="h-56 flex items-center justify-center text-sm text-slate-400 border border-dashed border-slate-200 rounded-xl bg-slate-50/50">
        No inspections recorded yet.
      </div>
    );
  }

  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
          <XAxis dataKey="id" stroke="#64748B" fontSize={11} tickLine={false} />
          <YAxis stroke="#64748B" fontSize={11} tickLine={false} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number) => [val.toFixed(4), "Anomaly Score"]}
          />
          {typeof threshold === "number" && (
            <ReferenceLine
              y={threshold}
              stroke="#D97706"
              strokeDasharray="4 4"
              label={{
                value: `Cutoff ${threshold.toFixed(4)}`,
                fill: "#B45309",
                fontSize: 11,
                position: "insideTopRight",
              }}
            />
          )}
          <Line
            type="monotone"
            dataKey="score"
            stroke="#2563EB"
            strokeWidth={2}
            dot={{ r: 3, fill: "#2563EB" }}
            activeDot={{ r: 5 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BenchmarkBarChart({ rows }: { rows: BenchmarkRow[] }) {
  if (!rows.length) {
    return (
      <div className="h-56 flex items-center justify-center text-sm text-slate-400 border border-dashed border-slate-200 rounded-xl bg-slate-50/50">
        No benchmark data available.
      </div>
    );
  }

  const data = rows.map((r) => ({
    ...r,
    label: r.runtime,
  }));

  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 16, left: -4, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" vertical={false} />
          <XAxis dataKey="label" stroke="#64748B" fontSize={11} tickLine={false} />
          <YAxis stroke="#64748B" fontSize={11} unit=" ms" tickLine={false} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number) => [`${val.toFixed(2)} ms`, "Mean Latency"]}
          />
          <Bar
            dataKey="mean_latency_ms"
            fill="#0F172A"
            radius={[6, 6, 0, 0]}
            maxBarSize={48}
            isAnimationActive={false}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function TelemetryChart({ history }: { history: DeviceMetric[] }) {
  const data = history.map((m) => ({
    time: formatTime(m.timestamp),
    cpu: m.cpu_percent,
    ram: m.memory_percent,
  }));

  if (!data.length) {
    return (
      <div className="h-56 flex items-center justify-center text-sm text-slate-400 border border-dashed border-slate-200 rounded-xl bg-slate-50/50 text-center px-4">
        No live telemetry stream yet. Start the edge runner to stream CPU &amp; RAM metrics.
      </div>
    );
  }

  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
          <XAxis dataKey="time" stroke="#64748B" fontSize={11} tickLine={false} />
          <YAxis stroke="#64748B" fontSize={11} domain={[0, 100]} unit="%" tickLine={false} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Line
            type="monotone"
            dataKey="cpu"
            name="CPU %"
            stroke="#2563EB"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="ram"
            name="RAM %"
            stroke="#059669"
            strokeWidth={2}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
