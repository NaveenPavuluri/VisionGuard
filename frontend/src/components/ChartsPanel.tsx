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
  border: "1px solid #C4C5D7",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#0B1C30",
  boxShadow: "0 4px 12px rgba(11, 28, 48, 0.08)",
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
    latency: t.inference_ms,
    status: t.status,
  }));

  if (!data.length) {
    return (
      <div className="h-60 flex items-center justify-center text-sm text-vg-muted border border-dashed border-vg-border rounded-lg bg-vg-surfaceLow/40">
        Scan an item to see its damage score plotted against the cutoff line.
      </div>
    );
  }

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#E0E1F4" />
          <XAxis dataKey="id" stroke="#434655" fontSize={12} />
          <YAxis stroke="#434655" fontSize={12} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number) => [val.toFixed(4), "Damage Score"]}
          />
          {typeof threshold === "number" && (
            <ReferenceLine
              y={threshold}
              stroke="#B45309"
              strokeDasharray="5 5"
              label={{
                value: `Cutoff ${threshold.toFixed(4)} (above = defect)`,
                fill: "#78350F",
                fontSize: 11,
                position: "insideTopRight",
              }}
            />
          )}
          <Line
            type="monotone"
            dataKey="score"
            name="Damage Score"
            stroke="#0037B0"
            strokeWidth={2}
            dot={{ r: 4, fill: "#0037B0" }}
            activeDot={{ r: 5, fill: "#1D4ED8" }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BenchmarkBarChart({ rows }: { rows: BenchmarkRow[] }) {
  if (!rows.length) {
    return (
      <div className="h-56 flex items-center justify-center text-sm text-vg-muted border border-dashed border-vg-border rounded-lg bg-vg-surfaceLow/40">
        No speed comparison results found yet.
      </div>
    );
  }

  const data = rows.map((r) => ({
    ...r,
    friendly:
      r.runtime === "ONNX FP32"
        ? "Standard (FP32)"
        : r.runtime === "ONNX INT8"
          ? "Compact (INT8)"
          : "Original (PyTorch)",
  }));

  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 24, left: 4, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#E0E1F4" vertical={false} />
          <XAxis dataKey="friendly" stroke="#434655" fontSize={12} interval={0} />
          <YAxis stroke="#434655" fontSize={12} unit=" ms" width={56} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number) => [`${val.toFixed(2)} ms per image`, "Time (lower = faster)"]}
          />
          <Bar
            dataKey="mean_latency_ms"
            name="Time per Image (ms)"
            fill="#0037B0"
            radius={[6, 6, 0, 0]}
            maxBarSize={64}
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
      <div className="h-60 flex items-center justify-center text-sm text-vg-muted border border-dashed border-vg-border rounded-lg bg-vg-surfaceLow/40 px-4 text-center">
        No live laptop usage samples yet. Start the camera or edge runner to stream CPU &amp; memory graphs.
      </div>
    );
  }

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#E0E1F4" />
          <XAxis dataKey="time" stroke="#434655" fontSize={12} />
          <YAxis stroke="#434655" fontSize={12} domain={[0, 100]} unit="%" />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Line
            type="monotone"
            dataKey="cpu"
            name="CPU Usage %"
            stroke="#0037B0"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="ram"
            name="Memory (RAM) %"
            stroke="#006A61"
            strokeWidth={2}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
