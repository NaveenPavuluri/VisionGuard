"use client";

import type { InspectionStatus } from "@/lib/api";

interface ScoreMeterProps {
  score: number;
  threshold: number;
  uncertainLow: number;
  uncertainHigh: number;
  status: InspectionStatus;
}

export function ScoreMeter({
  score,
  threshold,
  uncertainLow,
  uncertainHigh,
  status,
}: ScoreMeterProps) {
  const maxScale = Math.max(threshold * 3.5, score * 1.15, uncertainHigh * 1.5, 0.08);
  const pct = (v: number) => Math.max(0, Math.min(100, (v / maxScale) * 100));

  const lowPct = pct(uncertainLow);
  const thrPct = pct(threshold);
  const highPct = pct(uncertainHigh);
  const markerPct = pct(score);

  const markerColor =
    status === "PASS"
      ? "bg-emerald-600"
      : status === "DEFECT"
        ? "bg-rose-600"
        : "bg-amber-600";

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-600">Anomaly Score</span>
        <div className="flex items-center gap-3 font-mono tabular-nums">
          <span className="text-slate-500">
            Cutoff <strong className="text-slate-800">{threshold.toFixed(4)}</strong>
          </span>
          <span className="font-semibold text-slate-900">{score.toFixed(4)}</span>
        </div>
      </div>

      <div className="relative h-2.5 w-full rounded-full overflow-hidden flex bg-slate-100">
        <div className="h-full bg-emerald-200" style={{ width: `${lowPct}%` }} />
        <div
          className="h-full bg-amber-200"
          style={{ width: `${Math.max(1.5, highPct - lowPct)}%` }}
        />
        <div className="h-full bg-rose-200 flex-1" />

        <div
          className="absolute top-0 bottom-0 w-0.5 bg-slate-800/80"
          style={{ left: `${thrPct}%` }}
          title={`Cutoff: ${threshold.toFixed(4)}`}
        />
        <div
          className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full border-2 border-white shadow ${markerColor}`}
          style={{ left: `${markerPct}%` }}
        />
      </div>

      <div className="flex items-center justify-between text-[11px] text-slate-400">
        <span>0.00 (Clean)</span>
        <span>Damaged</span>
      </div>
    </div>
  );
}
