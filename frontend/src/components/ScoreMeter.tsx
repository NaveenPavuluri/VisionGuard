"use client";

import type { InspectionStatus } from "@/lib/api";

interface ScoreMeterProps {
  score: number;
  threshold: number;
  uncertainLow: number;
  uncertainHigh: number;
  status: InspectionStatus;
}

/**
 * Simple visual Good -> Borderline -> Defect meter so anyone can understand
 * where an item's anomaly score sits relative to the cutoff limit.
 */
export function ScoreMeter({
  score,
  threshold,
  uncertainLow,
  uncertainHigh,
  status,
}: ScoreMeterProps) {
  // Choose a comfortable display scale so both low PASS scores and high DEFECT scores read clearly
  const maxScale = Math.max(threshold * 4, score * 1.15, uncertainHigh * 1.6, 0.08);
  const clampPct = (v: number) => Math.max(0, Math.min(100, (v / maxScale) * 100));

  const lowPct = clampPct(uncertainLow);
  const thrPct = clampPct(threshold);
  const highPct = clampPct(uncertainHigh);
  const markerPct = clampPct(score);

  const ratio = threshold > 0 ? score / threshold : 0;
  let plainSummary = "";
  if (status === "PASS") {
    const pctBelow = Math.max(0, Math.round((1 - ratio) * 100));
    plainSummary = `Clean item — score is ${pctBelow}% below the cutoff limit.`;
  } else if (status === "DEFECT") {
    const mult = ratio.toFixed(1);
    plainSummary = `Defect flagged — score is ${mult}× the cutoff limit. Inspect the red area above.`;
  } else {
    plainSummary = `Borderline — score is very close to the cutoff limit. Check this item by eye.`;
  }

  return (
    <div className="rounded-lg bg-vg-surfaceLow/60 border border-vg-border/60 p-4 space-y-2.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-xs font-semibold text-vg-ink">
          How close is this item to being defective?{" "}
          <span className="font-normal text-vg-muted">(Left = Good · Right = Damaged)</span>
        </div>
        <div className="text-xs font-medium text-vg-muted">
          Cutoff limit:{" "}
          <span className="font-mono font-bold text-vg-ink tabular-nums">
            {threshold.toFixed(4)}
          </span>
        </div>
      </div>

      {/* Track */}
      <div className="relative pt-5 pb-1">
        {/* Marker pin for this item */}
        <div
          className="absolute top-0 -translate-x-1/2 flex flex-col items-center z-10"
          style={{ left: `${markerPct}%` }}
        >
          <span
            className={`text-[11px] font-mono font-bold px-1.5 py-0.5 rounded shadow-sm whitespace-nowrap ${
              status === "PASS"
                ? "bg-vg-pass text-white"
                : status === "DEFECT"
                  ? "bg-vg-defect text-white"
                  : "bg-vg-uncertain text-white"
            }`}
          >
            {score.toFixed(4)}
          </span>
        </div>

        {/* Colored zones */}
        <div className="relative h-3.5 w-full rounded-full overflow-hidden flex border border-vg-border/60 bg-white">
          <div
            className="h-full bg-emerald-200"
            style={{ width: `${lowPct}%` }}
            title="Good / Safe zone"
          />
          <div
            className="h-full bg-amber-300"
            style={{ width: `${Math.max(2, highPct - lowPct)}%` }}
            title="Borderline / Review zone"
          />
          <div
            className="h-full bg-rose-300 flex-1"
            title="Defect zone"
          />

          {/* Vertical cutoff tick */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-vg-ink"
            style={{ left: `${thrPct}%` }}
            title={`Cutoff limit: ${threshold.toFixed(4)}`}
          />
          {/* Item position dot */}
          <div
            className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full border-2 border-white shadow ${
              status === "PASS"
                ? "bg-vg-pass"
                : status === "DEFECT"
                  ? "bg-vg-defect"
                  : "bg-vg-uncertain"
            }`}
            style={{ left: `${markerPct}%` }}
          />
        </div>

        <div className="flex items-center justify-between text-[11px] text-vg-muted mt-1">
          <span className="text-vg-passInk font-medium">0 — Clean</span>
          <span>
            Borderline: {uncertainLow.toFixed(3)}–{uncertainHigh.toFixed(3)}
          </span>
          <span className="text-vg-defectInk font-medium">Damaged</span>
        </div>
      </div>

      <p
        className={`text-xs font-medium ${
          status === "PASS"
            ? "text-vg-passInk"
            : status === "DEFECT"
              ? "text-vg-defectInk"
              : "text-vg-uncertainInk"
        }`}
      >
        {plainSummary}
      </p>
    </div>
  );
}

export function HeatmapLegend() {
  return (
    <div className="flex items-center justify-between gap-3 text-[11px] text-vg-muted pt-1">
      <div className="flex items-center gap-2 flex-1">
        <span className="whitespace-nowrap font-medium text-blue-700">Blue: Normal</span>
        <div
          className="h-2 flex-1 rounded-full"
          style={{
            background:
              "linear-gradient(90deg, #1d4ed8 0%, #06b6d4 35%, #facc15 68%, #dc2626 100%)",
          }}
        />
        <span className="whitespace-nowrap font-medium text-red-700">Red: Likely Defect</span>
      </div>
    </div>
  );
}
