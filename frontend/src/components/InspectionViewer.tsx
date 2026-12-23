"use client";

import { AlertTriangle, CheckCircle2, HelpCircle, ScanSearch } from "lucide-react";
import { StatusBadge } from "@/components/StatusBadge";
import { ScoreMeter } from "@/components/ScoreMeter";
import {
  formatTime,
  fullImageUrl,
  type InspectionRecord,
  type InspectionStatus,
} from "@/lib/api";

const VERDICT_META: Record<
  InspectionStatus,
  { title: string; icon: typeof CheckCircle2; accent: string }
> = {
  PASS: {
    title: "No Defect Detected",
    icon: CheckCircle2,
    accent: "text-emerald-600",
  },
  DEFECT: {
    title: "Defect Detected",
    icon: AlertTriangle,
    accent: "text-rose-600",
  },
  UNCERTAIN: {
    title: "Needs Manual Review",
    icon: HelpCircle,
    accent: "text-amber-600",
  },
};

export function InspectionViewer({
  record,
}: {
  record: InspectionRecord | null;
}) {
  if (!record) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-8 shadow-sm flex flex-col items-center justify-center text-center min-h-[380px]">
        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-slate-100 text-slate-500">
          <ScanSearch className="h-5 w-5" />
        </div>
        <h2 className="text-sm font-semibold text-slate-900">
          Waiting for first frame
        </h2>
        <p className="mt-1 text-xs text-slate-500 max-w-xs">
          Start the live camera stream on the left to see real-time defect heatmaps and scores here.
        </p>
      </div>
    );
  }

  const verdict = VERDICT_META[record.status];
  const VerdictIcon = verdict.icon;

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-4">
      {/* Verdict Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
        <div className="flex items-center gap-2 min-w-0">
          <VerdictIcon className={`h-5 w-5 shrink-0 ${verdict.accent}`} />
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-slate-900 truncate">
                {verdict.title}
              </h2>
              <StatusBadge status={record.status} />
            </div>
            <p className="text-[11px] text-slate-400 truncate mt-0.5">
              {record.inspection_id} · {formatTime(record.timestamp)}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <div className="text-right">
            <span className="block text-[10px] text-slate-400">Confidence</span>
            <span className="font-mono font-semibold text-slate-800">
              {Math.round(record.confidence * 100)}%
            </span>
          </div>
          <div className="text-right">
            <span className="block text-[10px] text-slate-400">Speed</span>
            <span className="font-mono font-semibold text-slate-800">
              {record.inference_ms.toFixed(1)} ms
            </span>
          </div>
        </div>
      </div>

      {/* Anomaly Heatmap */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-slate-600">AI Defect Heatmap</span>
          <span className="text-[11px] text-slate-400">Red = likely defect</span>
        </div>
        <div className="aspect-[4/3] w-full rounded-xl bg-slate-100 border border-slate-200/80 overflow-hidden flex items-center justify-center">
          <img
            src={fullImageUrl(record.heatmap_url)}
            alt={`Heatmap ${record.inspection_id}`}
            className="h-full w-full object-contain"
          />
        </div>
      </div>

      {/* Score Meter */}
      <div className="pt-2 border-t border-slate-100">
        <ScoreMeter
          score={record.anomaly_score}
          threshold={record.threshold}
          uncertainLow={record.uncertain_low}
          uncertainHigh={record.uncertain_high}
          status={record.status}
        />
      </div>
    </div>
  );
}
