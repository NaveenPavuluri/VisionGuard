import type { InspectionStatus } from "@/lib/api";

const STYLES: Record<InspectionStatus, string> = {
  PASS: "bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20",
  DEFECT: "bg-rose-50 text-rose-700 ring-1 ring-inset ring-rose-600/20",
  UNCERTAIN: "bg-amber-50 text-amber-700 ring-1 ring-inset ring-amber-600/20",
};

const DOTS: Record<InspectionStatus, string> = {
  PASS: "bg-emerald-500",
  DEFECT: "bg-rose-500",
  UNCERTAIN: "bg-amber-500",
};

const LABELS: Record<InspectionStatus, string> = {
  PASS: "Pass",
  DEFECT: "Defect",
  UNCERTAIN: "Review",
};

export function StatusBadge({
  status,
  size = "sm",
}: {
  status: InspectionStatus;
  size?: "sm" | "lg";
}) {
  const sizeCls =
    size === "lg" ? "px-3 py-1 text-xs font-semibold" : "px-2.5 py-0.5 text-xs font-medium";

  return (
    <span
      role="status"
      className={`inline-flex items-center gap-1.5 rounded-full whitespace-nowrap ${STYLES[status]} ${sizeCls}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${DOTS[status]}`} />
      {LABELS[status]}
    </span>
  );
}
