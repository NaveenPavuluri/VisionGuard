import type { InspectionStatus } from "@/lib/api";

const STYLES: Record<InspectionStatus, string> = {
  PASS: "bg-vg-passBg text-vg-passInk",
  DEFECT: "bg-vg-defectBg text-vg-defectInk",
  UNCERTAIN: "bg-vg-uncertainBg text-vg-uncertainInk",
};

const LABELS: Record<InspectionStatus, string> = {
  PASS: "PASS · GOOD",
  DEFECT: "DEFECT FOUND",
  UNCERTAIN: "NEEDS REVIEW",
};

export function StatusBadge({
  status,
  size = "sm",
  plain = true,
}: {
  status: InspectionStatus;
  size?: "sm" | "lg";
  plain?: boolean;
}) {
  const cls =
    size === "lg"
      ? "px-3 py-1 text-xs font-semibold tracking-wide"
      : "px-2.5 py-0.5 text-xs font-semibold tracking-wide";

  return (
    <span
      role="status"
      className={`inline-flex items-center rounded-full whitespace-nowrap font-body ${STYLES[status]} ${cls}`}
    >
      {plain ? LABELS[status] : status}
    </span>
  );
}
