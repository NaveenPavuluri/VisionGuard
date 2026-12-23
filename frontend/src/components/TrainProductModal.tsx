"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, Check, Loader2, Plus, Trash2, X } from "lucide-react";
import { API_BASE } from "@/lib/api";

interface CapturedFrame {
  id: string;
  blob: Blob;
  previewUrl: string;
}

export function TrainProductModal({
  open,
  onClose,
  onTrained,
}: {
  open: boolean;
  onClose: () => void;
  onTrained: () => Promise<void>;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [productName, setProductName] = useState("");
  const [frames, setFrames] = useState<CapturedFrame[]>([]);
  const [autoCapturing, setAutoCapturing] = useState(false);
  const [training, setTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, []);

  useEffect(() => {
    if (!open) {
      stopCamera();
      return;
    }
    let cancelled = false;
    (async () => {
      setError(null);
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Camera access failed. Check browser permissions."
        );
      }
    })();

    return () => {
      cancelled = true;
      stopCamera();
    };
  }, [open, stopCamera]);

  const captureOne = useCallback(async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2 || video.videoWidth === 0) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.92)
    );
    if (!blob) return;
    const previewUrl = URL.createObjectURL(blob);
    setFrames((prev) => [
      ...prev,
      { id: `${Date.now()}-${Math.random()}`, blob, previewUrl },
    ]);
  }, []);

  const handleAutoCapture = async () => {
    setAutoCapturing(true);
    for (let i = 0; i < 6; i++) {
      await captureOne();
      if (i < 5) await new Promise((r) => setTimeout(r, 450));
    }
    setAutoCapturing(false);
  };

  const handleTrain = async () => {
    if (!productName.trim()) {
      setError("Enter a product name (e.g. PCB, Screw, Metal Bracket).");
      return;
    }
    if (frames.length < 3) {
      setError("Capture at least 3 good (defect-free) frames first.");
      return;
    }
    setTraining(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("product_name", productName.trim());
      frames.forEach((f, idx) => {
        form.append("files", f.blob, `normal-${idx}.jpg`);
      });
      const res = await fetch(`${API_BASE}/products/train`, {
        method: "POST",
        body: form,
      });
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
      await onTrained();
      frames.forEach((f) => URL.revokeObjectURL(f.previewUrl));
      setFrames([]);
      setProductName("");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Training failed.");
    } finally {
      setTraining(false);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-sm p-4">
      <canvas ref={canvasRef} className="hidden" />
      <div className="w-full max-w-xl rounded-2xl border border-slate-200 bg-white shadow-xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Train New Industrial Product
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Show a defect-free item to the camera so VisionGuard learns what &ldquo;good&rdquo; looks like.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Product Name
            </label>
            <input
              type="text"
              value={productName}
              onChange={(e) => setProductName(e.target.value)}
              placeholder="e.g. PCB Board, Metal Gear, Capsule, Cable"
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
            />
          </div>

          <div className="relative aspect-video w-full overflow-hidden rounded-xl bg-slate-950 border border-slate-200">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="h-full w-full object-cover"
            />
            <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between gap-2">
              <span className="rounded-md bg-slate-900/75 px-2.5 py-1 text-[11px] font-medium text-white">
                {frames.length} normal frames captured (min 3, recommended 6+)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={autoCapturing || training}
                  onClick={captureOne}
                  className="inline-flex items-center gap-1 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-slate-900 shadow hover:bg-slate-100 disabled:opacity-50"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Capture
                </button>
                <button
                  type="button"
                  disabled={autoCapturing || training}
                  onClick={handleAutoCapture}
                  className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white shadow hover:bg-slate-800 disabled:opacity-50"
                >
                  <Camera className="h-3.5 w-3.5" />
                  {autoCapturing ? "Capturing..." : "Auto 6×"}
                </button>
              </div>
            </div>
          </div>

          {frames.length > 0 && (
            <div className="flex items-center gap-2 overflow-x-auto pb-1">
              {frames.map((f, idx) => (
                <div
                  key={f.id}
                  className="relative h-14 w-14 shrink-0 rounded-lg overflow-hidden border border-slate-200 group"
                >
                  <img
                    src={f.previewUrl}
                    alt={`Normal frame ${idx + 1}`}
                    className="h-full w-full object-cover"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      URL.revokeObjectURL(f.previewUrl);
                      setFrames((prev) => prev.filter((x) => x.id !== f.id));
                    }}
                    className="absolute inset-0 bg-slate-900/60 text-white opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {error}
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 px-5 py-3.5 border-t border-slate-100 bg-slate-50">
          <button
            type="button"
            disabled={training}
            onClick={onClose}
            className="rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={training || frames.length < 3 || !productName.trim()}
            onClick={handleTrain}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {training ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Training ViT Model...
              </>
            ) : (
              <>
                <Check className="h-3.5 w-3.5" />
                Train &amp; Activate
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
