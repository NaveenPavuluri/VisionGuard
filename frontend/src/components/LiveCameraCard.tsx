"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Aperture } from "lucide-react";

interface LiveCameraCardProps {
  streaming: boolean;
  intervalSec: number;
  inspecting: boolean;
  onToggleStream: (next: boolean) => void;
  onIntervalChange: (sec: number) => void;
  onCaptureFrame: (blob: Blob) => Promise<void>;
}

export function LiveCameraCard({
  streaming,
  intervalSec,
  inspecting,
  onToggleStream,
  onIntervalChange,
  onCaptureFrame,
}: LiveCameraCardProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef(false);

  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [cameraError, setCameraError] = useState<string | null>(null);

  const stopTracks = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startCamera = useCallback(
    async (deviceId?: string) => {
      setCameraError(null);
      stopTracks();
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera access is not supported in this browser.");
        }
        const constraints: MediaStreamConstraints = {
          video: deviceId
            ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
            : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        const allDevices = await navigator.mediaDevices.enumerateDevices();
        const cams = allDevices.filter((d) => d.kind === "videoinput");
        setDevices(cams);
        if (!deviceId && cams[0]?.deviceId) {
          setSelectedDeviceId(cams[0].deviceId);
        }
      } catch (err) {
        onToggleStream(false);
        setCameraError(
          err instanceof Error
            ? err.message
            : "Unable to access camera. Check browser permissions."
        );
      }
    },
    [onToggleStream, stopTracks]
  );

  useEffect(() => {
    if (streaming) {
      startCamera(selectedDeviceId || undefined);
    } else {
      stopTracks();
    }
    return () => {
      stopTracks();
    };
  }, [streaming, selectedDeviceId, startCamera, stopTracks]);

  const captureAndSend = useCallback(async () => {
    if (inFlightRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2 || video.videoWidth === 0) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    inFlightRef.current = true;
    try {
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), "image/jpeg", 0.92)
      );
      if (blob) {
        await onCaptureFrame(blob);
      }
    } finally {
      inFlightRef.current = false;
    }
  }, [onCaptureFrame]);

  useEffect(() => {
    if (!streaming) return;
    const kickoff = setTimeout(() => {
      captureAndSend();
    }, 600);
    const timer = setInterval(() => {
      captureAndSend();
    }, intervalSec * 1000);
    return () => {
      clearTimeout(kickoff);
      clearInterval(timer);
    };
  }, [streaming, intervalSec, captureAndSend]);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
      <canvas ref={canvasRef} className="hidden" />

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-sm font-semibold text-slate-900">Live Camera</span>
          {streaming && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
              <span className="h-1.5 w-1.5 rounded-full bg-rose-500 animate-pulse" />
              Live
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {devices.length > 1 && streaming && (
            <select
              aria-label="Select camera"
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-700 max-w-[150px]"
            >
              {devices.map((d, i) => (
                <option key={d.deviceId || i} value={d.deviceId}>
                  {d.label || `Camera ${i + 1}`}
                </option>
              ))}
            </select>
          )}

          <select
            aria-label="Scan interval"
            value={intervalSec}
            onChange={(e) => onIntervalChange(Number(e.target.value))}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-700"
          >
            <option value={1}>Every 1s</option>
            <option value={2}>Every 2s</option>
            <option value={3}>Every 3s</option>
            <option value={5}>Every 5s</option>
          </select>

          {streaming && (
            <button
              type="button"
              disabled={inspecting}
              onClick={captureAndSend}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <Aperture className="h-3.5 w-3.5" />
              Scan Now
            </button>
          )}
        </div>
      </div>

      {/* Video Viewport */}
      <div className="relative aspect-[4/3] w-full overflow-hidden rounded-xl bg-slate-950 border border-slate-200 flex items-center justify-center">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={`h-full w-full object-cover ${streaming ? "block" : "hidden"}`}
        />

        {!streaming && (
          <div className="flex flex-col items-center justify-center p-6 text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-slate-800 text-slate-300">
              <Camera className="h-5 w-5" />
            </div>
            <p className="text-sm font-medium text-white">
              Camera stream is off
            </p>
            <p className="mt-1 text-xs text-slate-400 max-w-xs">
              Start the built-in live stream to inspect items continuously in real time.
            </p>
            <button
              type="button"
              onClick={() => onToggleStream(true)}
              className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-white px-4 py-2 text-xs font-semibold text-slate-900 hover:bg-slate-100"
            >
              <Camera className="h-3.5 w-3.5" />
              Start Live Stream
            </button>
          </div>
        )}

        {streaming && (
          <button
            type="button"
            onClick={() => onToggleStream(false)}
            className="absolute bottom-3 right-3 inline-flex items-center gap-1.5 rounded-lg bg-slate-900/80 backdrop-blur px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-900"
          >
            <CameraOff className="h-3.5 w-3.5" />
            Stop
          </button>
        )}
      </div>

      {cameraError && (
        <div className="rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700 border border-rose-200">
          {cameraError}
        </div>
      )}
    </div>
  );
}
