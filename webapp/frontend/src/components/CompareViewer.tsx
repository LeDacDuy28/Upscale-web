import React, { useRef, useState } from "react";

interface CompareViewerProps {
  beforeUrl: string;
  afterUrl: string;
  outputFormat: string;
  processingTimeMs?: number | null;
}

const ZOOM_LEVELS = [1, 2, 4] as const;

export const CompareViewer: React.FC<CompareViewerProps> = ({
  beforeUrl,
  afterUrl,
  outputFormat,
  processingTimeMs,
}) => {
  const [split, setSplit] = useState(50);
  const [zoom, setZoom] = useState<number>(1);
  const [isDragging, setIsDragging] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);

  const updateSplitFromPointer = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(Math.max(0, Math.min(100, Math.round(pct * 10) / 10)));
  };

  return (
    <div className="flex h-full min-h-0 flex-col rounded-lg border border-slate-800 bg-slate-900 p-4">
      <div className="mb-3 flex shrink-0 flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-white">
            Before / After
          </h2>
          {processingTimeMs != null && (
            <p className="text-xs text-slate-400">
              Thời gian xử lý: {(processingTimeMs / 1000).toFixed(2)} giây
            </p>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div
            role="group"
            aria-label="Mức phóng đại xem chi tiết"
            className="flex items-center rounded-md border border-slate-700 bg-slate-950 p-0.5 text-xs"
          >
            {ZOOM_LEVELS.map((level) => (
              <button
                key={level}
                type="button"
                aria-pressed={zoom === level}
                onClick={() => setZoom(level)}
                className={`rounded-sm px-2.5 py-1 font-medium transition-colors ${
                  zoom === level
                    ? "bg-indigo-600 text-white"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                {level}x
              </button>
            ))}
          </div>

          <a
            href={afterUrl}
            download={`upscaled.${outputFormat}`}
            className="rounded-md bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-emerald-500"
          >
            Tải ảnh
          </a>
        </div>
      </div>

      <div className="relative min-h-0 flex-1 overflow-auto rounded-md border border-slate-800 bg-slate-950">
        <span className="pointer-events-none absolute top-2.5 left-2.5 z-10 rounded-sm bg-slate-900/85 px-2 py-0.5 text-[11px] font-medium text-slate-200">
          Before
        </span>
        <span className="pointer-events-none absolute top-2.5 right-2.5 z-10 rounded-sm bg-slate-900/85 px-2 py-0.5 text-[11px] font-medium text-indigo-300">
          After
        </span>

        <div
          ref={stageRef}
          onPointerDown={(event) => {
            setIsDragging(true);
            event.currentTarget.setPointerCapture(event.pointerId);
            updateSplitFromPointer(event.clientX);
          }}
          onPointerMove={(event) => {
            if (isDragging) updateSplitFromPointer(event.clientX);
          }}
          onPointerUp={() => setIsDragging(false)}
          onPointerCancel={() => setIsDragging(false)}
          className="relative min-h-full min-w-full cursor-ew-resize select-none"
          style={{ width: `${zoom * 100}%`, height: `${zoom * 100}%` }}
        >
          <img
            src={afterUrl}
            alt="Ảnh sau upscale"
            draggable={false}
            className="h-full w-full object-contain"
          />
          <div
            className="absolute inset-0 overflow-hidden"
            style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
          >
            <img
              src={beforeUrl}
              alt="Ảnh gốc"
              draggable={false}
              className="h-full w-full object-contain"
            />
          </div>

          <div
            className="pointer-events-none absolute inset-y-0 w-0.5 bg-white/90"
            style={{ left: `${split}%` }}
          >
            <div className="absolute top-1/2 left-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/60 bg-slate-900/90 text-[11px] font-bold text-white shadow-md">
              ⟨⟩
            </div>
          </div>
        </div>
      </div>

      <label className="mt-3 flex shrink-0 items-center gap-3 text-xs text-slate-400">
        <span>Ảnh gốc</span>
        <input
          type="range"
          min="0"
          max="100"
          step="0.5"
          value={split}
          aria-label="Điều chỉnh vùng so sánh ảnh trước và sau"
          onChange={(event) => setSplit(Number(event.target.value))}
          className="flex-1 accent-indigo-500"
        />
        <span>Sau upscale</span>
      </label>
    </div>
  );
};
