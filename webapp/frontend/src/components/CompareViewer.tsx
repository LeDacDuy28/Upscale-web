import React, { useState } from "react";

interface CompareViewerProps {
  beforeUrl: string;
  afterUrl: string;
  outputFormat: string;
  processingTimeMs?: number | null;
}

export const CompareViewer: React.FC<CompareViewerProps> = ({
  beforeUrl,
  afterUrl,
  outputFormat,
  processingTimeMs,
}) => {
  const [split, setSplit] = useState(50);

  return (
    <div className="flex h-full min-h-0 flex-col rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex shrink-0 items-center justify-between gap-2">
        <div>
          <h2 className="font-semibold text-white">Before / After</h2>
          {processingTimeMs != null && (
            <p className="text-xs text-slate-400">
              Thời gian xử lý: {(processingTimeMs / 1000).toFixed(2)} giây
            </p>
          )}
        </div>
        <a
          href={afterUrl}
          download={`upscaled.${outputFormat}`}
          className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white"
        >
          Tải ảnh
        </a>
      </div>

      <div className="relative min-h-0 flex-1 overflow-hidden rounded-lg bg-slate-950">
        <img
          src={afterUrl}
          alt="Ảnh sau upscale"
          className="h-full w-full object-contain"
        />
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
        >
          <img
            src={beforeUrl}
            alt="Ảnh gốc"
            className="h-full w-full object-contain"
          />
        </div>
        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-indigo-400"
          style={{ left: `${split}%` }}
        />
      </div>

      <label className="mt-3 flex shrink-0 items-center gap-3 text-xs text-slate-400">
        <span>Ảnh gốc</span>
        <input
          type="range"
          min="0"
          max="100"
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