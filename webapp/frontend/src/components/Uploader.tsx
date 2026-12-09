import React, { useEffect, useRef, useState } from "react";
import { IS_MOCK_MODE, MOCK_SAMPLES, type MockSample } from "../mock/samples";
import type { SelectedImageMeta } from "../types/api";

interface UploaderProps {
  selected: SelectedImageMeta | null;
  disabled?: boolean;
  onSelect: (meta: SelectedImageMeta) => void;
  onError: (message: string) => void;
}

const MAX_FILE_BYTES = 20 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

export const Uploader: React.FC<UploaderProps> = ({
  selected,
  disabled = false,
  onSelect,
  onError,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);

  useEffect(() => {
    const previewUrl = selected?.previewUrl;
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [selected?.previewUrl]);

  const handleFile = (file: File) => {
    if (!ALLOWED_TYPES.has(file.type)) {
      onError("Định dạng không hợp lệ. Chọn PNG, JPG hoặc WebP.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      onError("Ảnh vượt quá giới hạn 20 MB.");
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    const image = new Image();

    image.onload = () => {
      if (Math.max(image.width, image.height) > 4096) {
        URL.revokeObjectURL(previewUrl);
        onError("Ảnh vượt quá giới hạn 4096 px.");
        return;
      }

      onError("");
      onSelect({
        file,
        previewUrl,
        width: image.width,
        height: image.height,
      });
    };

    image.onerror = () => {
      URL.revokeObjectURL(previewUrl);
      onError("Không thể đọc ảnh.");
    };

    image.src = previewUrl;
  };

  const handleSelectMockSample = async (sample: MockSample) => {
    if (disabled || loadingSampleId) return;
    setLoadingSampleId(sample.id);
    try {
      const res = await fetch(sample.beforeUrl);
      if (!res.ok) throw new Error("Không tải được ảnh mẫu mock.");
      const blob = await res.blob();
      const mime = blob.type || "image/png";
      const file = new File([blob], sample.fileName, { type: mime });
      handleFile(file);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Không tải được ảnh mẫu mock.");
    } finally {
      setLoadingSampleId(null);
    }
  };

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        if (disabled) return;

        const file = event.dataTransfer.files?.[0];
        if (file) handleFile(file);
      }}
      className={`rounded-lg border p-3 transition-colors ${
        dragging
          ? "border-indigo-500 bg-indigo-950/40"
          : "border-slate-700 bg-slate-800/70"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        tabIndex={-1}
        aria-label="Chọn ảnh"
        className="sr-only"
        disabled={disabled}
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) handleFile(file);
          event.currentTarget.value = "";
        }}
      />

      {selected && (
        <div className="mb-2.5 flex items-center justify-between gap-2 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200">
          <span className="truncate font-medium">{selected.file.name}</span>
          <span className="shrink-0 font-mono text-slate-400">
            {selected.width}×{selected.height}
          </span>
        </div>
      )}

      <button
        type="button"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
        className="w-full rounded-md border border-slate-600 bg-slate-700 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-slate-600 disabled:opacity-50"
      >
        {selected ? "Đổi ảnh khác" : "Chọn hoặc kéo thả ảnh"}
      </button>

      <p className="mt-2 text-xs text-slate-400">
        PNG, JPG, WebP · Tối đa 20 MB · 4096 px
      </p>

      {IS_MOCK_MODE && MOCK_SAMPLES.length > 0 && (
        <div className="mt-3 border-t border-slate-700 pt-2.5">
          <p className="mb-2 text-xs font-medium text-slate-300">
            Ảnh mẫu Mock Test
          </p>
          <div className="grid grid-cols-2 gap-2">
            {MOCK_SAMPLES.map((sample) => {
              const isActive = selected?.file.name === sample.fileName;
              return (
                <button
                  key={sample.id}
                  type="button"
                  disabled={disabled || loadingSampleId !== null}
                  onClick={() => handleSelectMockSample(sample)}
                  className={`flex items-center gap-2 rounded-md border p-1.5 text-left text-xs transition-colors disabled:opacity-50 ${
                    isActive
                      ? "border-indigo-500 bg-indigo-950/60 text-white"
                      : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500 hover:text-white"
                  }`}
                >
                  <img
                    src={sample.afterUrl}
                    alt={sample.label}
                    className="h-9 w-12 shrink-0 rounded-sm object-cover"
                  />
                  <span className="line-clamp-2 leading-tight">
                    {loadingSampleId === sample.id ? "Đang tải..." : sample.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
