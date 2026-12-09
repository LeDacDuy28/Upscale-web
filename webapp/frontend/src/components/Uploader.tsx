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
      className={`rounded-xl border border-slate-700 p-3 ${
        dragging ? "bg-indigo-950/50" : "bg-slate-800"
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
        <p className="mb-2 truncate text-xs text-slate-300">
          {selected.file.name} · {selected.width}×{selected.height}
        </p>
      )}

      <button
        type="button"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
        className="rounded-full bg-slate-700 px-5 py-3 font-semibold text-white disabled:opacity-50"
      >
        {selected ? "Change Image" : "Select Image"}
      </button>
      <p className="mt-2 text-xs text-slate-400">
        PNG, JPG, WebP · Tối đa 20 MB
      </p>

      {IS_MOCK_MODE && MOCK_SAMPLES.length > 0 && (
        <div className="mt-3 border-t border-slate-700 pt-2.5">
          <p className="mb-1.5 text-xs font-medium text-indigo-300">
            Ảnh mẫu Mock Test:
          </p>
          <div className="grid grid-cols-2 gap-2">
            {MOCK_SAMPLES.map((sample) => (
              <button
                key={sample.id}
                type="button"
                disabled={disabled || loadingSampleId !== null}
                onClick={() => handleSelectMockSample(sample)}
                className="flex items-center gap-2 rounded-lg border border-slate-600 bg-slate-900 p-1.5 text-left text-xs text-slate-200 transition hover:border-indigo-400 hover:text-white disabled:opacity-50"
              >
                <img
                  src={sample.afterUrl}
                  alt={sample.label}
                  className="h-9 w-12 shrink-0 rounded object-cover"
                />
                <span className="line-clamp-2 leading-tight">
                  {loadingSampleId === sample.id ? "Đang tải..." : sample.label}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};