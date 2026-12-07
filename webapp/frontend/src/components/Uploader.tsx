import React, { useEffect, useRef, useState } from "react";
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
    </div>
  );
};