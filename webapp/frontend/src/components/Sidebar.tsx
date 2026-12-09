import { Uploader } from "./Uploader";
import type {
  ModelOption,
  OutputFormat,
  SelectedImageMeta,
} from "../types/api";

interface SidebarProps {
  models: ModelOption[];
  selectedModel: string;
  scale: number;
  format: OutputFormat;
  imageMeta: SelectedImageMeta | null;
  disabled: boolean;
  onModelChange: (id: string) => void;
  onScaleChange: (scale: number) => void;
  onFormatChange: (format: OutputFormat) => void;
  onImageSelect: (meta: SelectedImageMeta) => void;
  onError: (message: string) => void;
  onSubmit: () => void;
}

export function Sidebar({
  models,
  selectedModel,
  scale,
  format,
  imageMeta,
  disabled,
  onModelChange,
  onScaleChange,
  onFormatChange,
  onImageSelect,
  onError,
  onSubmit,
}: SidebarProps) {
  const currentModel = models.find((model) => model.id === selectedModel);
  const scales = currentModel?.scales ?? [2, 4];
  const sourceSize = imageMeta ? `${imageMeta.width}×${imageMeta.height}` : null;
  const targetSize = imageMeta
    ? `${imageMeta.width * scale}×${imageMeta.height * scale}`
    : null;

  const handleModelChange = (modelId: string) => {
    onModelChange(modelId);

    const nextModel = models.find((model) => model.id === modelId);
    if (nextModel && !nextModel.scales.includes(scale)) {
      onScaleChange(nextModel.scales[0] ?? 4);
    }
  };

  return (
    <aside className="w-full shrink-0 border-b border-slate-800 bg-slate-900 px-5 py-4 md:h-screen md:w-96 md:overflow-y-auto md:border-r md:border-b-0">
      <div className="space-y-5">
        <div className="border-b border-slate-800 pb-3">
          <h2 className="text-lg font-bold text-white">Real-ESRGAN KD</h2>
          <p className="text-xs text-slate-400">
            Nâng cấp độ phân giải ảnh
          </p>
        </div>

        <section className="space-y-2">
          <h3 className="text-sm font-semibold text-slate-200">
            1. Chọn ảnh
          </h3>
          <Uploader
            selected={imageMeta}
            disabled={disabled}
            onSelect={onImageSelect}
            onError={onError}
          />
        </section>

        <section className="space-y-3">
          <h3 className="text-sm font-semibold text-slate-200">
            2. Cấu hình Upscale
          </h3>

          <div>
            <label
              htmlFor="model"
              className="mb-1.5 block text-xs font-medium text-slate-300"
            >
              AI Model
            </label>
            <select
              id="model"
              value={currentModel ? selectedModel : ""}
              disabled={disabled || models.length === 0}
              onChange={(event) => handleModelChange(event.target.value)}
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white outline-none focus:border-indigo-500 disabled:opacity-50"
            >
              {models.length === 0 ? (
                <option value="">Đang tải model…</option>
              ) : (
                models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name}
                  </option>
                ))
              )}
            </select>
            {currentModel?.description && (
              <p className="mt-1.5 text-xs text-slate-400">
                {currentModel.description}
              </p>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <fieldset>
              <legend className="mb-1.5 text-xs font-medium text-slate-300">
                Image Scale
              </legend>
              <div className="flex gap-1.5">
                {scales.map((option) => (
                  <button
                    key={option}
                    type="button"
                    disabled={disabled || !currentModel}
                    aria-pressed={scale === option}
                    onClick={() => onScaleChange(option)}
                    className={`flex-1 rounded-md border px-3 py-2 text-xs font-semibold transition-colors disabled:opacity-50 ${
                      scale === option
                        ? "border-indigo-500 bg-indigo-600 text-white"
                        : "border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500 hover:text-white"
                    }`}
                  >
                    {option}x
                  </button>
                ))}
              </div>
            </fieldset>

            <div>
              <label
                htmlFor="output-format"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Output Format
              </label>
              <select
                id="output-format"
                value={format}
                disabled={disabled}
                onChange={(event) =>
                  onFormatChange(event.target.value as OutputFormat)
                }
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs font-medium text-white outline-none focus:border-indigo-500 disabled:opacity-50"
              >
                <option value="png">PNG (Lossless)</option>
                <option value="jpg">JPG</option>
                <option value="webp">WebP</option>
              </select>
            </div>
          </div>

          <div className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-300">
            <span>Độ phân giải</span>
            <span className="font-mono font-semibold text-indigo-400">
              {sourceSize && targetSize ? `${sourceSize} → ${targetSize} px` : "—"}
            </span>
          </div>
        </section>

        <section className="space-y-2">
          <h3 className="text-sm font-semibold text-slate-200">
            3. Xử lý
          </h3>
          <button
            type="button"
            disabled={disabled || !imageMeta || !currentModel}
            onClick={onSubmit}
            className="w-full rounded-md bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {disabled ? "Đang xử lý..." : "Upscayl 🚀"}
          </button>
        </section>
      </div>
    </aside>
  );
}
