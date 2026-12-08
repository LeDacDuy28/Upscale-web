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

  const handleModelChange = (modelId: string) => {
    onModelChange(modelId);

    const nextModel = models.find((model) => model.id === modelId);
    if (nextModel && !nextModel.scales.includes(scale)) {
      onScaleChange(nextModel.scales[0] ?? 4);
    }
  };

  return (
    <aside className="h-screen w-96 shrink-0 overflow-hidden border-r border-slate-800 bg-slate-900 px-5 pt-3 pb-5">
      <div className="space-y-5">
        <div className="space-y-3">
          <h2 className="text-xl font-bold text-white">Upscayl</h2>

          <label
            title="Batch Upscayl chưa được backend hỗ trợ"
            className="flex cursor-not-allowed items-center gap-3 text-slate-400"
          >
            <input
              type="checkbox"
              disabled
              aria-label="Batch Upscayl chưa khả dụng"
              className="peer sr-only"
            />
            <span className="relative h-7 w-14 rounded-full border border-slate-500 bg-slate-800 after:absolute after:left-1 after:top-1 after:h-5 after:w-5 after:rounded-full after:bg-slate-400" />
            <span>Batch Upscayl</span>
          </label>
        </div>

        <section>
          <h3 className="mb-3 text-lg font-semibold">Step 1</h3>
          <Uploader
            selected={imageMeta}
            disabled={disabled}
            onSelect={onImageSelect}
            onError={onError}
          />
        </section>

        <section className="space-y-3">
          <h3 className="text-lg font-semibold">Step 2</h3>

          <label
            htmlFor="model"
            className="block text-sm text-slate-300"
          >
            Select AI Model
          </label>
          <select
            id="model"
            value={currentModel ? selectedModel : ""}
            disabled={disabled || models.length === 0}
            onChange={(event) => handleModelChange(event.target.value)}
            className="w-full rounded-full border border-slate-700 bg-slate-700 px-4 py-3 font-semibold text-white disabled:opacity-50"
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

          <label
            title="Double Upscayl chưa được backend hỗ trợ"
            className="flex cursor-not-allowed items-center gap-3 text-slate-500"
          >
            <input type="checkbox" disabled />
            <span>Double Upscayl</span>
          </label>

          <div className="grid grid-cols-2 gap-3">
            <fieldset>
              <legend className="mb-2 text-sm text-slate-300">
                Image Scale
              </legend>
              <div className="flex gap-2">
                {scales.map((option) => (
                  <button
                    key={option}
                    type="button"
                    disabled={disabled || !currentModel}
                    aria-pressed={scale === option}
                    onClick={() => onScaleChange(option)}
                    className={`flex-1 rounded-lg border px-3 py-2 font-medium disabled:opacity-50 ${
                      scale === option
                        ? "border-indigo-500 bg-indigo-600 text-white"
                        : "border-slate-700 bg-slate-950 text-slate-200"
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
                className="mb-2 block text-sm text-slate-300"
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
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-2 text-sm text-white disabled:opacity-50"
              >
                <option value="png">PNG (Lossless / Alpha)</option>
                <option value="jpg">JPG</option>
                <option value="webp">WebP</option>
              </select>
            </div>
          </div>
        </section>

        <section className="space-y-3">
          <h3 className="text-lg font-semibold">Step 3</h3>
          
          <button
            type="button"
            disabled
            title="Chọn thư mục lưu chưa được hỗ trợ trên web"
            className="rounded-full bg-slate-700 px-5 py-3 font-semibold text-slate-400"
          >
            Set Output Folder
          </button>
        </section>

        <section className="space-y-3">
          <h3 className="text-lg font-semibold">Step 4</h3>
          <button
            type="button"
            disabled={disabled || !imageMeta || !currentModel}
            onClick={onSubmit}
            className="rounded-full bg-indigo-600 px-5 py-3 font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            Upscayl 🚀
          </button>
        </section>
      </div>
    </aside>
  );
}