import { useEffect, useState } from "react";
import {
  fetchHealth,
  fetchJobStatus,
  fetchModels,
  getJobResultUrl,
  submitUpscaleJob,
} from "./api/client";
import { AboutModel } from "./components/AboutModel";
import { CompareViewer } from "./components/CompareViewer";
import { JobProgress } from "./components/JobProgress";
import { Sidebar } from "./components/Sidebar";
import type {
  HealthStatus,
  JobInfo,
  ModelOption,
  OutputFormat,
  SelectedImageMeta,
} from "./types/api";

export default function App() {
  const [models, setModels] = useState<ModelOption[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState("");
  const [scale, setScale] = useState(4);
  const [format, setFormat] = useState<OutputFormat>("png");
  const [imageMeta, setImageMeta] = useState<SelectedImageMeta | null>(null);
  const [error, setError] = useState("");
  const [activeJob, setActiveJob] = useState<JobInfo | null>(null);
  const [showAbout, setShowAbout] = useState(false);

  useEffect(() => {
    fetchModels()
      .then((availableModels) => {
        setModels(availableModels);
        if (availableModels[0]) {
          setSelectedModel(availableModels[0].id);
          setScale(availableModels[0].scales[0] ?? 4);
        }
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Không tải được model.");
      });

    fetchHealth()
      .then(setHealth)
      .catch(() => {
        // Health status không bắt buộc để gửi job.
      });
  }, []);

  const jobId = activeJob?.job_id;
  const jobStatus = activeJob?.status;

  useEffect(() => {
    if (!jobId || jobStatus === "done" || jobStatus === "failed") {
      return;
    }

    let stopped = false;
    let consecutiveErrors = 0;

    const poll = async () => {
      try {
        const nextJob = await fetchJobStatus(jobId);
        consecutiveErrors = 0;
        if (!stopped) setActiveJob(nextJob);
      } catch (err) {
        consecutiveErrors += 1;
        if (!stopped) {
          setError(err instanceof Error ? err.message : "Lỗi kiểm tra tiến độ.");
          if (consecutiveErrors >= 3) {
            stopped = true;
            window.clearInterval(timer);
          }
        }
      }
    };

    const timer = window.setInterval(poll, 1000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [jobId, jobStatus]);

  const handleSubmit = async () => {
    if (!imageMeta || !selectedModel) return;

    setError("");

    try {
      const created = await submitUpscaleJob(
        imageMeta.file,
        selectedModel,
        scale,
        format,
      );

      setActiveJob({
        job_id: created.job_id,
        status: created.status,
        progress: 0,
        model: selectedModel,
        scale,
        output_format: format,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không gửi được ảnh.");
    }
  };

  const isRunning =
    activeJob?.status === "queued" || activeJob?.status === "processing";

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-white md:h-screen md:flex-row md:overflow-hidden">
      <Sidebar
        models={models}
        selectedModel={selectedModel}
        scale={scale}
        format={format}
        imageMeta={imageMeta}
        disabled={isRunning}
        onModelChange={setSelectedModel}
        onScaleChange={setScale}
        onFormatChange={setFormat}
        onImageSelect={(meta) => {
          setImageMeta(meta);
          setActiveJob(null);
          setError("");
        }}
        onError={setError}
        onSubmit={handleSubmit}
      />

      <main className="flex min-w-0 flex-1 flex-col overflow-hidden p-4 md:p-6">
        <header className="mb-4 flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div>
            <h1 className="text-xl font-bold md:text-2xl">
              Real-ESRGAN KD Image Upscaler
            </h1>
            <p className="text-xs text-slate-400 md:text-sm">
              Nâng cấp độ phân giải ảnh
            </p>
          </div>

          <div className="flex items-center gap-2">
            {health && (
              <span className="inline-flex items-center gap-2 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300">
                <span className="h-2 w-2 rounded-full bg-green-400 shadow-[0_0_8px_rgba(74,222,128,0.75)]" />
                API: {health.status} · {health.gpu_available ? "GPU" : "CPU"}
                {health.mock_engine ? " (Mock)" : ""}
              </span>
            )}
            <button
              type="button"
              onClick={() => setShowAbout(true)}
              className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500 hover:bg-slate-800"
            >
              Về Model
            </button>
          </div>
        </header>

        {error && (
          <div
            role="alert"
            className="mb-3 shrink-0 rounded-md border border-rose-800 bg-rose-950/60 px-4 py-3 text-sm text-rose-200"
          >
            {error}
          </div>
        )}

        {activeJob && activeJob.status !== "done" && (
          <div className="mb-3 shrink-0">
            <JobProgress job={activeJob} onCancel={() => setActiveJob(null)} />
          </div>
        )}

        <section className="min-h-[320px] flex-1 md:min-h-0">
          {activeJob?.status === "done" && imageMeta ? (
            <CompareViewer
              beforeUrl={imageMeta.previewUrl}
              afterUrl={getJobResultUrl(activeJob.job_id)}
              outputFormat={activeJob.output_format}
              processingTimeMs={activeJob.processing_time_ms}
            />
          ) : imageMeta ? (
            <div className="flex h-full min-h-0 flex-col rounded-lg border border-slate-800 bg-slate-900 p-4">
              <div className="mb-2 flex shrink-0 items-center justify-between text-xs text-slate-400">
                <span className="font-medium text-slate-200">
                  Xem trước ảnh đầu vào
                </span>
                <span className="font-mono text-slate-300">
                  {imageMeta.width} × {imageMeta.height} px
                </span>
              </div>
              <div className="flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-md bg-slate-950 p-2">
                <img
                  src={imageMeta.previewUrl}
                  alt="Ảnh đã chọn"
                  className="h-full w-full object-contain"
                />
              </div>
            </div>
          ) : (
            <div className="flex h-full items-center justify-center rounded-lg border border-dashed border-slate-700 p-6 text-center text-sm text-slate-400">
              Chọn ảnh từ máy hoặc chọn ảnh mẫu ở bước 1 để bắt đầu
            </div>
          )}
        </section>
      </main>

      {showAbout && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Thông tin các mô hình Real-ESRGAN"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4"
          onClick={() => setShowAbout(false)}
        >
          <div
            className="relative w-full max-w-2xl rounded-lg border border-slate-700 bg-slate-900 p-2 shadow-xl"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              type="button"
              aria-label="Đóng"
              onClick={() => setShowAbout(false)}
              className="absolute top-4 right-4 rounded-md border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:border-slate-500 hover:text-white"
            >
              Đóng
            </button>
            <AboutModel />
          </div>
        </div>
      )}
    </div>
  );
}
