import { useEffect, useState } from "react";
import {
  fetchHealth,
  fetchJobStatus,
  fetchModels,
  getJobResultUrl,
  submitUpscaleJob,
} from "./api/client";
import { CompareViewer } from "./components/CompareViewer";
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
    if (
      !jobId ||
      jobStatus === "done" ||
      jobStatus === "failed"
    ) {
      return;
    }

    let stopped = false;

    const poll = async () => {
      try {
        const nextJob = await fetchJobStatus(jobId);
        if (!stopped) setActiveJob(nextJob);
      } catch (err) {
        if (!stopped) {
          setError(err instanceof Error ? err.message : "Lỗi kiểm tra tiến độ.");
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
    <div className="flex h-screen overflow-hidden bg-slate-950 text-white">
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

      <main className="flex min-w-0 flex-1 flex-col overflow-hidden p-6">
        <header className="mb-4 flex shrink-0 items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h1 className="text-2xl font-bold">
              Real-ESRGAN KD Image Upscaler
            </h1>
            <p className="text-sm text-slate-400">
              Nâng cấp độ phân giải ảnh
            </p>
          </div>

          {health && (
            <span className="rounded-full border border-slate-700 px-3 py-1 text-xs text-slate-300">
              API: {health.status} · {health.gpu_available ? "GPU" : "CPU"}
              {health.mock_engine ? " (Mock)" : ""}
            </span>
          )}
        </header>

        {error && (
          <div
            role="alert"
            className="mb-3 shrink-0 rounded-lg border border-rose-800 bg-rose-950/60 px-4 py-3 text-sm text-rose-200"
          >
            {error}
          </div>
        )}

        {activeJob && activeJob.status !== "done" ? (
          <section
            aria-live="polite"
            className="mb-3 shrink-0 rounded-lg border border-slate-800 bg-slate-900 p-4"
          >
            <div className="mb-2 flex justify-between text-sm">
              <span>Trạng thái: {activeJob.status}</span>
              <span>{activeJob.progress}%</span>
            </div>
            <div
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={activeJob.progress}
              className="h-2 overflow-hidden rounded-full bg-slate-700"
            >
              <div
                className="h-full bg-indigo-500"
                style={{ width: `${activeJob.progress}%` }}
              />
            </div>
            {activeJob.error && (
              <p className="mt-2 text-sm text-rose-300">{activeJob.error}</p>
            )}
          </section>
        ) : null}

        <section className="min-h-0 flex-1">
          {activeJob?.status === "done" && imageMeta ? (
            <CompareViewer
              beforeUrl={imageMeta.previewUrl}
              afterUrl={getJobResultUrl(activeJob.job_id)}
              outputFormat={activeJob.output_format}
              processingTimeMs={activeJob.processing_time_ms}
            />
          ) : imageMeta ? (
            <div className="flex h-full min-h-0 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <img
                src={imageMeta.previewUrl}
                alt="Ảnh đã chọn"
                className="max-h-full max-w-full object-contain"
              />
            </div>
          ) : (
            <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-700 text-slate-400">
              Chọn ảnh ở Step 1 để bắt đầu
            </div>
          )}
        </section>
      </main>
    </div>
  );
}