import { IS_MOCK_MODE, MOCK_SAMPLES } from "../mock/samples";
import type {
  HealthStatus,
  JobInfo,
  ModelOption,
  OutputFormat,
  UpscaleCreateResponse,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";
const USE_MOCK = IS_MOCK_MODE;

const MOCK_MODELS: ModelOption[] = [
  {
    id: "realesrgan_x4plus_student",
    name: "Real-ESRGAN x4+ Student (KD)",
    description: "Model nhẹ (RRDBNet 48/16/24) chưng cất từ teacher, tối ưu tốc độ.",
    scales: [2, 4],
    default_tile: 256,
    weights_available: false,
  },
  {
    id: "realesrgan_x4plus_teacher",
    name: "Real-ESRGAN x4+ Teacher (Degradation)",
    description: "Model teacher fine-tune với degradation nâng cao (RRDBNet 64/23/32).",
    scales: [2, 4],
    default_tile: 256,
    weights_available: false,
  },
  {
    id: "realesrgan_x4plus_original",
    name: "Real-ESRGAN x4+ Original (Baseline)",
    description: "Model gốc đối chiếu.",
    scales: [2, 4],
    default_tile: 256,
    weights_available: false,
  },
];

interface MockJobRecord {
  startedAt: number;
  model: string;
  scale: number;
  output_format: OutputFormat;
  resultUrl: string;
  isObjectUrl: boolean;
}

const mockJobs = new Map<string, MockJobRecord>();

async function buildMockUpscaledUrl(
  file: File,
  scale: number,
  format: OutputFormat
): Promise<{ url: string; isObjectUrl: boolean }> {
  const matchedSample = MOCK_SAMPLES.find((s) => s.fileName === file.name);
  if (matchedSample) {
    return { url: matchedSample.afterUrl, isObjectUrl: false };
  }

  const sourceUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Failed to decode image for mock"));
      el.src = sourceUrl;
    });

    const targetW = Math.min(4096, img.width * scale);
    const targetH = Math.min(4096, img.height * scale);
    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { url: URL.createObjectURL(file), isObjectUrl: true };
    }

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.filter = "contrast(1.08) saturate(1.08)";
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const mime =
      format === "jpg"
        ? "image/jpeg"
        : format === "webp"
          ? "image/webp"
          : "image/png";

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, mime, 0.92)
    );
    if (!blob) {
      return { url: URL.createObjectURL(file), isObjectUrl: true };
    }
    return { url: URL.createObjectURL(blob), isObjectUrl: true };
  } finally {
    URL.revokeObjectURL(sourceUrl);
  }
}

export async function fetchHealth(): Promise<HealthStatus> {
  if (USE_MOCK) {
    return { status: "ok", app_env: "mock", gpu_available: false, mock_engine: true };
  }
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error("Failed to check API health");
  return res.json();
}

export async function fetchModels(): Promise<ModelOption[]> {
  if (USE_MOCK) return MOCK_MODELS;
  const res = await fetch(`${API_BASE}/api/models`);
  if (!res.ok) throw new Error("Failed to fetch models");
  return res.json();
}

export async function submitUpscaleJob(
  file: File,
  model: string,
  scale: number,
  format: OutputFormat
): Promise<UpscaleCreateResponse> {
  if (USE_MOCK) {
    for (const prev of mockJobs.values()) {
      if (prev.isObjectUrl) URL.revokeObjectURL(prev.resultUrl);
    }
    mockJobs.clear();

    const jobId = `mock-${Date.now()}`;
    const { url, isObjectUrl } = await buildMockUpscaledUrl(file, scale, format);
    mockJobs.set(jobId, {
      startedAt: Date.now(),
      model,
      scale,
      output_format: format,
      resultUrl: url,
      isObjectUrl,
    });
    return { job_id: jobId, status: "queued" };
  }

  const form = new FormData();
  form.append("file", file);
  form.append("model", model);
  form.append("scale", String(scale));
  form.append("format", format);

  const res = await fetch(`${API_BASE}/api/upscale`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function fetchJobStatus(jobId: string): Promise<JobInfo> {
  if (USE_MOCK) {
    const job = mockJobs.get(jobId);
    const started = job?.startedAt ?? Date.now();
    const elapsed = Date.now() - started;
    const progress = Math.min(100, Math.round((elapsed / 1200) * 100));
    return {
      job_id: jobId,
      status: progress >= 100 ? "done" : "processing",
      progress,
      message: progress >= 100 ? "Completed (Mock)" : "Processing mock tiles...",
      model: job?.model ?? "realesrgan_x4plus_student",
      scale: job?.scale ?? 4,
      output_format: job?.output_format ?? "png",
      processing_time_ms: progress >= 100 ? 1200 : null,
      error: null,
    };
  }

  const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
  if (!res.ok) throw new Error("Failed to fetch job status");
  return res.json();
}

export function getJobResultUrl(jobId: string): string {
  if (USE_MOCK) {
    return mockJobs.get(jobId)?.resultUrl || "";
  }
  return `${API_BASE}/api/jobs/${jobId}/result`;
}
