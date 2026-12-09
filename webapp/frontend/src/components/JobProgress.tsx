import React from "react";
import type { JobInfo } from "../types/api";

interface JobProgressProps {
  job: JobInfo;
  onCancel: () => void;
}

export const JobProgress: React.FC<JobProgressProps> = ({ job, onCancel }) => {
  return (
    <div
      aria-live="polite"
      className="space-y-2.5 rounded-lg border border-slate-800 bg-slate-900 p-4"
    >
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium text-slate-200">
          Trạng thái:{" "}
          <span className="uppercase text-indigo-400">{job.status}</span>
        </span>
        <span className="font-mono text-xs text-slate-300">
          {job.progress}%
        </span>
      </div>

      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={job.progress}
        className="h-2 w-full overflow-hidden rounded-sm bg-slate-800"
      >
        <div
          className="h-full bg-indigo-500 transition-all duration-300"
          style={{ width: `${job.progress}%` }}
        />
      </div>

      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>{job.message || "Đang chờ xử lý..."}</span>
        {(job.status === "queued" || job.status === "processing") && (
          <button
            type="button"
            onClick={onCancel}
            className="text-rose-400 hover:text-rose-300"
          >
            Hủy theo dõi
          </button>
        )}
      </div>

      {job.error && (
        <p className="rounded-md border border-rose-800 bg-rose-950/60 p-2 text-xs text-rose-300">
          Lỗi: {job.error}
        </p>
      )}
    </div>
  );
};
