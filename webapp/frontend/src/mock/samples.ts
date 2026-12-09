export interface MockSample {
  id: string;
  label: string;
  fileName: string;
  beforeUrl: string;
  afterUrl: string;
}

/**
 * Danh sách cặp ảnh LR (Before) / HR (After) dùng cho Mock Test (tỉ lệ chuẩn 2x).
 * Quy ước đặt tên: `<ten>_lr.jpg` (ảnh gốc phân giải thấp) và `<ten>_hr.jpg` (ảnh upscale).
 */
export const MOCK_SAMPLES: MockSample[] = [
  {
    id: "alpine",
    label: "Núi tuyết",
    fileName: "alpine_lr.jpg",
    beforeUrl: "/mock-samples/alpine_lr.jpg",
    afterUrl: "/mock-samples/alpine_hr.jpg",
  },
  {
    id: "car",
    label: "Xe thể thao",
    fileName: "car_lr.jpg",
    beforeUrl: "/mock-samples/car_lr.jpg",
    afterUrl: "/mock-samples/car_hr.jpg",
  },
];

export const IS_MOCK_MODE = import.meta.env.VITE_USE_MOCK === "true";
