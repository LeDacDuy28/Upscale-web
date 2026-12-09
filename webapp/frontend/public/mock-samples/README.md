# Thư mục ảnh Mock Test

Chứa cặp ảnh **LR (Before)** / **HR (After)** dùng để test giao diện khi chạy ở chế độ `VITE_USE_MOCK=true` (`npm run dev:mock`), tỉ lệ chuẩn **2x**.

## Quy ước đặt tên
- `<ten>_lr.jpg`: Ảnh phân giải thấp (đầu vào)
- `<ten>_hr.jpg`: Ảnh phân giải cao (kết quả sau upscale)

Hiện có:
- `alpine_lr.jpg` / `alpine_hr.jpg` — Núi tuyết
- `car_lr.jpg` / `car_hr.jpg` — Xe thể thao

Để thêm mẫu mới, chép cặp file vào thư mục này và khai báo thêm vào `MOCK_SAMPLES` trong `webapp/frontend/src/mock/samples.ts`.
