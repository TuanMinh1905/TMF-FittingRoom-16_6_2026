# Kế hoạch Triển Khai TailorNet Virtual Try-On

## Mục tiêu
Xây dựng web app cho phép nhập số đo cơ thể → hiển thị 2 hình người mặc áo (size M ôm sát vs size XL rộng rãi).

## Luồng hoạt động
```
User nhập: chiều cao, cân nặng, chọn loại áo
    ↓
Frontend (HTML/JS) gửi API request
    ↓
Backend (FastAPI + TailorNet):
  - Convert số đo → SMPL β
  - TailorNet sinh mesh áo size M + size XL
  - Render → 2 ảnh PNG
    ↓
Frontend hiển thị 2 ảnh so sánh
```

---

## Giai đoạn 1: Setup Môi trường

- [x] **1.1** Kiểm tra Docker Desktop đã cài chưa (v29.0.1 ✓)
- [x] **1.2** Tạo `Dockerfile` (python:3.7-slim-bullseye)
- [x] **1.3** Cài dependencies trong container:
  - pytorch==1.13.1+cpu, scipy==1.7.3, numpy==1.21.6
  - chumpy==0.70 + numpy patch
  - psbody-mesh (build từ source)
  - pyrender==0.1.45, trimesh==3.22.0
  - fastapi==0.95.2, uvicorn==0.22.0
- [ ] **1.4** Verify: `docker build` thành công ← **ĐANG LÀM** (cần mở Docker Desktop)

---

## Giai đoạn 2: Dữ liệu & Model Weights

- [x] **2.1** SMPL model files ← **XONG** (tái sử dụng từ backend-smpl/models/)
  - `data/smpl_models/male/model.pkl` ✓
  - `data/smpl_models/neutral/model.pkl` ✓
  - `data/smpl_models/female/model.pkl` ← cần copy (smpl_female chưa có .pkl)
- [ ] **2.2** Tải TailorNet dataset (garment templates, pose data)
  - Repo: https://github.com/zycliao/TailorNet_dataset
- [ ] **2.3** Tải pre-trained weights cho `t-shirt` (male + female, ~4GB)
  - URL: https://datasets.d2.mpi-inf.mpg.de/tailornet/
- [ ] **2.4** Cập nhật `global_var.py` với đúng đường dẫn local
- [ ] **2.5** Verify: chạy `run_tailornet.py` gốc → sinh được file `.ply`

---

## Giai đoạn 3: Backend FastAPI

- [x] **3.1** `backend/measurements_to_beta.py` ✓
- [x] **3.2** `backend/renderer.py` (pyrender offscreen) ✓
- [x] **3.3** `backend/main.py` (FastAPI endpoint POST /try-on) ✓
- [ ] **3.4** Test API với curl / Postman
- [ ] **3.5** Test `docker run`

---

## Giai đoạn 4: Frontend

- [x] **4.1** `frontend/index.html` với form nhập liệu ✓
- [x] **4.2** Gọi API bằng fetch() ✓
- [x] **4.3** Hiển thị 2 ảnh so sánh ✓
- [x] **4.4** Loading state ✓
- [ ] **4.5** Deploy Frontend lên Vercel (sau khi có kết quả thực)

---

## Giai đoạn 5: Deploy Backend (khi cần)

- [ ] **5.1** Push Docker image lên Docker Hub
- [ ] **5.2** Thuê GPU instance trên RunPod (~$0.20/giờ)
- [ ] **5.3** Cấu hình CORS để Frontend gọi được Backend
- [ ] **5.4** Test end-to-end trên cloud

---

## Tiến độ hiện tại

> Đang thực hiện: **Bước 1.4** — Cần mở Docker Desktop → `docker build -t tailornet-backend .`
> Tiếp theo: **Bước 2.2** — Tải TailorNet dataset
