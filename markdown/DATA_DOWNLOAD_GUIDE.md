# 📦 Hướng Dẫn Tải Dữ Liệu TailorNet

Đây là bước **bắt buộc** trước khi chạy hệ thống.
Tổng dung lượng cần tải: ~5-20 GB tùy loại áo.

---

## Bước 1: Tải SMPL Body Model

> **Yêu cầu**: Đăng ký tài khoản miễn phí tại MPI-IS.

1. Truy cập: **https://smpl.is.tue.mpg.de/**
2. Đăng ký tài khoản → Xác nhận email
3. Đăng nhập → vào trang Downloads
4. Tải **SMPL for Python** (version 1.0.0):
   - `SMPL_python_v.1.0.0.zip`
5. Giải nén → lấy 2 file:
   - `basicmodel_m_lbs_10_207_0_v1.0.0.pkl` → đổi tên thành `male/model.pkl`
   - `basicModel_f_lbs_10_207_0_v1.0.0.pkl` → đổi tên thành `female/model.pkl`
6. Đặt vào thư mục:
   ```
   TailorNet-master/
   └── data/
       └── smpl_models/
           ├── male/
           │   └── model.pkl   ← file male
           └── female/
               └── model.pkl   ← file female
   ```

---

## Bước 2: Tải TailorNet Dataset

> **Repo**: https://github.com/zycliao/TailorNet_dataset

```bash
# Clone repo hướng dẫn dataset
git clone https://github.com/zycliao/TailorNet_dataset.git

# Làm theo README trong repo đó để tải về
# Thư mục sau khi tải sẽ có dạng:
# tailor_data/
#   ├── garment_class_info.pkl
#   ├── split_static_pose_shape.npz
#   ├── skirt_weight.npz
#   ├── t-shirt_female/
#   │   ├── shape/
#   │   ├── style/
#   │   └── pivots.txt
#   └── t-shirt_male/
#       ├── shape/
#       └── style/
```

Đặt toàn bộ data vào: `TailorNet-master/data/tailor_data/`

---

## Bước 3: Tải Pre-trained Model Weights

Chỉ cần tải loại áo bạn muốn dùng. **Khuyến nghị bắt đầu với t-shirt** (~4 GB).

| Loại áo | Link tải | Dung lượng |
|---------|---------|-----------|
| **t-shirt (male)** | https://datasets.d2.mpi-inf.mpg.de/tailornet/t-shirt_male_weights.zip | 2.0 GB |
| **t-shirt (female)** | https://datasets.d2.mpi-inf.mpg.de/tailornet/t-shirt_female_weights.zip | 2.0 GB |
| shirt (male) | https://datasets.d2.mpi-inf.mpg.de/tailornet/shirt_male_weights.zip | 2.5 GB |
| shirt (female) | https://datasets.d2.mpi-inf.mpg.de/tailornet/shirt_female_weights.zip | 2.5 GB |
| Tất cả | https://nextcloud.mpi-klsb.mpg.de/index.php/s/LTWJPcRt7gsgoss | ~15 GB |

Sau khi tải → giải nén → đặt vào:
```
TailorNet-master/
└── data/
    └── model_weights/
        ├── t-shirt_male_weights/
        │   ├── tn_orig_lf/
        │   ├── tn_orig_hf/
        │   └── tn_orig_ss2g/
        └── t-shirt_female_weights/
            ├── tn_orig_lf/
            ├── tn_orig_hf/
            └── tn_orig_ss2g/
```

---

## Bước 4: Cấu hình đường dẫn

Sau khi tải xong, chạy script cấu hình tự động:

```bash
python setup_paths.py
```

Script sẽ hỏi đường dẫn và tự động cập nhật `global_var.py`.

---

## Bước 5: Build và chạy Docker

```bash
# Build image (chỉ cần làm 1 lần, mất ~15-30 phút)
docker build -t tailornet-backend .

# Chạy container
docker-compose up

# Kiểm tra API đang chạy
curl http://localhost:8000/health
```

---

## Bước 6: Mở Frontend

Mở file `frontend/index.html` bằng trình duyệt → nhập số đo → bấm "Thử Áo Ngay".

> Hoặc deploy lên Vercel miễn phí bằng cách kéo thư mục `frontend/` vào https://vercel.com/new

---

## Cấu trúc thư mục sau khi setup hoàn chỉnh

```
TailorNet-master/
├── backend/
│   ├── __init__.py
│   ├── main.py               ← FastAPI app
│   ├── measurements_to_beta.py
│   └── renderer.py
├── data/
│   ├── smpl_models/
│   │   ├── male/model.pkl    ← CẦN TẢI
│   │   └── female/model.pkl  ← CẦN TẢI
│   ├── tailor_data/          ← CẦN TẢI (~2GB)
│   └── model_weights/        ← CẦN TẢI (~4GB min)
├── frontend/
│   └── index.html            ← Giao diện web
├── models/                   ← TailorNet source
├── Dockerfile
├── docker-compose.yml
├── setup_paths.py            ← Script cấu hình
└── global_var.py             ← Tự động cập nhật
```
