# 🏋️ Hướng Dẫn Train TailorNet — pant_male & pant_female

> **Mục tiêu:** Train 4 model components cho `pant_male` và `pant_female` trên GPU cloud (Vast.ai / Google Colab),
> thu được file weights để dùng trong hệ thống Virtual Try-On.

---

## 📋 Tổng Quan Pipeline

TailorNet cần train **4 model** theo đúng thứ tự này:

```
[1] ss2g_trainer.py   →  Shape+Style → Garment canonical pose   (400 epochs)
[2] lf_trainer.py     →  Low Frequency predictor                 (100 epochs)
[3] hf_trainer.py     →  High Frequency (21 pivot MLPs)         (800 epochs × 21)
[4] base_trainer.py   →  Baseline MLP                           (100 epochs)
```

> **Quan trọng:** Phải train đúng thứ tự 1 → 2 → 3 → 4. Model sau dùng kết quả model trước.

---

## 🖥️ Phần 1: Thuê GPU trên Vast.ai

### Bước 1.1 — Tạo tài khoản & nạp tiền
1. Truy cập: **https://vast.ai**
2. Đăng ký tài khoản → Verify email
3. Nạp tối thiểu **$30** (đủ cho toàn bộ quá trình)

### Bước 1.2 — Chọn instance phù hợp

Vào **"Search"** → Filter theo:

| Tiêu chí | Giá trị |
|---|---|
| GPU | RTX 4090 hoặc A100 |
| VRAM | ≥ 16 GB |
| RAM | ≥ 32 GB |
| Disk | ≥ 80 GB |
| Image | `pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime` |

> **Giá tham khảo:** RTX 4090 ~$0.8–1.2/giờ → tổng ~$15–20

### Bước 1.3 — Kết nối SSH
```bash
# Vast.ai cung cấp lệnh SSH sau khi instance start, dạng:
ssh -p <PORT> root@<IP_ADDRESS>
```

---

## ⚙️ Phần 2: Setup Môi Trường

Chạy toàn bộ lệnh sau sau khi SSH vào instance:

### Bước 2.1 — Cài dependencies hệ thống
```bash
apt-get update -y && apt-get install -y \
    build-essential cmake git wget curl \
    libboost-all-dev libgles2-mesa-dev freeglut3-dev \
    python3-dev python3-pip

pip install --upgrade pip
```

### Bước 2.2 — Cài Python packages
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install scipy numpy tensorboardX
pip install chumpy
```

### Bước 2.3 — Cài psbody-mesh (quan trọng nhất)
```bash
# Tải từ source vì pip install thường fail
git clone https://github.com/MPI-IS/mesh.git /tmp/psbody-mesh
cd /tmp/psbody-mesh
BOOST_INCLUDE_DIRS=/usr/include/boost pip install --no-deps -e .
cd ~

# Kiểm tra
python -c "from psbody.mesh import Mesh; print('psbody OK')"
```

### Bước 2.4 — Clone project & chuẩn bị thư mục
```bash
# Clone TailorNet repo
git clone https://github.com/TuanMinh1905/TMF-FittingRoom-16_6_2026.git /workspace/TailorNet
cd /workspace/TailorNet

# Tạo thư mục data
mkdir -p data/tailor_data
mkdir -p data/model_weights
mkdir -p data/smpl_models/male
mkdir -p data/smpl_models/female
mkdir -p data/smpl_models/neutral
```

---

## 📦 Phần 3: Tải Dataset

### Bước 3.1 — Tải tailor_data từ HuggingFace

```bash
cd /workspace/TailorNet/data/tailor_data

# pant_male (~3.64 GB)
wget -O pant_male.zip \
  "https://huggingface.co/datasets/zycliao/TailorNet_dataset/resolve/main/pant_male.zip"

# pant_female (~3.51 GB)
wget -O pant_female.zip \
  "https://huggingface.co/datasets/zycliao/TailorNet_dataset/resolve/main/pant_female.zip"

# dataset_meta (cần thiết — garment_class_info.pkl, split file)
wget -O dataset_meta.zip \
  "https://huggingface.co/datasets/zycliao/TailorNet_dataset/resolve/main/dataset_meta.zip"
```

### Bước 3.2 — Giải nén
```bash
cd /workspace/TailorNet/data/tailor_data

unzip pant_male.zip   && rm pant_male.zip
unzip pant_female.zip && rm pant_female.zip
unzip dataset_meta.zip && rm dataset_meta.zip

# Kiểm tra cấu trúc — phải thấy: shape/, pose/, style/, style_shape/
ls pant_male/
ls pant_female/
```

> ⚠️ **Nếu bị lồng thư mục** (pant_male/pant_male/shape/...):
> ```bash
> mv pant_male/pant_male/* pant_male/
> rmdir pant_male/pant_male
> mv pant_female/pant_female/* pant_female/
> rmdir pant_female/pant_female
> ```

### Bước 3.3 — Tải SMPL models

> SMPL yêu cầu đăng ký tại https://smpl.is.tue.mpg.de để tải.
> Sau khi có file `.pkl`, upload lên instance:

```bash
# Từ máy local của bạn (Windows), chạy:
scp -P <PORT> "D:\KLTN\TailorNet\TailorNet-master\data\smpl_models\male\model.pkl" \
    root@<IP>:/workspace/TailorNet/data/smpl_models/male/model.pkl

scp -P <PORT> "D:\KLTN\TailorNet\TailorNet-master\data\smpl_models\neutral\model.pkl" \
    root@<IP>:/workspace/TailorNet/data/smpl_models/neutral/model.pkl
```

---

## ⚙️ Phần 4: Cấu Hình global_var.py

File `global_var.py` **không cần sửa** nếu clone đúng repo và đặt data đúng chỗ.
Kiểm tra nhanh:

```bash
cd /workspace/TailorNet
python -c "
import global_var, os
print('DATA_DIR:', global_var.DATA_DIR)
print('  exists:', os.path.exists(global_var.DATA_DIR))
print('SMPL male:', os.path.exists(global_var.SMPL_PATH_MALE))
print('GAR_INFO:', os.path.exists(os.path.join(global_var.DATA_DIR, global_var.GAR_INFO_FILE)))
print('pant_male shape:', os.path.exists(os.path.join(global_var.DATA_DIR, 'pant_male', 'shape')))
"
```

**Kết quả mong đợi:**
```
DATA_DIR: /workspace/TailorNet/data/tailor_data
  exists: True
SMPL male: True
GAR_INFO: True
pant_male shape: True
```

---

## 🚀 Phần 5: Training — pant_male

> Chạy theo đúng thứ tự. Mỗi bước phải **hoàn tất** trước khi chạy bước tiếp theo.

```bash
cd /workspace/TailorNet
export PYTHONPATH=/workspace/TailorNet:$PYTHONPATH
```

### Bước 5.1 — SS2G Trainer (~45 phút)

```bash
python trainer/ss2g_trainer.py \
    --garment_class pant \
    --gender male \
    --max_epoch 400 \
    --batch_size 32 \
    --lr 0.001 \
    --log_name tn_orig_ss2g
```

Khi xong sẽ thấy:
```
safely quit!
```
Weights được lưu tại: `data/model_weights/tn_orig_ss2g/pant_male/`

---

### Bước 5.2 — LF Trainer (~1.5 giờ)

```bash
python trainer/lf_trainer.py \
    --garment_class pant \
    --gender male \
    --max_epoch 100 \
    --batch_size 32 \
    --lr 0.0001 \
    --smooth_level 1 \
    --log_name tn_orig_lf
```

Weights lưu tại: `data/model_weights/tn_orig_lf/pant_male/`

---

### Bước 5.3 — HF Trainer — 21 pivot models (~5–8 giờ)

> Bước này train **21 MLP độc lập** theo danh sách pivot trong `pivots.txt`.

#### Bước 5.3.1 — Lấy danh sách pivots
```bash
cat /workspace/TailorNet/data/tailor_data/pant_male/pivots.txt
```

Output sẽ dạng:
```
000_000
000_001
001_003
...
```

#### Bước 5.3.2 — Tạo script tự động train tất cả pivots

```bash
cat > /workspace/train_hf_pant_male.sh << 'EOF'
#!/bin/bash
cd /workspace/TailorNet
export PYTHONPATH=/workspace/TailorNet:$PYTHONPATH

PIVOTS=$(cat data/tailor_data/pant_male/pivots.txt | tr '\n' ' ')
echo "Training HF for pivots: $PIVOTS"

python trainer/hf_trainer.py \
    --garment_class pant \
    --gender male \
    --max_epoch 800 \
    --batch_size 32 \
    --lr 0.0001 \
    --smooth_level 1 \
    --log_name tn_orig_hf \
    --shape_style $PIVOTS

echo "HF training DONE"
EOF

chmod +x /workspace/train_hf_pant_male.sh

# Chạy trong tmux để không bị ngắt khi mất kết nối SSH
tmux new -s hf_train
/workspace/train_hf_pant_male.sh
# Nhấn Ctrl+B rồi D để detach, reconnect bằng: tmux attach -t hf_train
```

Weights lưu tại: `data/model_weights/tn_orig_hf/pant_male/<pivot>/`

---

### Bước 5.4 — Baseline Trainer (~45 phút)

```bash
python trainer/base_trainer.py \
    --garment_class pant \
    --gender male \
    --max_epoch 100 \
    --batch_size 32 \
    --lr 0.0001 \
    --smooth_level 0 \
    --log_name tn_orig_baseline
```

Weights lưu tại: `data/model_weights/tn_orig_baseline/pant_male/`

---

## 🚀 Phần 6: Training — pant_female

Lặp lại **hoàn toàn** Phần 5 nhưng đổi `--gender male` → `--gender female`:

```bash
cd /workspace/TailorNet
export PYTHONPATH=/workspace/TailorNet:$PYTHONPATH

# SS2G
python trainer/ss2g_trainer.py \
    --garment_class pant --gender female \
    --max_epoch 400 --batch_size 32 --lr 0.001 \
    --log_name tn_orig_ss2g

# LF
python trainer/lf_trainer.py \
    --garment_class pant --gender female \
    --max_epoch 100 --batch_size 32 --lr 0.0001 \
    --smooth_level 1 --log_name tn_orig_lf

# HF (tất cả pivots trong 1 lệnh)
PIVOTS=$(cat data/tailor_data/pant_female/pivots.txt | tr '\n' ' ')
python trainer/hf_trainer.py \
    --garment_class pant --gender female \
    --max_epoch 800 --batch_size 32 --lr 0.0001 \
    --smooth_level 1 --log_name tn_orig_hf \
    --shape_style $PIVOTS

# Baseline
python trainer/base_trainer.py \
    --garment_class pant --gender female \
    --max_epoch 100 --batch_size 32 --lr 0.0001 \
    --smooth_level 0 --log_name tn_orig_baseline
```

---

## 📁 Phần 7: Cấu Trúc Weights Sau Khi Train Xong

```
data/model_weights/
├── tn_orig_ss2g/
│   ├── pant_male/
│   │   ├── params.json
│   │   └── lin.pth.tar          ← file weight chính
│   └── pant_female/
│       └── lin.pth.tar
├── tn_orig_lf/
│   ├── pant_male/
│   │   └── lin.pth.tar
│   └── pant_female/
│       └── lin.pth.tar
├── tn_orig_hf/
│   ├── pant_male/
│   │   ├── 000_000/lin.pth.tar  ← 1 file per pivot
│   │   ├── 000_001/lin.pth.tar
│   │   └── ...                  (21 files)
│   └── pant_female/
│       └── ...
└── tn_orig_baseline/
    ├── pant_male/lin.pth.tar
    └── pant_female/lin.pth.tar
```

---

## 📥 Phần 8: Download Weights Về Máy

Sau khi train xong, nén và download:

```bash
# Trên cloud instance
cd /workspace/TailorNet/data
tar -czf pant_weights.tar.gz model_weights/tn_orig_*/pant_*/
```

```powershell
# Từ máy Windows của bạn
scp -P <PORT> root@<IP>:/workspace/TailorNet/data/pant_weights.tar.gz D:\Downloads\

# Giải nén
cd D:\KLTN\TailorNet\TailorNet-master\data
tar -xzf D:\Downloads\pant_weights.tar.gz
```

---

## ✅ Phần 9: Kiểm Tra Weights Hoạt Động

```bash
# Test trên cloud trước khi download
cd /workspace/TailorNet
python -c "
from models.tailornet_model import get_best_runner
print('Testing pant_male...')
model = get_best_runner(garment_class='pant', gender='male')
print('✓ pant_male loaded OK')

print('Testing pant_female...')
model = get_best_runner(garment_class='pant', gender='female')
print('✓ pant_female loaded OK')
"
```

---

## 🔄 Phần 10: Sau Khi Download — Rebuild Docker

```bash
# Trên máy Windows
cd D:\KLTN\TailorNet\TailorNet-master
docker-compose up --build -d
```

Sau đó update frontend: bỏ giới hạn `t-shirt only`, trả lại option `pant` cho Bottom dropdown.

---

## ⏱️ Bảng Tổng Hợp Thời Gian & Chi Phí

| Giai đoạn | Thời gian (A100) | Thời gian (RTX 4090) |
|---|---|---|
| Setup môi trường | ~30 phút | ~30 phút |
| Tải dataset (7 GB) | ~15 phút | ~15 phút |
| SS2G (male + female) | ~1.5 giờ | ~2 giờ |
| LF (male + female) | ~3 giờ | ~4 giờ |
| HF (male + female, 42 pivots) | ~10–14 giờ | ~12–18 giờ |
| Baseline (male + female) | ~1.5 giờ | ~2 giờ |
| **Tổng** | **~16–20 giờ** | **~20–26 giờ** |
| **Chi phí A100 (~$2.5/giờ)** | **~$40–50** | — |
| **Chi phí RTX 4090 (~$1/giờ)** | — | **~$20–26** |

> 💡 **Khuyến nghị:** Dùng **RTX 4090** trên Vast.ai — rẻ nhất, đủ nhanh.

---

## 🚨 Xử Lý Lỗi Thường Gặp

### Lỗi: `ModuleNotFoundError: No module named 'psbody'`
```bash
cd /tmp/psbody-mesh && BOOST_INCLUDE_DIRS=/usr/include/boost pip install --no-deps -e .
```

### Lỗi: `CUDA out of memory`
```bash
# Giảm batch_size xuống 16
--batch_size 16
```

### Lỗi: Training bị ngắt giữa chừng
```bash
# Resume từ epoch đã có
python trainer/hf_trainer.py \
    --start_epoch <epoch_cuoi> \
    --checkpoint data/model_weights/tn_orig_hf/pant_male/<pivot>/<epoch>/lin.pth.tar \
    ...
```

### Lỗi: SSH mất kết nối
```bash
# Dùng tmux để session không bị kill
tmux attach -t hf_train
```
