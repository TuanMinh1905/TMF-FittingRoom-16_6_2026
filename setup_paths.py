"""
setup_paths.py
--------------
Script cấu hình đường dẫn dữ liệu cho TailorNet.
Chạy script này sau khi đã tải SMPL models và TailorNet dataset về máy.

Cách dùng:
    python setup_paths.py
"""

import os
import sys


def check_file(path, name):
    """Kiểm tra file/folder tồn tại và in kết quả."""
    exists = os.path.exists(path)
    status = "✓" if exists else "✗"
    print(f"  [{status}] {name}: {path}")
    return exists


def main():
    print("=" * 60)
    print("  TailorNet Setup — Kiểm tra đường dẫn dữ liệu")
    print("=" * 60)

    # ── Bước 1: Người dùng nhập đường dẫn ──────────────────────────
    print("\n📁 Nhập đường dẫn đến thư mục chứa SMPL models:")
    print("   (Thư mục này phải chứa file model.pkl cho male và female)")
    smpl_dir = input("   SMPL folder path: ").strip().strip('"')

    print("\n📁 Nhập đường dẫn đến thư mục TailorNet dataset:")
    print("   (Tải từ: https://github.com/zycliao/TailorNet_dataset)")
    data_dir = input("   Dataset folder path: ").strip().strip('"')

    print("\n📁 Nhập đường dẫn đến thư mục chứa model weights:")
    print("   (Tải từ: https://datasets.d2.mpi-inf.mpg.de/tailornet/)")
    weights_dir = input("   Weights folder path: ").strip().strip('"')

    # ── Bước 2: Kiểm tra files ─────────────────────────────────────
    print("\n" + "─" * 60)
    print("🔍 Kiểm tra files...")

    all_ok = True

    # SMPL models
    smpl_male = os.path.join(smpl_dir, "male", "model.pkl")
    smpl_female = os.path.join(smpl_dir, "female", "model.pkl")

    # Thử nhiều tên file phổ biến
    if not os.path.exists(smpl_male):
        smpl_male = os.path.join(smpl_dir, "basicmodel_m_lbs_10_207_0_v1.0.0.pkl")
    if not os.path.exists(smpl_female):
        smpl_female = os.path.join(smpl_dir, "basicModel_f_lbs_10_207_0_v1.0.0.pkl")

    print("\nSMPL Models:")
    ok1 = check_file(smpl_male, "SMPL Male")
    ok2 = check_file(smpl_female, "SMPL Female")
    all_ok = all_ok and ok1 and ok2

    print("\nTailorNet Dataset:")
    ok3 = check_file(data_dir, "Data directory")
    ok4 = check_file(os.path.join(data_dir, "garment_class_info.pkl"), "garment_class_info.pkl")
    ok5 = check_file(os.path.join(data_dir, "split_static_pose_shape.npz"), "split_static_pose_shape.npz")
    all_ok = all_ok and ok3 and ok4 and ok5

    print("\nModel Weights:")
    ok6 = check_file(weights_dir, "Weights directory")
    all_ok = all_ok and ok6

    # ── Bước 3: Ghi vào global_var.py ─────────────────────────────
    print("\n" + "─" * 60)

    if not all_ok:
        print("⚠️  Một số file chưa tồn tại. Vẫn tiếp tục ghi global_var.py không? (y/n): ", end="")
        if input().strip().lower() != 'y':
            print("Hủy. Tải đủ dữ liệu rồi chạy lại script này.")
            return

    # Normalize paths (dùng forward slash cho cross-platform)
    smpl_male = smpl_male.replace("\\", "/")
    smpl_female = smpl_female.replace("\\", "/")
    data_dir = data_dir.replace("\\", "/")
    weights_dir = weights_dir.replace("\\", "/")

    # Ghi global_var.py
    global_var_path = os.path.join(os.path.dirname(__file__), "global_var.py")

    with open(global_var_path, "r") as f:
        content = f.read()

    # Thay thế các đường dẫn
    replacements = {
        "DATA_DIR = '/BS/cloth-anim/static00/tailor_data'": f"DATA_DIR = '{data_dir}'",
        "SMPL_PATH_MALE = '/BS/RVH/work/data/smpl_models/lrotmin/lbs_tj10smooth6_0fixed_normalized/male/model.pkl'": f"SMPL_PATH_MALE = '{smpl_male}'",
        "SMPL_PATH_FEMALE = '/BS/RVH/work/data/smpl_models/lrotmin/lbs_tj10smooth6_0fixed_normalized/female/model.pkl'": f"SMPL_PATH_FEMALE = '{smpl_female}'",
        "MODEL_WEIGHTS_PATH = \"/BS/cpatel/work/data/learn_anim\"": f"MODEL_WEIGHTS_PATH = '{weights_dir}'",
        "LOG_DIR = '/BS/cpatel/work/data/learn_anim'": f"LOG_DIR = '{weights_dir}'",
    }

    for old, new in replacements.items():
        content = content.replace(old, new)

    with open(global_var_path, "w") as f:
        f.write(content)

    print(f"✅ Đã cập nhật global_var.py thành công!")
    print(f"\n📋 Tóm tắt cấu hình:")
    print(f"   DATA_DIR        = {data_dir}")
    print(f"   SMPL_PATH_MALE  = {smpl_male}")
    print(f"   SMPL_PATH_FEMALE= {smpl_female}")
    print(f"   MODEL_WEIGHTS   = {weights_dir}")

    print("\n" + "─" * 60)
    print("🚀 Bước tiếp theo:")
    print("   1. Build Docker image: docker build -t tailornet .")
    print("   2. Chạy container:     docker-compose up")
    print("   3. Mở frontend:        frontend/index.html")
    print("=" * 60)


if __name__ == "__main__":
    main()
