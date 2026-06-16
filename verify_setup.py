"""
verify_setup.py
Chạy script này để kiểm tra toàn bộ setup trước khi build Docker.
Cách chạy: python verify_setup.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
OK = "✅"
ERR = "❌"
WARN = "⚠️"

def check(condition, ok_msg, err_msg):
    symbol = OK if condition else ERR
    msg = ok_msg if condition else err_msg
    print(f"  {symbol} {msg}")
    return condition

print("=" * 60)
print("  TailorNet Setup Verification")
print("=" * 60)

all_ok = True

# ── 1. SMPL Models ─────────────────────────────────────────────
print("\n[1] SMPL Models:")
for gender in ["male", "neutral"]:
    p = ROOT / "data" / "smpl_models" / gender / "model.pkl"
    ok = check(p.exists(), f"smpl_{gender}.pkl ({p.stat().st_size//1024//1024} MB)", f"MISSING: {p}")
    all_ok = all_ok and ok

female_pkl = ROOT / "data" / "smpl_models" / "female" / "model.pkl"
if female_pkl.exists():
    check(True, f"smpl_female.pkl ({female_pkl.stat().st_size//1024//1024} MB)", "")
else:
    print(f"  {WARN} smpl_female.pkl not found — sẽ dùng neutral thay thế")

# ── 2. TailorNet Dataset ───────────────────────────────────────
print("\n[2] TailorNet Dataset:")
data_dir = ROOT / "data" / "tailor_data"

meta_files = ["garment_class_info.pkl", "split_static_pose_shape.npz", "skirt_weight.npz"]
for f in meta_files:
    p = data_dir / f
    ok = check(p.exists(), f"{f}", f"MISSING: {p}")
    all_ok = all_ok and ok

for garment in ["t-shirt_female", "t-shirt_male"]:
    g_dir = data_dir / garment
    has_dir = g_dir.is_dir()
    if has_dir:
        has_shape = (g_dir / "shape").is_dir()
        has_style = (g_dir / "style").is_dir()
        has_pivots = (g_dir / "pivots.txt").exists()
        nested = (g_dir / garment).is_dir()  # detect nesting issue
        if nested:
            check(False, "", f"{garment}/ vẫn bị lồng 1 cấp thừa!")
            all_ok = False
        else:
            ok = has_shape and has_style and has_pivots
            check(ok, f"{garment}/ (shape✓ style✓ pivots✓)", f"{garment}/ thiếu subfolders")
            all_ok = all_ok and ok
    else:
        check(False, "", f"MISSING folder: {g_dir}")
        all_ok = False

# ── 3. Model Weights ──────────────────────────────────────────
print("\n[3] Model Weights:")
weights_dir = ROOT / "data" / "model_weights"
for gender in ["male", "female"]:
    wdir = weights_dir / f"t-shirt_{gender}_weights"
    if wdir.is_dir():
        for sub in ["tn_orig_lf", "tn_orig_hf", "tn_orig_ss2g"]:
            sub_path = wdir / sub / f"t-shirt_{gender}"
            check(sub_path.is_dir(), f"t-shirt_{gender}/{sub}", f"MISSING: {sub_path}")
    else:
        check(False, "", f"MISSING: {wdir}")
        all_ok = False

# ── 4. global_var.py ─────────────────────────────────────────
print("\n[4] global_var.py:")
gv = ROOT / "global_var.py"
content = gv.read_text()
has_bs = "/BS/" in content
check(not has_bs, "Paths đã được cập nhật (không còn /BS/)", "STILL has /BS/ paths — chưa cập nhật!")
all_ok = all_ok and not has_bs

# ── 5. Python imports ─────────────────────────────────────────
print("\n[5] Python packages:")
packages = {
    "torch": "PyTorch",
    "numpy": "NumPy",
    "scipy": "SciPy",
    "chumpy": "Chumpy",
}
for pkg, name in packages.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "?")
        print(f"  {OK} {name} {ver}")
    except ImportError:
        print(f"  {ERR} {name} — không cài được (cần Docker)")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
if all_ok:
    print("✅ DATA STRUCTURE OK — Sẵn sàng build Docker!")
    print("\nBước tiếp theo:")
    print("  1. Mở Docker Desktop")
    print("  2. Chạy: docker build -t tailornet-backend .")
    print("  3. Sau khi build xong: docker-compose up")
else:
    print("❌ Còn vấn đề — kiểm tra lại các mục đánh dấu ERR ở trên")
print("=" * 60)
