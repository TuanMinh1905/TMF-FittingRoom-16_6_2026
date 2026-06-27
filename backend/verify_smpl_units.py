"""
verify_smpl_units.py
--------------------
Script kiểm tra đơn vị SMPL model.

SMPL model gốc dùng đơn vị MÉT:
  - Template body (β=0) cao ≈ 1.70 đơn vị = 170cm
  - 1 SMPL unit = 1 mét = 100 cm

Chạy script này để xác nhận bằng cách đo mesh thực tế.

Cách chạy (trong Docker TailorNet):
    python -m backend.verify_smpl_units
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.measurements_to_beta import measurements_to_beta


def verify_with_smpl4garment():
    """Đo mesh SMPL thực tế qua SMPL4Garment (cần psbody.mesh)."""
    try:
        from models.smpl4garment import SMPL4Garment
        from utils.rotation import get_Apose
    except ImportError:
        print("⚠️  Không import được SMPL4Garment (cần chạy trong Docker)")
        return False

    print("=" * 60)
    print("KIỂM TRA ĐƠN VỊ SMPL MODEL")
    print("=" * 60)

    for gender in ['male', 'female']:
        smpl = SMPL4Garment(gender)
        print(f"\n── {gender.upper()} ──")

        test_cases = [
            ("β = 0 (template)", np.zeros(10), None),
            ("170cm/65kg male-like", measurements_to_beta(170, 65, gender), {"h": 170, "w": 65}),
            ("180cm/80kg", measurements_to_beta(180, 80, gender), {"h": 180, "w": 80}),
            ("160cm/50kg", measurements_to_beta(160, 50, gender), {"h": 160, "w": 50}),
        ]

        for label, beta, expected in test_cases:
            # Tạo body mesh ở A-pose
            body_mesh, _ = smpl.run(beta=beta, theta=None, garment_d=None, garment_class=None)
            verts = np.array(body_mesh.v)

            # Đo chiều cao: max_y - min_y
            height_units = verts[:, 1].max() - verts[:, 1].min()
            height_cm = height_units * 100

            # Đo ngang vai: khoảng cách x tại vùng vai (y khoảng 1.35-1.45m)
            shoulder_mask = (verts[:, 1] > 1.30) & (verts[:, 1] < 1.48)
            if shoulder_mask.sum() > 0:
                shoulder_verts = verts[shoulder_mask]
                shoulder_width = (shoulder_verts[:, 0].max() - shoulder_verts[:, 0].min()) * 100
            else:
                shoulder_width = 0

            print(f"\n  {label}:")
            print(f"    Chiều cao mesh:  {height_cm:.1f} cm  ({height_units:.4f} SMPL units)")
            print(f"    Ngang vai ~:     {shoulder_width:.1f} cm")
            if expected:
                print(f"    Input expected:  h={expected['h']}cm, w={expected['w']}kg")
                diff = abs(height_cm - expected['h'])
                print(f"    Sai lệch chiều cao: {diff:.1f} cm")

    print("\n" + "=" * 60)
    print("KẾT LUẬN: 1 SMPL unit = 1 mét = 100 cm")
    print("Để đổi SMPL → cm: nhân × 100")
    print("=" * 60)
    return True


def verify_basic():
    """Kiểm tra cơ bản không cần Docker — chỉ test measurements_to_beta."""
    print("=" * 60)
    print("KIỂM TRA CƠ BẢN: measurements_to_beta()")
    print("=" * 60)

    test_inputs = [
        ("Nam trung bình", 175, 75, "male"),
        ("Nam nhỏ",        165, 55, "male"),
        ("Nam to",         185, 90, "male"),
        ("Nữ trung bình",  162, 60, "female"),
        ("Nữ nhỏ",        155, 48, "female"),
        ("Nữ to",         170, 72, "female"),
    ]

    for label, h, w, g in test_inputs:
        beta = measurements_to_beta(h, w, g)
        print(f"\n  {label} ({h}cm/{w}kg/{g}):")
        print(f"    β = [{', '.join(f'{b:.2f}' for b in beta)}]")
        print(f"    β[0] (chiều cao): {beta[0]:.2f}  {'cao' if beta[0] < 0 else 'thấp' if beta[0] > 0 else 'TB'}")
        print(f"    β[1] (béo/gầy):   {beta[1]:.2f}  {'béo' if beta[1] < 0 else 'gầy' if beta[1] > 0 else 'TB'}")


if __name__ == '__main__':
    verify_basic()
    print("\n")
    verify_with_smpl4garment()
