"""
measurements_to_beta.py
-----------------------
Chuyển đổi số đo cơ thể thực tế (cm/kg) sang SMPL β parameters (10 chiều).

Hỗ trợ:
  - Chiều cao, cân nặng (bắt buộc)
  - Bề ngang vai, chiều dài tay, vòng ngực, vòng eo, vòng hông, chiều dài chân (tùy chọn)

LƯU Ý VỀ DẤU (SIGN CONVENTION) cho file .pkl SMPL v1.1.0:
    β ÂM = lớn hơn / béo hơn, β DƯƠNG = nhỏ hơn / gầy hơn
"""

import numpy as np

# ── Giá trị trung bình và scale cho từng số đo ──────────────────────────────
#    mean: giá trị trung bình (trung tính), scale: ±scale = ±1 beta unit
BODY_PARAMS = {
    'male': {
        'height':    {'mean': 175.0, 'scale': 15.0},
        'weight':    {'mean':  75.0, 'scale': 20.0},
        'bmi':       {'mean':  22.5, 'scale':  5.0},
        'shoulder':  {'mean':  46.0, 'scale':  5.0},
        'arm':       {'mean':  60.0, 'scale':  5.0},
        'bust':      {'mean':  96.0, 'scale': 10.0},
        'waist':     {'mean':  82.0, 'scale': 10.0},
        'hip':       {'mean':  96.0, 'scale': 10.0},
        'leg':       {'mean':  80.0, 'scale':  8.0},
    },
    'female': {
        'height':    {'mean': 162.0, 'scale': 12.0},
        'weight':    {'mean':  60.0, 'scale': 15.0},
        'bmi':       {'mean':  22.0, 'scale':  5.0},
        'shoulder':  {'mean':  38.0, 'scale':  4.0},
        'arm':       {'mean':  55.0, 'scale':  5.0},
        'bust':      {'mean':  88.0, 'scale': 10.0},
        'waist':     {'mean':  70.0, 'scale': 10.0},
        'hip':       {'mean':  98.0, 'scale': 10.0},
        'leg':       {'mean':  74.0, 'scale':  7.0},
    },
}


def _norm(value, mean, scale, strength=1.0, clip_val=3.0):
    """Chuẩn hóa và đảo dấu theo sign convention SMPL model."""
    diff = (value - mean) / scale
    return float(np.clip(-diff * strength, -clip_val, clip_val))


def measurements_to_beta(
    height_cm: float,
    weight_kg: float,
    gender: str = 'male',
    shoulder_cm: float = None,
    arm_length_cm: float = None,
    bust_cm: float = None,
    waist_cm: float = None,
    hip_cm: float = None,
    leg_length_cm: float = None,
) -> np.ndarray:
    """
    Chuyển đổi số đo cơ thể thực tế sang SMPL β vector (10 chiều).

    Args:
        height_cm:     Chiều cao (cm), VD: 170
        weight_kg:     Cân nặng (kg), VD: 65
        gender:        'male' hoặc 'female'
        shoulder_cm:   Bề ngang vai (cm), VD: 45
        arm_length_cm: Chiều dài tay (cm), VD: 60
        bust_cm:       Vòng ngực (cm), VD: 95
        waist_cm:      Vòng eo/bụng (cm), VD: 80
        hip_cm:        Vòng hông (cm), VD: 95
        leg_length_cm: Chiều dài chân (cm), VD: 80

    Returns:
        beta: numpy array shape (10,) — SMPL shape parameters
    """
    beta = np.zeros(10, dtype=np.float32)
    p = BODY_PARAMS.get(gender, BODY_PARAMS['male'])

    # BMI
    bmi = weight_kg / ((height_cm / 100.0) ** 2)

    # β[0]: Chiều cao tổng thể — tác động RẤT MẠNH
    beta[0] = _norm(height_cm, p['height']['mean'], p['height']['scale'], 2.5)

    # β[1]: Béo/gầy (BMI-based) — tác động RẤT MẠNH
    beta[1] = _norm(bmi, p['bmi']['mean'], p['bmi']['scale'], 2.0)

    # Nếu có vòng eo hoặc vòng ngực, bổ sung vào β[1] (béo/gầy)
    if waist_cm is not None:
        waist_diff = (waist_cm - p['waist']['mean']) / p['waist']['scale']
        beta[1] += float(np.clip(-waist_diff * 0.8, -1.5, 1.5))
    if bust_cm is not None:
        bust_diff = (bust_cm - p['bust']['mean']) / p['bust']['scale']
        beta[1] += float(np.clip(-bust_diff * 0.5, -1.0, 1.0))
    beta[1] = float(np.clip(beta[1], -3.0, 3.0))

    # β[2]: Tỷ lệ thân trên/dưới
    if leg_length_cm is not None:
        # Chân dài so với chiều cao → thân ngắn hơn
        leg_ratio = leg_length_cm / height_cm
        mean_ratio = p['leg']['mean'] / p['height']['mean']
        beta[2] = float(np.clip(-(leg_ratio - mean_ratio) / 0.03 * 1.5, -3.0, 3.0))
    else:
        beta[2] = _norm(height_cm, p['height']['mean'], p['height']['scale'], 0.5, 2.0)

    # β[3]: Bề ngang vai — tác động MẠNH
    if shoulder_cm is not None:
        beta[3] = _norm(shoulder_cm, p['shoulder']['mean'], p['shoulder']['scale'], 2.0)
    else:
        weight_diff = (weight_kg - p['weight']['mean']) / p['weight']['scale']
        beta[3] = float(np.clip(-weight_diff * 0.6, -2.5, 2.5))

    # β[4]: Vòng hông — tác động MẠNH
    if hip_cm is not None:
        beta[4] = _norm(hip_cm, p['hip']['mean'], p['hip']['scale'], 2.0)

    # β[5]: Chiều dài tay — tác động MẠNH
    if arm_length_cm is not None:
        beta[5] = _norm(arm_length_cm, p['arm']['mean'], p['arm']['scale'], 2.0)

    # β[6]: Chiều dài chân — tác động MẠNH
    if leg_length_cm is not None:
        beta[6] = _norm(leg_length_cm, p['leg']['mean'], p['leg']['scale'], 2.0)

    # β[7]: Vòng ngực — tác động MẠNH
    if bust_cm is not None:
        beta[7] = _norm(bust_cm, p['bust']['mean'], p['bust']['scale'], 2.0)

    # β[8]: Vòng eo/bụng — tác động MẠNH
    if waist_cm is not None:
        beta[8] = _norm(waist_cm, p['waist']['mean'], p['waist']['scale'], 2.0)

    # β[9]: để 0 (mean shape)

    # Log để debug
    print(f"  [BETA] h={height_cm}, w={weight_kg}, shoulder={shoulder_cm}, "
          f"arm={arm_length_cm}, bust={bust_cm}, waist={waist_cm}, "
          f"hip={hip_cm}, leg={leg_length_cm}")
    print(f"  [BETA] result = {beta}")

    return beta


# ══════════════════════════════════════════════════════════════════════════════
# BẢNG SIZE CHART THỰC TẾ (cm) — Quy ước TMF
# ══════════════════════════════════════════════════════════════════════════════
#
# Các số đo này là tiêu chuẩn nội bộ của TMF (Tuấn Minh Fashion).
# Dùng chung cho mọi sản phẩm cùng loại (áo hoặc quần).
#
# ÁO (t-shirt, shirt):
#   - length_cm:     Chiều dài áo (đo từ đỉnh vai xuống lai áo)
#   - chest_half_cm: Nửa vòng ngực (ngang ngực, đo 1 mặt áo trải phẳng)
#   - shoulder_cm:   Chiều rộng vai (đo ngang từ đường may vai trái sang phải)
#
# QUẦN (pant):
#   - length_cm: Chiều dài quần (đo từ cạp đến lai quần)
#   - waist_cm:  Vòng eo (chu vi)
#   - hip_cm:    Vòng hông (chu vi)
# ──────────────────────────────────────────────────────────────────────────────

GARMENT_SIZE_CHART = {
    # ── Áo ────────────────────────────────────────────────────────────────
    't-shirt': {
        'male': {
            'S':  {'length_cm': 64, 'chest_half_cm': 44, 'shoulder_cm': 40},
            'M':  {'length_cm': 67, 'chest_half_cm': 47, 'shoulder_cm': 43},
            'L':  {'length_cm': 70, 'chest_half_cm': 50, 'shoulder_cm': 46},
            'XL': {'length_cm': 73, 'chest_half_cm': 53, 'shoulder_cm': 49},
        },
        'female': {
            'S':  {'length_cm': 58, 'chest_half_cm': 40, 'shoulder_cm': 36},
            'M':  {'length_cm': 61, 'chest_half_cm': 43, 'shoulder_cm': 38},
            'L':  {'length_cm': 64, 'chest_half_cm': 46, 'shoulder_cm': 40},
            'XL': {'length_cm': 67, 'chest_half_cm': 49, 'shoulder_cm': 42},
        },
    },
    'shirt': {
        'male': {
            'S':  {'length_cm': 64, 'chest_half_cm': 44, 'shoulder_cm': 40},
            'M':  {'length_cm': 67, 'chest_half_cm': 47, 'shoulder_cm': 43},
            'L':  {'length_cm': 70, 'chest_half_cm': 50, 'shoulder_cm': 46},
            'XL': {'length_cm': 73, 'chest_half_cm': 53, 'shoulder_cm': 49},
        },
        'female': {
            'S':  {'length_cm': 58, 'chest_half_cm': 40, 'shoulder_cm': 36},
            'M':  {'length_cm': 61, 'chest_half_cm': 43, 'shoulder_cm': 38},
            'L':  {'length_cm': 64, 'chest_half_cm': 46, 'shoulder_cm': 40},
            'XL': {'length_cm': 67, 'chest_half_cm': 49, 'shoulder_cm': 42},
        },
    },
    # ── Quần ──────────────────────────────────────────────────────────────
    'pant': {
        'male': {
            'S':  {'length_cm': 98,  'waist_cm': 72, 'hip_cm': 90},
            'M':  {'length_cm': 100, 'waist_cm': 78, 'hip_cm': 96},
            'L':  {'length_cm': 102, 'waist_cm': 84, 'hip_cm': 102},
            'XL': {'length_cm': 104, 'waist_cm': 90, 'hip_cm': 108},
        },
        'female': {
            'S':  {'length_cm': 92, 'waist_cm': 64, 'hip_cm': 86},
            'M':  {'length_cm': 94, 'waist_cm': 70, 'hip_cm': 92},
            'L':  {'length_cm': 96, 'waist_cm': 76, 'hip_cm': 98},
            'XL': {'length_cm': 98, 'waist_cm': 82, 'hip_cm': 104},
        },
    },
}


def get_size_chart(garment_class: str, gender: str, size_label: str) -> dict:
    """
    Tra bảng size chart, trả về dict số đo thực tế (cm).

    Returns:
        dict hoặc None nếu không tìm thấy.
        VD: {'length_cm': 67, 'chest_half_cm': 47, 'shoulder_cm': 43}
    """
    gc = garment_class.lower()
    g = gender.lower()
    s = size_label.upper()
    return GARMENT_SIZE_CHART.get(gc, {}).get(g, {}).get(s, None)


def garment_measurements_to_gamma(
    garment_class: str,
    gender: str,
    size_label: str,
    # Cho phép override số đo cụ thể (từ DB product sizeChart)
    length_cm: float = None,
    chest_half_cm: float = None,
    shoulder_cm: float = None,
    waist_cm: float = None,
    hip_cm: float = None,
) -> np.ndarray:
    """
    Chuyển số đo thực tế áo/quần (cm) → TailorNet γ vector (4 chiều).

    Nguyên tắc:
        - Size M = γ = [0, 0, 0, 0]  (mean style trong TailorNet)
        - Mỗi cm chênh lệch so với M → tạo ra 1 delta γ tỉ lệ
        - γ[0]: độ rộng/chật tổng thể (ngang ngực hoặc vòng eo)
        - γ[1]: chiều dài áo/quần
        - γ[2], γ[3]: dự phòng

    Hệ số quy đổi (calibration):
        - ÁO: mỗi 3cm ngang ngực ≈ 0.5 γ[0], mỗi 3cm dài áo ≈ 0.3 γ[1]
        - QUẦN: mỗi 6cm vòng eo ≈ 0.5 γ[0], mỗi 2cm dài quần ≈ 0.3 γ[1]

    Args:
        garment_class: 't-shirt', 'shirt', 'pant'
        gender: 'male', 'female'
        size_label: 'S', 'M', 'L', 'XL'
        length_cm, chest_half_cm, ...: override số đo (nếu None → tra bảng)

    Returns:
        gamma: numpy array shape (4,)
    """
    gamma = np.zeros(4, dtype=np.float32)

    # Tra bảng size chart cho size hiện tại và size M (mean)
    chart = get_size_chart(garment_class, gender, size_label)
    mean_chart = get_size_chart(garment_class, gender, 'M')

    if chart is None or mean_chart is None:
        # Fallback: dùng hàm cũ nếu không tìm thấy size chart
        print(f"  [GAMMA] Không có size chart cho {garment_class}/{gender}/{size_label} → fallback")
        return get_gamma_for_size(size_label, garment_class)

    # Override bằng số đo cụ thể nếu có (từ DB product)
    if garment_class in ('t-shirt', 'shirt'):
        cur_chest = chest_half_cm if chest_half_cm is not None else chart.get('chest_half_cm', 47)
        cur_length = length_cm if length_cm is not None else chart.get('length_cm', 67)
        cur_shoulder = shoulder_cm if shoulder_cm is not None else chart.get('shoulder_cm', 43)
        mean_chest = mean_chart['chest_half_cm']
        mean_length = mean_chart['length_cm']
        mean_shoulder = mean_chart['shoulder_cm']

        # γ[0] = độ rộng: dựa trên ngang ngực + vai
        chest_diff = (cur_chest - mean_chest)
        shoulder_diff = (cur_shoulder - mean_shoulder)
        # Mỗi 3cm ngang ngực = ~0.5 gamma, shoulder bổ trợ
        gamma[0] = np.clip((chest_diff / 3.0) * 0.5 + (shoulder_diff / 3.0) * 0.15, -2.0, 2.0)

        # γ[1] = chiều dài: dựa trên dài áo
        length_diff = (cur_length - mean_length)
        gamma[1] = np.clip((length_diff / 3.0) * 0.3, -1.5, 1.5)

    elif garment_class == 'pant':
        cur_waist = waist_cm if waist_cm is not None else chart.get('waist_cm', 78)
        cur_hip = hip_cm if hip_cm is not None else chart.get('hip_cm', 96)
        cur_length = length_cm if length_cm is not None else chart.get('length_cm', 100)
        mean_waist = mean_chart['waist_cm']
        mean_hip = mean_chart['hip_cm']
        mean_length = mean_chart['length_cm']

        # γ[0] = độ rộng: dựa trên vòng eo + vòng hông
        waist_diff = (cur_waist - mean_waist)
        hip_diff = (cur_hip - mean_hip)
        gamma[0] = np.clip((waist_diff / 6.0) * 0.5 + (hip_diff / 6.0) * 0.2, -2.0, 2.0)

        # γ[1] = chiều dài quần
        length_diff = (cur_length - mean_length)
        gamma[1] = np.clip((length_diff / 2.0) * 0.3, -1.5, 1.5)

    print(f"  [GAMMA] {garment_class}/{gender}/{size_label}: γ = [{gamma[0]:.3f}, {gamma[1]:.3f}, {gamma[2]:.3f}, {gamma[3]:.3f}]")
    return gamma


def get_gamma_for_size(garment_size: str, garment_class: str = 't-shirt') -> np.ndarray:
    """
    [LEGACY / FALLBACK] Trả về γ dựa trên size label đơn giản.

    Dùng khi không có size chart hoặc garment_class không được hỗ trợ.
    Hàm mới nên dùng: garment_measurements_to_gamma()
    """
    size_to_gamma = {
        'XS':  [-1.0,  0.0, 0.0, 0.0],
        'S':   [-0.5,  0.0, 0.0, 0.0],
        'M':   [ 0.0,  0.0, 0.0, 0.0],
        'L':   [ 0.5,  0.0, 0.0, 0.0],
        'XL':  [ 1.0,  0.0, 0.0, 0.0],
        'XXL': [ 1.0,  0.5, 0.0, 0.0],
    }
    gamma = np.array(
        size_to_gamma.get(garment_size.upper(), [0.0, 0.0, 0.0, 0.0]),
        dtype=np.float32
    )
    return gamma


if __name__ == '__main__':
    # Test beta
    beta = measurements_to_beta(
        height_cm=170, weight_kg=60, gender='male',
        shoulder_cm=44, bust_cm=92, waist_cm=78, hip_cm=94,
        arm_length_cm=58, leg_length_cm=78,
    )
    print("Beta vector:", beta)

    # Test gamma mới vs cũ
    print("\n── So sánh gamma mới vs cũ ──")
    for gc in ['t-shirt', 'pant']:
        for size in ['S', 'M', 'L', 'XL']:
            g_old = get_gamma_for_size(size, gc)
            g_new = garment_measurements_to_gamma(gc, 'male', size)
            print(f"  {gc:8s} {size:2s}:  OLD={g_old}  NEW={g_new}")
