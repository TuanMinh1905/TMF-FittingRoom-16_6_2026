"""
measurements_to_beta.py
-----------------------
Chuyển đổi số đo cơ thể (chiều cao, cân nặng...) sang SMPL β parameters.

SMPL β vector (10 chiều) encode hình dạng cơ thể.
Mapping được xây dựng từ quan hệ nhân trắc học (anthropometric).

Tham khảo:
- SMPL paper: β[0] ~ chiều cao tổng thể, β[1] ~ cân nặng/béo gầy
- Caesar dataset correlations
"""

import numpy as np


def measurements_to_beta(height_cm: float, weight_kg: float, gender: str = 'male') -> np.ndarray:
    """
    Chuyển đổi chiều cao và cân nặng sang SMPL β vector (10 chiều).

    Args:
        height_cm: Chiều cao tính bằng cm (ví dụ: 170)
        weight_kg: Cân nặng tính bằng kg (ví dụ: 60)
        gender: 'male' hoặc 'female'

    Returns:
        beta: numpy array shape (10,) — SMPL shape parameters
    """
    beta = np.zeros(10, dtype=np.float32)

    # Chuẩn hóa về mean body (chiều cao trung bình nam: 175cm, nữ: 162cm)
    if gender == 'male':
        mean_height = 175.0
        mean_weight = 75.0
    else:
        mean_height = 162.0
        mean_weight = 60.0

    # Độ lệch so với trung bình (tính bằng đơn vị chuẩn hóa)
    height_diff = (height_cm - mean_height) / 15.0   # ±15cm = ±1 unit
    weight_diff = (weight_kg - mean_weight) / 20.0   # ±20kg = ±1 unit

    # BMI-based fat/thin dimension
    bmi = weight_kg / ((height_cm / 100.0) ** 2)
    mean_bmi = 22.5
    bmi_diff = (bmi - mean_bmi) / 5.0   # ±5 BMI points = ±1 unit

    # β[0]: chiều cao tổng thể (positive = cao hơn)
    beta[0] = np.clip(height_diff * 1.5, -3.0, 3.0)

    # β[1]: béo/gầy (positive = béo hơn — tùy theo SMPL gender model)
    beta[1] = np.clip(bmi_diff * 1.2, -3.0, 3.0)

    # β[2]: tỷ lệ thân trên/dưới
    beta[2] = np.clip(height_diff * 0.3, -2.0, 2.0)

    # β[3]: bề ngang vai
    beta[3] = np.clip(weight_diff * 0.4, -2.0, 2.0)

    # Các chiều còn lại giữ 0 (mean shape)
    return beta


def get_gamma_for_size(garment_size: str, garment_class: str = 't-shirt') -> np.ndarray:
    """
    Trả về tham số γ tương ứng với kích cỡ áo.

    Trong TailorNet, γ là vector 4 chiều encode kiểu dáng/kích cỡ áo.
    γ[0] thường liên quan đến độ rộng/chật của áo.

    Args:
        garment_size: 'XS', 'S', 'M', 'L', 'XL', 'XXL'
        garment_class: loại áo ('t-shirt', 'shirt', 'pant', 'short-pant', 'skirt')

    Returns:
        gamma: numpy array shape (4,)
    """
    # Mapping size → gamma trong khoảng [-1, 1] (range thực của dataset TailorNet)
    # ĐÃ XÁC MINH bằng đo kích thước mesh thực:
    #   gamma[0]=+1.0 → W=0.769m, H=0.717m (rộng nhất, dài nhất)
    #   gamma[0]=0.0  → W=0.729m, H=0.661m (trung bình)
    #   gamma[0]=-1.0 → W=0.694m, H=0.600m (hẹp nhất, ngắn nhất)
    # → gamma[0] DƯƠNG = áo to/rộng, gamma[0] ÂM = áo nhỏ/hẹp
    size_to_gamma = {
        'XS':  [-1.0,  0.0, 0.0, 0.0],   # hẹp + ngắn nhất
        'S':   [-0.5,  0.0, 0.0, 0.0],   # hẹp vừa
        'M':   [ 0.0,  0.0, 0.0, 0.0],   # trung bình (mean style)
        'L':   [ 0.5,  0.0, 0.0, 0.0],   # rộng vừa
        'XL':  [ 1.0,  0.0, 0.0, 0.0],   # rộng nhất — W=0.769m vs M=0.729m
        'XXL': [ 1.0,  0.5, 0.0, 0.0],   # cực rộng
    }

    gamma = np.array(
        size_to_gamma.get(garment_size.upper(), [0.0, 0.0, 0.0, 0.0]),
        dtype=np.float32
    )
    return gamma


if __name__ == '__main__':
    # Test
    beta = measurements_to_beta(height_cm=170, weight_kg=60, gender='male')
    print("Beta vector:", beta)

    gamma_m = get_gamma_for_size('M')
    gamma_xl = get_gamma_for_size('XL')
    print("Gamma M:", gamma_m)
    print("Gamma XL:", gamma_xl)
