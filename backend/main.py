"""
main.py
-------
FastAPI Backend cho TailorNet Virtual Try-On.

Endpoint chính:
    POST /try-on
    Input:  { height_cm, weight_kg, gender, garment_type, size_small, size_large }
    Output: { image_small: base64, image_large: base64, info: {...} }
"""

import sys
import os
import threading
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List

# Thêm thư mục gốc vào path để import TailorNet modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.measurements_to_beta import measurements_to_beta, get_gamma_for_size, garment_measurements_to_gamma, get_size_chart, GARMENT_SIZE_CHART
from backend.renderer import render_comparison, render_outfit_comparison
from utils.rotation import normalize_y_rotation
from utils.interpenetration import remove_interpenetration_fast
from visualization.vis_utils import get_specific_pose
from psbody.mesh import Mesh


def hex_to_rgba(hex_color: str, alpha: float = 1.0):
    """Chuyển mã hex (#RRGGBB) sang tuple RGBA float [0..1]."""
    hex_color = hex_color.lstrip('#')
    if len(hex_color) == 3:
        hex_color = ''.join(c*2 for c in hex_color)
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0
    return (r, g, b, alpha)

# ─── Size index để tính độ mảnh của body tham chiếu ────────────────────────────────
# Chỉ số size (nhỏ → lớn). Mỗi bước size kích cỡ tương ưởng ~12% chênh lệch khối lượng.
SIZE_INDEX = {'XS': 0, 'S': 1, 'M': 2, 'L': 3, 'XL': 4, 'XXL': 5}

# ─── Garment layer priority: số càng lớn = nằm ngoài ──────────────────────────────
# Áo (upper) luôn nằm ngoài quần (lower) ở vùng overlap thắt lưng
GARMENT_LAYER = {
    'pant': 0, 'short-pant': 0, 'skirt': 0,     # Bottom layer
    't-shirt': 1, 'shirt': 1, 'old-t-shirt': 1,  # Upper layer
}


def resolve_garment_overlap(garment_meshes, garment_items, eps=0.002):
    """
    Xử lý chống xuyên mesh giữa các garment (áo vs quần).

    Nguyên lý: Garment có layer cao hơn (áo) phải nằm NGOÀI garment
    có layer thấp hơn (quần) ở vùng overlap.

    Sử dụng cùng phương pháp normal-based push như remove_interpenetration_fast
    nhưng áp dụng cho garment-vs-garment thay vì garment-vs-body.

    Args:
        garment_meshes: List[(verts_np, faces_np)] - mesh data cho mỗi garment
        garment_items:  List[GarmentItem] - request items chứa garment_type
        eps: float - khoảng cách offset tối thiểu khi đẩy ra

    Returns:
        List[(verts_np, faces_np)] - mesh data đã được xử lý overlap
    """
    if len(garment_meshes) < 2:
        return garment_meshes

    # Xác định layer cho mỗi garment
    layers = []
    for g in garment_items:
        gtype = g.garment_type if hasattr(g, 'garment_type') else g
        layers.append(GARMENT_LAYER.get(gtype, 0))

    # Sắp xếp theo layer (inner → outer)
    indexed = list(enumerate(layers))
    indexed.sort(key=lambda x: x[1])

    result = list(garment_meshes)  # copy

    # Với mỗi cặp (inner, outer), đẩy outer ra ngoài inner
    for i in range(len(indexed)):
        for j in range(i + 1, len(indexed)):
            idx_inner, layer_inner = indexed[i]
            idx_outer, layer_outer = indexed[j]

            if layer_inner == layer_outer:
                continue  # Cùng layer → không cần xử lý

            inner_v, inner_f = result[idx_inner]
            outer_v, outer_f = result[idx_outer]

            # Dùng remove_interpenetration_fast:
            # "base" = inner garment (quần), "mesh" = outer garment (áo)
            # Hàm sẽ đẩy vertices của áo ra ngoài quần
            try:
                inner_mesh = Mesh(v=inner_v, f=inner_f)
                outer_mesh = Mesh(v=outer_v, f=outer_f)
                fixed_outer = remove_interpenetration_fast(outer_mesh, inner_mesh)
                result[idx_outer] = (np.array(fixed_outer.v), np.array(fixed_outer.f))
                print(f"  ✓ Resolved overlap: {garment_items[idx_outer].garment_type} over {garment_items[idx_inner].garment_type}")
            except Exception as e:
                print(f"  ⚠️ Garment overlap resolution failed: {e}")
                # Giữ nguyên mesh nếu lỗi

    return result


def get_reference_weight_for_loose(weight_kg: float, size_small: str, size_large: str) -> float:
    """
    Tính cân nặng của body tham chiếu để hiển thị áo rộng rãi (size_large panel).

    Lý thuyết: Chiếc áo size XL được thiết kế cho người to hơn.
    Khi mặc vào cơ thể nhỏ hơn, TailorNet sẽ tín toán vật lý
    và cho thấy áo rủ xuống, có khoảng cách giữa vải và cơ thể.

    Đây là đúng theo nguyên lý "Shape dependent deformation" của TailorNet.
    """
    idx_small = SIZE_INDEX.get(size_small.upper(), 2)
    idx_large = SIZE_INDEX.get(size_large.upper(), 4)
    size_diff = idx_large - idx_small  # Số bước size chênh lệch
    # Mỗi bước size: giảm cân nặng 13% (body nhỏ hơn so với chiếc áo)
    factor = max(1.0 - size_diff * 0.13, 0.55)  # Tối thiểu 55% cân nặng gốc
    return max(weight_kg * factor, 38.0)          # Tối thiểu 38kg


app = FastAPI(
    title="TailorNet Virtual Try-On API",
    description="API để thử áo ảo 3D dựa trên số đo cơ thể",
    version="1.0.0",
)

# Cho phép frontend gọi API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load TailorNet models khi khởi động ────────────────────────────────────
# Mỗi TailorNet runner load ~20 HF pivots + LF + SS2G = ~1-2GB RAM.
# Chỉ giữ TỐI ĐA 2 runner (đủ cho 1 outfit: shirt+pant).
# Khi chuyển gender → evict HẾT model cũ trước khi load model mới.
print("Loading TailorNet models...")
_models = {}                    # Cache chung (SMPL + TailorNet runners)
_tn_runner_keys = []            # LRU order cho TailorNet runners (oldest first)
_current_gender = None          # Gender đang cached
_model_lock = threading.Lock()  # Đảm bảo chỉ 1 thread load model tại 1 thời điểm


def _force_free_memory():
    """Force giải phóng RAM về OS (Linux glibc malloc_trim)."""
    import gc
    gc.collect()
    gc.collect()  # Chạy 2 lần để xử lý cyclic refs
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6')
        libc.malloc_trim(0)
        print("  💾 malloc_trim: freed memory back to OS")
    except Exception:
        pass


def _evict_all_runners():
    """Evict TẤT CẢ TailorNet runners để giải phóng RAM tối đa."""
    global _current_gender
    keys_to_evict = list(_tn_runner_keys)  # copy
    for key in keys_to_evict:
        if key in _models:
            del _models[key]
        if key in _tn_runner_keys:
            _tn_runner_keys.remove(key)
        print(f"  🗑️  Evicted model: {key}")
    if keys_to_evict:
        _force_free_memory()
    _current_gender = None


def get_tailornet_runner(garment_class: str, gender: str):
    """Cache và trả về TailorNet runner theo garment + gender.

    Chiến lược EXCLUSIVE RESOURCE:
    - Chỉ phục vụ 1 gender tại 1 thời điểm.
    - Khi chuyển gender, evict HẾT model cũ trước để giải phóng RAM tối đa.
    - Lock đảm bảo chỉ 1 thread load model → tránh race condition + OOM.
    """
    global _current_gender
    key = f"{garment_class}_{gender}"

    # Cache hit (không cần lock — đọc dict là atomic trong CPython)
    if key in _models:
        if key in _tn_runner_keys:
            _tn_runner_keys.remove(key)
            _tn_runner_keys.append(key)
        return _models[key]

    # Cache miss → cần lock để load
    with _model_lock:
        # Double-check sau khi lấy lock (thread khác có thể đã load xong)
        if key in _models:
            return _models[key]

        # Chuyển gender → xóa sạch TẤT CẢ model cũ (exclusive resource)
        if _current_gender is not None and _current_gender != gender:
            print(f"  🔄 Exclusive switch: {_current_gender} → {gender}, evicting all models")
            _evict_all_runners()

        _current_gender = gender

        # Load model mới
        try:
            from models.tailornet_model import get_best_runner
            _models[key] = get_best_runner(garment_class=garment_class, gender=gender)
            _tn_runner_keys.append(key)
            print(f"  ✓ Loaded model: {key} (cached: {len(_tn_runner_keys)})")
        except Exception as e:
            raise RuntimeError(f"Không thể load model {key}: {e}")

    return _models[key]


def get_smpl(gender: str):
    """Cache và trả về SMPL4Garment instance.
    Nếu model female không tồn tại, tự động dùng neutral thay thế.
    """
    import os
    from models.smpl4garment import SMPL4Garment

    # Kiểm tra model file tồn tại không
    model_path = f"/app/data/smpl_models/{gender}/model.pkl"
    if not os.path.exists(model_path):
        fallback = "neutral"
        print(f"  ⚠️  SMPL model '{gender}' not found — falling back to '{fallback}'")
        gender = fallback

    key = f"smpl_{gender}"
    if key not in _models:
        _models[key] = SMPL4Garment(gender=gender)
        print(f"  ✓ Loaded SMPL: {gender}")
    return _models[key]


# ─── Request / Response schemas ─────────────────────────────────────────────

class TryOnRequest(BaseModel):
    height_cm: float = Field(..., ge=140, le=220, example=170, description="Chiều cao (cm)")
    weight_kg: float = Field(..., ge=30, le=200, example=60, description="Cân nặng (kg)")
    gender: str = Field(..., pattern="^(male|female)$", example="male", description="Giới tính")
    garment_type: str = Field(
        default="t-shirt",
        example="t-shirt",
        description="Loại áo: t-shirt, shirt, pant, short-pant, skirt"
    )
    size_small: str = Field(default="M", example="M", description="Kích cỡ áo nhỏ")
    size_large: str = Field(default="XL", example="XL", description="Kích cỡ áo to")
    pose_idx: int = Field(default=0, ge=0, le=4, description="Tư thế (0=đứng thẳng, 1-4=tư thế khác)")
    extreme_demo: bool = Field(default=False, description="Chế độ cực đại")
    garment_color_hex: Optional[str] = Field(default=None, example="#2563EB", description="Mã màu hex")
    # Số đo cơ thể bổ sung (tùy chọn)
    shoulder_cm: Optional[float] = Field(default=None, description="Bề ngang vai (cm)")
    arm_length_cm: Optional[float] = Field(default=None, description="Chiều dài tay (cm)")
    bust_cm: Optional[float] = Field(default=None, description="Vòng ngực (cm)")
    waist_cm: Optional[float] = Field(default=None, description="Vòng eo (cm)")
    hip_cm: Optional[float] = Field(default=None, description="Vòng hông (cm)")
    leg_length_cm: Optional[float] = Field(default=None, description="Chiều dài chân (cm)")
    # Số đo áo/quần thực tế (từ sizeChart trong DB product)
    garment_length_cm: Optional[float] = Field(default=None, description="Chiều dài áo/quần (cm)")
    garment_chest_cm: Optional[float] = Field(default=None, description="Ngang ngực áo (cm)")
    garment_shoulder_cm: Optional[float] = Field(default=None, description="Rộng vai áo (cm)")
    garment_waist_cm: Optional[float] = Field(default=None, description="Vòng eo quần (cm)")
    garment_hip_cm: Optional[float] = Field(default=None, description="Vòng hông quần (cm)")


class TryOnResponse(BaseModel):
    image_small: str = Field(..., description="Ảnh áo nhỏ (base64 PNG)")
    image_large: str = Field(..., description="Ảnh áo to (base64 PNG)")
    info: dict = Field(..., description="Thông tin kết quả")
    mesh_data: Optional[dict] = Field(default=None, description="Mesh 3D data cho frontend Three.js")


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "TailorNet Virtual Try-On API đang chạy!",
        "docs": "/docs",
        "endpoints": {
            "POST /try-on": "Thử áo ảo",
            "GET /health": "Kiểm tra trạng thái",
        }
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "torch_available": torch.cuda.is_available(),
        "current_gender": _current_gender,
        "cached_models": list(_tn_runner_keys),
    }


# ─── Switch gender: dành toàn bộ tài nguyên cho 1 gender ────────────────────

class SwitchGenderRequest(BaseModel):
    gender: str = Field(..., pattern="^(male|female)$", example="female")


@app.post("/switch-gender")
def switch_gender(req: SwitchGenderRequest):
    """
    Chuyển đổi gender và dành TOÀN BỘ tài nguyên cho gender mới.

    Khi frontend gọi endpoint này (ngay khi user bấm Nam/Nữ):
    1. Evict HẾT model của gender cũ → giải phóng RAM
    2. Pre-load SMPL model cho gender mới (nhẹ, < 1 giây)
    3. Khi user bấm "Ấn thử đồ", chỉ còn cần load TailorNet runner (~30s)
       thay vì evict + load = giảm thời gian và tránh race condition

    Nếu gender giống hiện tại → no-op, trả về ngay.
    """
    global _current_gender

    with _model_lock:
        if _current_gender == req.gender:
            print(f"  ✅ Already on {req.gender}, no switch needed")
            return {
                "status": "ok",
                "gender": req.gender,
                "action": "no-op",
                "cached_models": list(_tn_runner_keys),
            }

        prev = _current_gender
        print(f"  🔄 /switch-gender: {prev} → {req.gender}, evicting all...")
        _evict_all_runners()
        _current_gender = req.gender

        # Pre-load SMPL (nhẹ, ~100ms) để sẵn sàng cho try-on tiếp theo
        try:
            get_smpl(req.gender)
            smpl_status = "preloaded"
        except Exception as e:
            smpl_status = f"error: {e}"
            print(f"  ⚠️  SMPL pre-load failed: {e}")

        print(f"  ✅ Switched to {req.gender} (SMPL {smpl_status})")
        return {
            "status": "ok",
            "gender": req.gender,
            "action": "switched",
            "prev_gender": prev,
            "smpl_status": smpl_status,
        }


@app.post("/try-on", response_model=TryOnResponse)
def try_on(req: TryOnRequest):
    """
    Thử áo ảo 3D.

    Nhận số đo cơ thể → tạo mesh người + 2 mesh áo (size nhỏ, size to) → render 2 ảnh PNG.
    """
    try:
        # 1. Body panel trái (hoặc body thực của user)
        if req.extreme_demo:
            # Chế độ cực đại: gầy nhất có thể — panel trái = áo rộng nhất
            h_small, w_small = 155.0, 40.0
        else:
            h_small, w_small = req.height_cm, req.weight_kg
        body_kw = dict(
            shoulder_cm=req.shoulder_cm, arm_length_cm=req.arm_length_cm,
            bust_cm=req.bust_cm, waist_cm=req.waist_cm,
            hip_cm=req.hip_cm, leg_length_cm=req.leg_length_cm,
        )
        beta_small = measurements_to_beta(
            height_cm=h_small, weight_kg=w_small, gender=req.gender, **body_kw
        )

        # 2. Body panel phải (hoặc body tham chiếu mảnh hơn)
        if req.extreme_demo:
            # Chế độ cực đại: béo/to nhất có thể — panel phải = áo chật nhất
            h_large, w_large = 192.0, 115.0
            print(f"  EXTREME DEMO: trái={h_small}cm/{w_small}kg | phải={h_large}cm/{w_large}kg")
        else:
            h_large = req.height_cm
            w_large = get_reference_weight_for_loose(
                req.weight_kg, req.size_small, req.size_large
            )
            print(f"  Body small: {w_small}kg | Body large ref: {w_large:.1f}kg")
        ref_weight = w_large
        beta_large = measurements_to_beta(
            height_cm=h_large, weight_kg=w_large, gender=req.gender, **body_kw
        )

        # 3. Lấy γ tương ứng size áo — dùng hàm mới dựa trên số đo thực tế
        gamma_small = garment_measurements_to_gamma(
            req.garment_type, req.gender, req.size_small,
            length_cm=req.garment_length_cm, chest_half_cm=req.garment_chest_cm,
            shoulder_cm=req.garment_shoulder_cm, waist_cm=req.garment_waist_cm,
            hip_cm=req.garment_hip_cm,
        )
        gamma_large = garment_measurements_to_gamma(
            req.garment_type, req.gender, req.size_large,
        )

        # 4. Lấy tư thế (theta)
        theta = get_specific_pose(req.pose_idx)
        theta_normalized = normalize_y_rotation(theta)
        theta_t = torch.from_numpy(theta_normalized[None, :].astype(np.float32))

        # 5. Load TailorNet runner
        tn_runner = get_tailornet_runner(req.garment_type, req.gender)
        smpl = get_smpl(req.gender)

        # 6. Inference áo size nhỏ (body thực)
        beta_small_t = torch.from_numpy(beta_small[None, :].astype(np.float32))
        gamma_small_t = torch.from_numpy(gamma_small[None, :].astype(np.float32))
        with torch.no_grad():
            if torch.cuda.is_available():
                pred_d_small = tn_runner.forward(
                    thetas=theta_t.cuda(), betas=beta_small_t.cuda(), gammas=gamma_small_t.cuda()
                )[0].cpu().numpy()
            else:
                pred_d_small = tn_runner.forward(
                    thetas=theta_t, betas=beta_small_t, gammas=gamma_small_t
                )[0].numpy()

        # 7. Inference áo size lớn (body tham chiếu mảnh hơn)
        beta_large_t = torch.from_numpy(beta_large[None, :].astype(np.float32))
        gamma_large_t = torch.from_numpy(gamma_large[None, :].astype(np.float32))
        with torch.no_grad():
            if torch.cuda.is_available():
                pred_d_large = tn_runner.forward(
                    thetas=theta_t.cuda(), betas=beta_large_t.cuda(), gammas=gamma_large_t.cuda()
                )[0].cpu().numpy()
            else:
                pred_d_large = tn_runner.forward(
                    thetas=theta_t, betas=beta_large_t, gammas=gamma_large_t
                )[0].numpy()

        # 8. Build SMPL meshes — mỗi panel có body riêng
        body_small, garment_small = smpl.run(
            beta=beta_small, theta=theta,
            garment_class=req.garment_type,
            garment_d=pred_d_small
        )
        # Chống xuyên mesh: đẩy garment ra ngoài body
        garment_small = remove_interpenetration_fast(garment_small, body_small)

        body_large, garment_large = smpl.run(
            beta=beta_large, theta=theta,
            garment_class=req.garment_type,
            garment_d=pred_d_large
        )
        # Chống xuyên mesh: đẩy garment ra ngoài body
        garment_large = remove_interpenetration_fast(garment_large, body_large)

        # 9. Giải mã màu từ hex (lấy từ DB sản phẩm)
        if req.garment_color_hex:
            garment_color = hex_to_rgba(req.garment_color_hex)
        else:
            garment_color = None   # renderer tự dùng màu mặc định

        # 10. Render 2 ảnh — mỗi panel dùng body của nó
        img_small_b64, img_large_b64 = render_comparison(
            body_verts=np.array(body_small.v),
            body_faces=np.array(body_small.f),
            garment_m_verts=np.array(garment_small.v),
            garment_m_faces=np.array(garment_small.f),
            garment_xl_verts=np.array(garment_large.v),
            garment_xl_faces=np.array(garment_large.f),
            body_large_verts=np.array(body_large.v),
            body_large_faces=np.array(body_large.f),
            garment_color=garment_color,
        )


        # 9. Build mesh_data cho frontend 3D viewer
        mesh_data_result = {
            "body_vertices": np.array(body_small.v).flatten().tolist(),
            "body_faces": np.array(body_small.f).flatten().tolist(),
            "garments": [
                {
                    "vertices": np.array(garment_small.v).flatten().tolist(),
                    "faces": np.array(garment_small.f).flatten().tolist(),
                    "color": list(garment_color) if garment_color else [0.2, 0.4, 0.9, 1.0],
                    "type": req.garment_type,
                }
            ],
        }

        # 10. Trả về kết quả
        return TryOnResponse(
            image_small=img_small_b64,
            image_large=img_large_b64,
            mesh_data=mesh_data_result,
            info={
                "height_cm": req.height_cm,
                "weight_kg": req.weight_kg,
                "gender": req.gender,
                "garment_type": req.garment_type,
                "size_small": req.size_small,
                "size_large": req.size_large,
                "extreme_demo": req.extreme_demo,
                "beta_small": beta_small.tolist(),
                "ref_weight_large": float(ref_weight),
                "gamma_small": gamma_small.tolist(),
                "gamma_large": gamma_large.tolist(),
                "using_gpu": torch.cuda.is_available(),
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Outfit endpoint: render cả áo lẫn quần trong 1 ảnh ─────────────────────────────

class GarmentItem(BaseModel):
    garment_type: str = Field(..., example="t-shirt", description="Loại trang phục")
    size_small: str = Field(default="M", description="Size nhỏ hơn")
    size_large: str = Field(default="XL", description="Size lớn hơn")
    color_hex: Optional[str] = Field(
        default=None,
        example="#5B8FDE",
        description="Mã màu hex của trang phục (từ database sản phẩm)"
    )
    # Số đo garment thực tế (từ sizeChart trong DB product)
    garment_length_cm: Optional[float] = Field(default=None, description="Chiều dài áo/quần (cm)")
    garment_chest_cm: Optional[float] = Field(default=None, description="Ngang ngực áo (cm)")
    garment_shoulder_cm: Optional[float] = Field(default=None, description="Rộng vai áo (cm)")
    garment_waist_cm: Optional[float] = Field(default=None, description="Vòng eo quần (cm)")
    garment_hip_cm: Optional[float] = Field(default=None, description="Vòng hông quần (cm)")


class OutfitRequest(BaseModel):
    height_cm: float = Field(..., ge=140, le=220, example=165)
    weight_kg: float = Field(..., ge=30, le=200, example=55)
    gender: str = Field(..., pattern="^(male|female)$", example="female")
    garments: List[GarmentItem] = Field(
        ...,
        min_items=1,
        max_items=3,
        description="Danh sách trang phục cần thử (tối đa 3)"
    )
    pose_idx: int = Field(default=0, ge=0, le=4)
    extreme_demo: bool = Field(default=False)
    # Số đo cơ thể bổ sung (tùy chọn)
    shoulder_cm: Optional[float] = Field(default=None)
    arm_length_cm: Optional[float] = Field(default=None)
    bust_cm: Optional[float] = Field(default=None)
    waist_cm: Optional[float] = Field(default=None)
    hip_cm: Optional[float] = Field(default=None)
    leg_length_cm: Optional[float] = Field(default=None)


class OutfitResponse(BaseModel):
    image_small: str
    image_large: str
    info: dict
    mesh_data: Optional[dict] = Field(default=None, description="Mesh 3D data cho frontend Three.js")


@app.post("/try-on-outfit", response_model=OutfitResponse)
def try_on_outfit(req: OutfitRequest):
    """
    Thử outfit ảo 3D: render nhiều loại trang phục (VD: áo + quần) cùng lúc.
    Mỗi garment được dự đoán riêng nhưng thêm vào cùng 1 scene → xuất 1 ảnh.
    """
    try:
        # Body cho panel nhỏ (body thực) và panel lớn (body tham chiếu mảnh hơn)
        if req.extreme_demo:
            # Trái = người TO NHẤT → outfit chật, ôm sát
            # Phải = người NHỎ NHẤT → outfit rộng, rủ xuống
            h_s, w_s = 192.0, 115.0
            h_l, w_l = 155.0, 40.0
        else:
            h_s, w_s = req.height_cm, req.weight_kg
            h_l = req.height_cm
            # Dùng khoảng cách size trung bình của tất cả garment
            avg_diff = sum(
                SIZE_INDEX.get(g.size_large.upper(), 4) - SIZE_INDEX.get(g.size_small.upper(), 2)
                for g in req.garments
            ) / len(req.garments)
            factor = max(1.0 - avg_diff * 0.13, 0.55)
            w_l = max(req.weight_kg * factor, 38.0)

        body_kw = dict(
            shoulder_cm=req.shoulder_cm, arm_length_cm=req.arm_length_cm,
            bust_cm=req.bust_cm, waist_cm=req.waist_cm,
            hip_cm=req.hip_cm, leg_length_cm=req.leg_length_cm,
        )
        beta_small = measurements_to_beta(h_s, w_s, req.gender, **body_kw)
        beta_large = measurements_to_beta(h_l, w_l, req.gender, **body_kw)

        theta = get_specific_pose(req.pose_idx)
        theta_normalized = normalize_y_rotation(theta)
        theta_t = torch.from_numpy(theta_normalized[None, :].astype(np.float32))
        beta_s_t = torch.from_numpy(beta_small[None, :].astype(np.float32))
        beta_l_t = torch.from_numpy(beta_large[None, :].astype(np.float32))

        smpl = get_smpl(req.gender)

        garment_meshes_small = []   # List[(verts, faces)] cho panel size nhỏ
        garment_meshes_large = []   # List[(verts, faces)] cho panel size lớn

        for g in req.garments:
            tn_runner = get_tailornet_runner(g.garment_type, req.gender)
            gamma_s = garment_measurements_to_gamma(
                g.garment_type, req.gender, g.size_small,
                length_cm=g.garment_length_cm, chest_half_cm=g.garment_chest_cm,
                shoulder_cm=g.garment_shoulder_cm, waist_cm=g.garment_waist_cm,
                hip_cm=g.garment_hip_cm,
            )
            gamma_l = garment_measurements_to_gamma(
                g.garment_type, req.gender, g.size_large,
            )
            gamma_s_t = torch.from_numpy(gamma_s[None, :].astype(np.float32))
            gamma_l_t = torch.from_numpy(gamma_l[None, :].astype(np.float32))

            with torch.no_grad():
                if torch.cuda.is_available():
                    pred_s = tn_runner.forward(
                        thetas=theta_t.cuda(), betas=beta_s_t.cuda(), gammas=gamma_s_t.cuda()
                    )[0].cpu().numpy()
                    pred_l = tn_runner.forward(
                        thetas=theta_t.cuda(), betas=beta_l_t.cuda(), gammas=gamma_l_t.cuda()
                    )[0].cpu().numpy()
                else:
                    pred_s = tn_runner.forward(
                        thetas=theta_t, betas=beta_s_t, gammas=gamma_s_t
                    )[0].numpy()
                    pred_l = tn_runner.forward(
                        thetas=theta_t, betas=beta_l_t, gammas=gamma_l_t
                    )[0].numpy()

            body_s, mesh_s = smpl.run(
                beta=beta_small, theta=theta,
                garment_class=g.garment_type, garment_d=pred_s
            )
            # Chống xuyên mesh garment vs body
            mesh_s = remove_interpenetration_fast(mesh_s, body_s)

            body_l, mesh_l = smpl.run(
                beta=beta_large, theta=theta,
                garment_class=g.garment_type, garment_d=pred_l
            )
            # Chống xuyên mesh garment vs body
            mesh_l = remove_interpenetration_fast(mesh_l, body_l)

            garment_meshes_small.append((np.array(mesh_s.v), np.array(mesh_s.f)))
            garment_meshes_large.append((np.array(mesh_l.v), np.array(mesh_l.f)))

        # Body mesh (dùng body lấy từ lần chạy cuối)
        body_verts_s = np.array(body_s.v)
        body_faces_s = np.array(body_s.f)
        body_verts_l = np.array(body_l.v)
        body_faces_l = np.array(body_l.f)

        # Lấy màu per-garment từ color_hex
        def garment_color_tuple(hex_str, lighten=False):
            if hex_str:
                rgba = hex_to_rgba(hex_str)
                if lighten:
                    r, g, b, a = rgba
                    return (min(r+0.08,1.0), min(g+0.08,1.0), min(b+0.08,1.0), a)
                return rgba
            return None

        colors_small = [garment_color_tuple(g.color_hex, lighten=True) for g in req.garments]
        colors_large = [garment_color_tuple(g.color_hex, lighten=False) for g in req.garments]
        # Loại bỏ None (garment không có hex → dùng fallback trong renderer)
        colors_small = [c for c in colors_small if c]
        colors_large = [c for c in colors_large if c]

        # Render: thêm tất cả garment mesh vào cùng scene
        img_s_b64, img_l_b64 = render_outfit_comparison(
            body_verts=body_verts_s,
            body_faces=body_faces_s,
            garment_meshes_small=garment_meshes_small,
            body_large_verts=body_verts_l,
            body_large_faces=body_faces_l,
            garment_meshes_large=garment_meshes_large,
            garment_colors_small=colors_small if colors_small else None,
            garment_colors_large=colors_large if colors_large else None,
        )

        # Build mesh_data cho frontend 3D viewer
        garments_3d = []
        for idx, g in enumerate(req.garments):
            gv, gf = garment_meshes_small[idx]
            color = garment_color_tuple(g.color_hex) if g.color_hex else [0.2, 0.4, 0.9, 1.0]
            garments_3d.append({
                "vertices": gv.flatten().tolist(),
                "faces": gf.flatten().tolist(),
                "color": list(color) if isinstance(color, tuple) else color,
                "type": g.garment_type,
            })

        mesh_data_result = {
            "body_vertices": body_verts_s.flatten().tolist(),
            "body_faces": body_faces_s.flatten().tolist(),
            "garments": garments_3d,
        }

        return OutfitResponse(
            image_small=img_s_b64,
            image_large=img_l_b64,
            mesh_data=mesh_data_result,
            info={
                "height_cm": req.height_cm,
                "weight_kg": req.weight_kg,
                "gender": req.gender,
                "garments": [g.dict() for g in req.garments],
                "extreme_demo": req.extreme_demo,
                "using_gpu": torch.cuda.is_available(),
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
