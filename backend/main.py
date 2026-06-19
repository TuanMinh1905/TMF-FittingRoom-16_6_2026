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
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List

# Thêm thư mục gốc vào path để import TailorNet modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.measurements_to_beta import measurements_to_beta, get_gamma_for_size
from backend.renderer import render_comparison, render_outfit_comparison
from utils.rotation import normalize_y_rotation
from visualization.vis_utils import get_specific_pose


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

# ─── Load TailorNet models khi khởi động (chỉ load 1 lần) ──────────────────
print("Loading TailorNet models...")
_models = {}


def get_tailornet_runner(garment_class: str, gender: str):
    """Cache và trả về TailorNet runner theo garment + gender."""
    key = f"{garment_class}_{gender}"
    if key not in _models:
        try:
            from models.tailornet_model import get_best_runner
            _models[key] = get_best_runner(garment_class=garment_class, gender=gender)
            print(f"  ✓ Loaded model: {key}")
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
    extreme_demo: bool = Field(default=False, description="Chế độ cực đại: trái=người gầy nhất, phải=người béo nhất cùng chiếc áo")
    garment_color_hex: Optional[str] = Field(
        default=None,
        example="#2563EB",
        description="Mã màu hex của sản phẩm (đọc từ DB). Nếu None, dùng màu mặc định."
    )


class TryOnResponse(BaseModel):
    image_small: str = Field(..., description="Ảnh áo nhỏ (base64 PNG)")
    image_large: str = Field(..., description="Ảnh áo to (base64 PNG)")
    info: dict = Field(..., description="Thông tin kết quả")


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
    return {"status": "ok", "torch_available": torch.cuda.is_available()}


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
        beta_small = measurements_to_beta(
            height_cm=h_small,
            weight_kg=w_small,
            gender=req.gender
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
            height_cm=h_large,
            weight_kg=w_large,
            gender=req.gender
        )

        # 3. Lấy γ tương ứng size áo (gamma điều chỉnh canonical shape của áo)
        gamma_small = get_gamma_for_size(req.size_small, req.garment_type)
        gamma_large = get_gamma_for_size(req.size_large, req.garment_type)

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
        body_large, garment_large = smpl.run(
            beta=beta_large, theta=theta,
            garment_class=req.garment_type,
            garment_d=pred_d_large
        )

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


        # 9. Trả về kết quả
        return TryOnResponse(
            image_small=img_small_b64,
            image_large=img_large_b64,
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


class OutfitResponse(BaseModel):
    image_small: str
    image_large: str
    info: dict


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

        beta_small = measurements_to_beta(h_s, w_s, req.gender)
        beta_large = measurements_to_beta(h_l, w_l, req.gender)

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
            gamma_s = get_gamma_for_size(g.size_small, g.garment_type)
            gamma_l = get_gamma_for_size(g.size_large, g.garment_type)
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
            body_l, mesh_l = smpl.run(
                beta=beta_large, theta=theta,
                garment_class=g.garment_type, garment_d=pred_l
            )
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

        return OutfitResponse(
            image_small=img_s_b64,
            image_large=img_l_b64,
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
