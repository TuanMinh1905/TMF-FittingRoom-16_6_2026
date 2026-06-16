"""
renderer.py
-----------
Render mesh 3D (body + garment) thành ảnh PNG.
Dùng pyrender với offscreen rendering (không cần display/GPU).

Cải tiến lighting để hiển thị nếp nhăn như TailorNet demo:
  - Smooth vertex normals (trimesh tính tự động)
  - Ambient rất thấp để tạo shadow tương phản
  - 3 nguồn sáng từ nhiều góc (key, fill, rim)
"""

import os
import numpy as np

# QUAN TRỌNG: set TRƯỚC khi import pyrender
os.environ['PYOPENGL_PLATFORM'] = 'osmesa'

import pyrender
import trimesh
from PIL import Image
import io
import base64


def mesh_to_pyrender(vertices: np.ndarray, faces: np.ndarray,
                     color=(0.8, 0.7, 0.6, 1.0), smooth=True):
    """
    Chuyển vertices + faces sang pyrender Mesh.
    smooth=True: tính vertex normals để hiển thị nếp nhăn.
    """
    tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)

    if smooth:
        # Tính smooth vertex normals — quan trọng để thấy nếp nhăn
        tri_mesh = tri_mesh.smoothed()

    mesh = pyrender.Mesh.from_trimesh(
        tri_mesh,
        smooth=smooth,
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=color,
            metallicFactor=0.0,
            roughnessFactor=0.85,   # Cloth-like: matte, không bóng
            alphaMode='OPAQUE',
        )
    )
    return mesh


def render_body_and_garment(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    garment_verts: np.ndarray,
    garment_faces: np.ndarray,
    img_width: int = 512,
    img_height: int = 768,
    garment_color=(0.55, 0.65, 0.85, 1.0),
) -> np.ndarray:
    """
    Render body + garment từ góc nhìn mặt trước.
    Dùng 3-point lighting để thấy rõ nếp nhăn và độ sâu.

    Returns:
        image: numpy array (H, W, 3) RGB image
    """
    # Ambient rất thấp để bóng đổ rõ → thấy nếp nhăn
    scene = pyrender.Scene(
        bg_color=[0.18, 0.18, 0.18, 1.0],   # Nền tối như TailorNet demo
        ambient_light=[0.06, 0.06, 0.06]     # Ambient cực thấp
    )

    # Body mesh (màu da nhạt)
    body_mesh = mesh_to_pyrender(body_verts, body_faces,
                                 color=(0.85, 0.70, 0.52, 1.0), smooth=True)
    scene.add(body_mesh)

    # Garment mesh (smooth normals để thấy nếp gấp)
    gar_mesh = mesh_to_pyrender(garment_verts, garment_faces,
                                color=garment_color, smooth=True)
    scene.add(gar_mesh)

    # Tính bounding box để đặt camera
    all_verts = np.concatenate([body_verts, garment_verts], axis=0)
    center = all_verts.mean(axis=0)
    extent = all_verts.max(axis=0) - all_verts.min(axis=0)
    max_extent = max(extent[0], extent[1])
    camera_distance = max_extent * 1.85

    # Camera nhìn từ phía trước
    camera_pose = np.array([
        [1, 0, 0, center[0]],
        [0, 1, 0, center[1]],
        [0, 0, 1, center[2] + camera_distance],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    scene.add(camera, pose=camera_pose)

    # ── 3-point lighting setup (như TailorNet demo) ──────────────────────
    # 1. Key light: từ trên-trước-phải (ánh sáng chính, tạo shadow chính)
    key_light = pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=4.5)
    key_pose = np.eye(4, dtype=np.float32)
    key_pose[:3, 3] = [center[0] + 1.0, center[1] + 2.0, center[2] + camera_distance]
    # Xoay nhẹ về phía người
    key_pose[:3, 0] = [1, 0, 0]
    key_pose[:3, 1] = [0, 0.94, -0.34]
    key_pose[:3, 2] = [0, 0.34,  0.94]
    scene.add(key_light, pose=key_pose)

    # 2. Fill light: từ bên trái, yếu hơn (làm mềm shadow)
    fill_light = pyrender.DirectionalLight(color=[0.75, 0.80, 1.0], intensity=2.0)
    fill_pose = np.eye(4, dtype=np.float32)
    fill_pose[:3, 3] = [center[0] - 1.5, center[1] + 0.5, center[2] + camera_distance * 0.6]
    fill_pose[:3, 0] = [1, 0, 0]
    fill_pose[:3, 1] = [0, 1, 0]
    fill_pose[:3, 2] = [0, 0, 1]
    scene.add(fill_light, pose=fill_pose)

    # 3. Rim light: từ phía sau để tách body khỏi background
    rim_light = pyrender.DirectionalLight(color=[0.9, 0.9, 1.0], intensity=1.5)
    rim_pose = np.eye(4, dtype=np.float32)
    rim_pose[:3, 3] = [center[0], center[1] + 1.0, center[2] - camera_distance * 0.8]
    rim_pose[:3, 0] = [1, 0, 0]
    rim_pose[:3, 1] = [0, -1, 0]
    rim_pose[:3, 2] = [0, 0, -1]
    scene.add(rim_light, pose=rim_pose)

    # Render
    renderer = pyrender.OffscreenRenderer(
        viewport_width=img_width,
        viewport_height=img_height
    )
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    renderer.delete()

    return color  # numpy array (H, W, 3)


def image_to_base64(img_array: np.ndarray) -> str:
    """Chuyển numpy image array sang base64 string để trả về API."""
    img = Image.fromarray(img_array.astype(np.uint8))
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def render_comparison(
    body_verts, body_faces,
    garment_m_verts, garment_m_faces,
    garment_xl_verts, garment_xl_faces,
    body_large_verts=None, body_large_faces=None,
    garment_color=None,    # Tuple RGBA từ hex DB, hoặc None = dùng màu mặc định
) -> tuple:
    """
    Render 2 ảnh: áo size nhỏ (body thực) và áo size lớn (body tham chiếu mảnh hơn).
    Nếu garment_color được truyền vào (từ mã màu DB sản phẩm), dùng màu đó.
    Mỗi panel dùng body riêng → TailorNet tính vật lý thật, không scale tay.

    Returns:
        (img_m_b64, img_xl_b64): base64 encoded PNG strings
    """
    # Màu cho 2 panel: cùng màu sản phẩm, panel nhỏ sáng hơn nhẹ
    if garment_color:
        r, g, b, a = garment_color
        color_small = (min(r + 0.08, 1.0), min(g + 0.08, 1.0), min(b + 0.08, 1.0), a)
        color_large = garment_color
    else:
        color_small = (0.72, 0.82, 0.96, 1.0)   # Xanh pastel mặc định
        color_large = (0.92, 0.88, 0.86, 1.0)   # Trắng ngà mặc định

    img_m = render_body_and_garment(
        body_verts, body_faces,
        garment_m_verts, garment_m_faces,
        garment_color=color_small,
    )

    # Panel size lớn: dùng body tham chiếu mảnh hơn (nếu có)
    bv = body_large_verts if body_large_verts is not None else body_verts
    bf = body_large_faces if body_large_faces is not None else body_faces
    img_xl = render_body_and_garment(
        bv, bf,
        garment_xl_verts, garment_xl_faces,
        garment_color=color_large,
    )

    return image_to_base64(img_m), image_to_base64(img_xl)




# Multi-garment outfit rendering

# Colours per garment slot in an outfit
GARMENT_COLORS_SMALL = [
    (0.72, 0.82, 0.96, 1.0),
    (0.40, 0.42, 0.55, 1.0),
    (0.85, 0.72, 0.60, 1.0),
]
GARMENT_COLORS_LARGE = [
    (0.92, 0.88, 0.86, 1.0),
    (0.35, 0.38, 0.48, 1.0),
    (0.78, 0.65, 0.55, 1.0),
]


def render_outfit_panel(body_verts, body_faces, garment_meshes, garment_colors,
                         img_width=512, img_height=768):
    import numpy as _np
    scene = pyrender.Scene(bg_color=[0.18, 0.18, 0.18, 1.0], ambient_light=[0.06, 0.06, 0.06])
    scene.add(mesh_to_pyrender(body_verts, body_faces, color=(0.85, 0.70, 0.52, 1.0), smooth=True))
    for i, (gv, gf) in enumerate(garment_meshes):
        scene.add(mesh_to_pyrender(gv, gf, color=garment_colors[i % len(garment_colors)], smooth=True))
    all_v = _np.concatenate([body_verts] + [v for v, _ in garment_meshes], axis=0)
    center = all_v.mean(axis=0)
    extent = all_v.max(axis=0) - all_v.min(axis=0)
    cam_d = max(extent[0], extent[1]) * 1.85
    cp = _np.array([[1,0,0,center[0]],[0,1,0,center[1]],[0,0,1,center[2]+cam_d],[0,0,0,1]], dtype=_np.float32)
    scene.add(pyrender.PerspectiveCamera(yfov=_np.pi/4.0), pose=cp)
    kp = _np.eye(4, dtype=_np.float32); kp[:3,3]=[center[0]+1, center[1]+2, center[2]+cam_d]; kp[:3,1]=[0,.94,-.34]; kp[:3,2]=[0,.34,.94]
    scene.add(pyrender.DirectionalLight(color=[1,0.98,0.95], intensity=4.5), pose=kp)
    fp = _np.eye(4, dtype=_np.float32); fp[:3,3]=[center[0]-1.5,center[1]+.5,center[2]+cam_d*.6]
    scene.add(pyrender.DirectionalLight(color=[0.75,0.8,1], intensity=2.0), pose=fp)
    rp = _np.eye(4, dtype=_np.float32); rp[:3,3]=[center[0],center[1]+1,center[2]-cam_d*.8]; rp[:3,0]=[1,0,0]; rp[:3,1]=[0,-1,0]; rp[:3,2]=[0,0,-1]
    scene.add(pyrender.DirectionalLight(color=[0.9,0.9,1], intensity=1.5), pose=rp)
    r = pyrender.OffscreenRenderer(viewport_width=img_width, viewport_height=img_height)
    color, _ = r.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    r.delete()
    return color


def render_outfit_comparison(body_verts, body_faces, garment_meshes_small,
                               body_large_verts=None, body_large_faces=None,
                               garment_meshes_large=None):
    img_s = render_outfit_panel(body_verts, body_faces, garment_meshes_small, GARMENT_COLORS_SMALL)
    bv = body_large_verts if body_large_verts is not None else body_verts
    bf = body_large_faces if body_large_faces is not None else body_faces
    gl = garment_meshes_large if garment_meshes_large is not None else garment_meshes_small
    img_l = render_outfit_panel(bv, bf, gl, GARMENT_COLORS_LARGE)
    return image_to_base64(img_s), image_to_base64(img_l)
