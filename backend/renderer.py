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
                     color=(0.8, 0.7, 0.6, 1.0), smooth=True,
                     outward_offset=0.0, use_subdivision=True):
    """
    Chuyển vertices + faces sang pyrender Mesh.
    smooth=True: tính vertex normals để hiển thị nếp nhăn.
    outward_offset: đẩy mesh ra ngoài theo vertex normals (mm).
                    Dùng để tránh garment bị chui vào body.
    use_subdivision: True = dùng Catmull-Clark subdivision (tab đơn).
                     False = giữ nguyên topology, chỉ smooth normals (tab outfit).
                     Subdivision gây kéo boundary vertices vào trong,
                     tạo vỡ mesh khi nhiều garment chồng nhau.
    """
    tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)

    if smooth and use_subdivision:
        # Catmull-Clark subdivision: tăng detail + smooth geometry.
        # Chỉ dùng cho single-garment (tab 1) vì boundary vertices
        # bị kéo vào bên trong body khi nhiều garment overlap.
        tri_mesh = tri_mesh.smoothed()

    # Đẩy garment ra ngoài theo vertex normals để tránh interpenetration
    if outward_offset > 0 and len(tri_mesh.vertex_normals) > 0:
        tri_mesh.vertices += tri_mesh.vertex_normals * outward_offset

    mesh = pyrender.Mesh.from_trimesh(
        tri_mesh,
        smooth=smooth,  # Smooth shading (vertex normals interpolation) vẫn bật
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=color,
            metallicFactor=0.0,
            roughnessFactor=0.85,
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

    # Garment mesh — offset ra ngoài 0.003 đơn vị (~3mm) để tránh xuyên body
    gar_mesh = mesh_to_pyrender(garment_verts, garment_faces,
                                color=garment_color, smooth=True,
                                outward_offset=0.003)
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


def _resolve_garment_interpenetration(body_verts, garment_verts, garment_faces,
                                       offset=0.004):
    """
    Giải quyết interpenetration: đẩy garment vertices ra ngoài body surface.

    Thuật toán:
    1. Tính vertex normals của garment
    2. Đẩy toàn bộ garment ra ngoài theo hướng normals

    Dùng cho outfit mode để tránh garment xuyên vào body khi không dùng subdivision.
    """
    tri_gar = trimesh.Trimesh(vertices=garment_verts, faces=garment_faces,
                              process=False)
    normals = tri_gar.vertex_normals
    if len(normals) == 0:
        return garment_verts

    # Đẩy garment ra ngoài theo vertex normals
    resolved = garment_verts + normals * offset
    return resolved


def _build_outfit_scene(body_verts, body_faces, garment_list, color_list,
                        center, camera_distance):
    """
    Tạo 1 pyrender Scene chứa body + danh sách garment, cùng camera + lights.
    Dùng chung cho cả 2 pass rendering.
    """
    scene = pyrender.Scene(
        bg_color=[0.18, 0.18, 0.18, 1.0],
        ambient_light=[0.06, 0.06, 0.06]
    )

    # Body mesh
    body_mesh = mesh_to_pyrender(body_verts, body_faces,
                                 color=(0.85, 0.70, 0.52, 1.0), smooth=True,
                                 use_subdivision=False)
    scene.add(body_mesh)

    # Garment meshes
    for (rv, gf), c in zip(garment_list, color_list):
        gar_mesh = mesh_to_pyrender(rv, gf, color=c, smooth=True,
                                    outward_offset=0.0,
                                    use_subdivision=False)
        scene.add(gar_mesh)

    # Camera
    camera_pose = np.array([
        [1, 0, 0, center[0]],
        [0, 1, 0, center[1]],
        [0, 0, 1, center[2] + camera_distance],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    scene.add(camera, pose=camera_pose)

    # 3-point lighting
    key_light = pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=4.5)
    key_pose = np.eye(4, dtype=np.float32)
    key_pose[:3, 3] = [center[0] + 1.0, center[1] + 2.0, center[2] + camera_distance]
    key_pose[:3, 0] = [1, 0, 0]
    key_pose[:3, 1] = [0, 0.94, -0.34]
    key_pose[:3, 2] = [0, 0.34,  0.94]
    scene.add(key_light, pose=key_pose)

    fill_light = pyrender.DirectionalLight(color=[0.75, 0.80, 1.0], intensity=2.0)
    fill_pose = np.eye(4, dtype=np.float32)
    fill_pose[:3, 3] = [center[0] - 1.5, center[1] + 0.5, center[2] + camera_distance * 0.6]
    fill_pose[:3, 0] = [1, 0, 0]
    fill_pose[:3, 1] = [0, 1, 0]
    fill_pose[:3, 2] = [0, 0, 1]
    scene.add(fill_light, pose=fill_pose)

    rim_light = pyrender.DirectionalLight(color=[0.9, 0.9, 1.0], intensity=1.5)
    rim_pose = np.eye(4, dtype=np.float32)
    rim_pose[:3, 3] = [center[0], center[1] + 1.0, center[2] - camera_distance * 0.8]
    rim_pose[:3, 0] = [1, 0, 0]
    rim_pose[:3, 1] = [0, -1, 0]
    rim_pose[:3, 2] = [0, 0, -1]
    scene.add(rim_light, pose=rim_pose)

    return scene


def render_outfit_panel(body_verts, body_faces, garment_meshes, garment_colors,
                         img_width=512, img_height=768):
    """
    Render 1 panel outfit bằng TWO-PASS COMPOSITING.

    Nguyên lý: Áo phải che lên quần (như thả áo ra ngoài thực tế).
    Nếu render tất cả cùng 1 scene → Z-fighting tại vùng áo chồng quần.

    Pipeline:
      Pass 1: Render body + quần (inner garments)  → ảnh nền
      Pass 2: Render áo riêng (outer garment)       → ảnh áo
      Ghép:   Nơi nào áo có pixel → dùng pixel áo, che quần bên dưới

    Kết quả: Áo luôn nằm TRÊN quần tại vùng overlap — không còn Z-fighting.
    """
    DEFAULT_COLORS = [
        (0.72, 0.82, 0.96, 1.0),
        (0.30, 0.32, 0.45, 1.0),
        (0.85, 0.72, 0.60, 1.0),
    ]

    # ── Resolve body interpenetration cho mỗi garment ───────────────
    GARMENT_OFFSETS = [0.005, 0.003, 0.002]
    resolved_garments = []
    for i, (gv, gf) in enumerate(garment_meshes):
        offset = GARMENT_OFFSETS[i] if i < len(GARMENT_OFFSETS) else 0.003
        rv = _resolve_garment_interpenetration(body_verts, gv, gf, offset=offset)
        resolved_garments.append((rv, gf))

    # Resolve garment colors
    colors = []
    for i in range(len(resolved_garments)):
        c = garment_colors[i] if i < len(garment_colors) else DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        colors.append(c)

    # ── Tính camera params (dùng chung cho cả 2 pass) ───────────────
    all_verts = np.concatenate([body_verts] + [v for v, _ in garment_meshes], axis=0)
    center = all_verts.mean(axis=0)
    extent = all_verts.max(axis=0) - all_verts.min(axis=0)
    max_extent = max(extent[0], extent[1])
    camera_distance = max_extent * 1.85

    renderer = pyrender.OffscreenRenderer(
        viewport_width=img_width,
        viewport_height=img_height
    )
    render_flags = pyrender.RenderFlags.SKIP_CULL_FACES

    if len(resolved_garments) >= 2:
        # ═══ TWO-PASS RENDERING ═══════════════════════════════════════

        # Pass 1: Body + quần (inner garments = tất cả trừ garment đầu tiên)
        inner_garments = resolved_garments[1:]
        inner_colors = colors[1:]
        scene_bg = _build_outfit_scene(
            body_verts, body_faces, inner_garments, inner_colors,
            center, camera_distance
        )
        color_bg, _ = renderer.render(scene_bg, flags=render_flags)

        # Pass 2: Áo riêng (outer garment = garment đầu tiên, KHÔNG có body)
        # Render áo alone để lấy đúng pixel mask — nơi nào áo tồn tại
        outer_garment = [resolved_garments[0]]
        outer_color = [colors[0]]
        scene_fg = _build_outfit_scene(
            body_verts, body_faces, outer_garment, outer_color,
            center, camera_distance
        )
        color_fg, depth_fg = renderer.render(scene_fg, flags=render_flags)

        # ── Tạo mask: nơi nào ÁO che lên (không phải background) ────
        # Render áo alone (không body) để biết chính xác pixel nào là áo
        scene_mask = pyrender.Scene(
            bg_color=[0.0, 0.0, 0.0, 1.0],   # background đen
            ambient_light=[1.0, 1.0, 1.0]     # sáng đều để áo trắng rõ
        )
        rv_top, gf_top = resolved_garments[0]
        mask_mesh = mesh_to_pyrender(rv_top, gf_top,
                                     color=(1.0, 1.0, 1.0, 1.0), smooth=True,
                                     outward_offset=0.0, use_subdivision=False)
        scene_mask.add(mask_mesh)
        # Dùng cùng camera
        camera_pose = np.array([
            [1, 0, 0, center[0]],
            [0, 1, 0, center[1]],
            [0, 0, 1, center[2] + camera_distance],
            [0, 0, 0, 1],
        ], dtype=np.float32)
        scene_mask.add(pyrender.PerspectiveCamera(yfov=np.pi / 4.0),
                       pose=camera_pose)
        color_mask, _ = renderer.render(scene_mask, flags=render_flags)

        # Pixel nào áo tồn tại (không phải background đen)
        shirt_mask = np.any(color_mask > 10, axis=2)

        # ── Composite: áo che lên quần ──────────────────────────────
        final = color_bg.copy()
        final[shirt_mask] = color_fg[shirt_mask]

        renderer.delete()
        return final

    else:
        # Single garment: render bình thường trong 1 scene
        scene = _build_outfit_scene(
            body_verts, body_faces, resolved_garments, colors,
            center, camera_distance
        )
        color, _ = renderer.render(scene, flags=render_flags)
        renderer.delete()
        return color


def render_outfit_comparison(
    body_verts, body_faces, garment_meshes_small,
    body_large_verts=None, body_large_faces=None,
    garment_meshes_large=None,
    garment_colors_small=None,   # List[RGBA] cho panel nhỏ
    garment_colors_large=None,   # List[RGBA] cho panel lớn
):
    """
    Render 2 panel so sánh outfit (size nhỏ / size lớn).
    garment_colors_small/large: nếu None sẽ dùng màu mặc định.
    """
    colors_s = garment_colors_small if garment_colors_small else [
        (0.72, 0.82, 0.96, 1.0), (0.40, 0.42, 0.55, 1.0), (0.85, 0.72, 0.60, 1.0)
    ]
    colors_l = garment_colors_large if garment_colors_large else [
        (0.92, 0.88, 0.86, 1.0), (0.35, 0.38, 0.48, 1.0), (0.78, 0.65, 0.55, 1.0)
    ]
    img_s = render_outfit_panel(body_verts, body_faces, garment_meshes_small, colors_s)
    bv = body_large_verts if body_large_verts is not None else body_verts
    bf = body_large_faces if body_large_faces is not None else body_faces
    gl = garment_meshes_large if garment_meshes_large is not None else garment_meshes_small
    img_l = render_outfit_panel(bv, bf, gl, colors_l)
    return image_to_base64(img_s), image_to_base64(img_l)
