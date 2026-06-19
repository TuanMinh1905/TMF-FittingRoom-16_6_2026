# 🧵 Kế Hoạch Tích Hợp TailorNet Virtual Try-On vào Website Bán Hàng

> **Mục tiêu:** Người dùng có thể chọn sản phẩm → vào Phòng Thử Đồ → nhập số đo → xem áo/quần 3D đúng màu, đúng dáng (rộng vs chật) → chọn size đúng → thanh toán.

---

## 1. Hiện Trạng Kỹ Thuật

### ✅ Đã có (TailorNet Backend)

| Component | Trạng thái | Ghi chú |
|---|---|---|
| `POST /try-on` | ✅ Hoạt động | 1 garment, 2 panel (size nhỏ vs size lớn) |
| `POST /try-on-outfit` | ✅ Code xong | Nhiều garment cùng 1 ảnh (áo + quần) — cần test |
| Màu sản phẩm từ `color_hex` | ✅ Hoạt động | Truyền hex, renderer tô đúng màu |
| `extreme_demo` mode | ✅ Hoạt động | 155cm/40kg vs 192cm/115kg |
| Docker container | ✅ Chạy được | `localhost:8000` |
| Frontend demo | ✅ Hoạt động | `localhost:3000` |

### ❌ Chưa có (cần build)

- Trang `/fitting-room` trong website bán hàng thật
- Nút "Thử Đồ Ảo" trên trang sản phẩm
- Field `tailornet_type` và `color_hex` trong DB sản phẩm
- Kết nối giỏ hàng ↔ Phòng Thử Đồ
- Nút "Chọn size này" → cập nhật giỏ hàng
- Loading UX (mỗi request ~10-15 phút CPU)

---

## 2. Kiến Trúc Hệ Thống

```
┌─────────────────────────────────────────────────────┐
│              Website Bán Hàng (Frontend)             │
│                                                     │
│  [Trang sản phẩm]──► [Giỏ hàng]──► [Fitting Room]  │
│        │                                  │          │
│  "Thử Đồ Ảo" btn          form số đo + chọn sản phẩm│
└────────────────────────────────────┬────────────────┘
                                     │ POST /try-on-outfit
                                     ▼
                    ┌────────────────────────────────┐
                    │   TailorNet API (Docker :8000) │
                    │                                │
                    │  1. measurements → SMPL beta   │
                    │  2. size → gamma               │
                    │  3. inference (PyTorch CPU)    │
                    │  4. render (pyrender/osmesa)   │
                    │  5. return base64 PNG          │
                    └────────────────────────────────┘
```

---

## 3. Thay Đổi Database Sản Phẩm

Thêm **2 field** vào bảng sản phẩm hiện có:

```sql
ALTER TABLE products
  ADD COLUMN tailornet_type VARCHAR(20) DEFAULT NULL,
  ADD COLUMN color_hex      VARCHAR(7)  DEFAULT '#808080';
```

### Mapping category → `tailornet_type`

| Danh mục sản phẩm | tailornet_type | Ví dụ sản phẩm |
|---|---|---|
| Áo thun, tank top, áo ba lỗ | `t-shirt` | Basic tee, crop top |
| Áo sơ mi, blouse, áo dài tay | `shirt` | Oxford shirt, blouse |
| Quần dài, jeans, jogger | `pant` | Skinny jeans, chino |
| Quần short, quần đùi | `short-pant` | Bermuda, shorts |
| Váy, chân váy | `skirt` | Mini skirt, maxi skirt |
| Áo khoác, đầm, jumpsuit | `NULL` | Không hỗ trợ — ẩn nút Thử Đồ |

> Sản phẩm có `tailornet_type = NULL` → **không hiển thị** nút "Thử Đồ Ảo".

---

## 4. API Contract (đã implement)

### 4.1 Thử 1 sản phẩm
```
POST http://[tailornet-server]:8000/try-on

{
  "height_cm": 165,
  "weight_kg": 55,
  "gender": "female",
  "garment_type": "t-shirt",
  "size_small": "M",
  "size_large": "XL",
  "garment_color_hex": "#2C2C2C",
  "pose_idx": 0
}
```

### 4.2 Thử outfit (áo + quần cùng lúc) — cần test ngày mai
```
POST http://[tailornet-server]:8000/try-on-outfit

{
  "height_cm": 165,
  "weight_kg": 55,
  "gender": "female",
  "garments": [
    { "garment_type": "shirt",  "size_small": "S", "size_large": "L" },
    { "garment_type": "pant",   "size_small": "S", "size_large": "L" }
  ]
}

→ Response:
{
  "image_small": "<base64>",   // shirt S + pant S cùng 1 ảnh
  "image_large": "<base64>",   // shirt L + pant L cùng 1 ảnh
}
```

---

## 5. Thiết Kế UI — Phòng Thử Đồ

```
╔══════════════════════════════════════════════════════════╗
║  👗  PHÒNG THỬ ĐỒ ẢO                                    ║
╠══════════════════════════════════════════════════════════╣
║  📦 SẢN PHẨM ĐANG THỬ                                   ║
║  ┌──────────┐  ┌──────────┐                             ║
║  │ [img]    │  │ [img]    │  [+ Thêm từ giỏ hàng]      ║
║  │ Áo trắng │  │ Quần đen │                             ║
║  │ shirt ●  │  │ pant  ●  │                             ║
║  └──────────┘  └──────────┘                             ║
║                                                          ║
║  📐 SỐ ĐO CỦA BẠN                                       ║
║  Chiều cao: [165] cm   Cân nặng: [55] kg                ║
║  Giới tính: ( Nam  ● Nữ )   Tư thế: [Đứng thẳng ▼]    ║
║                                                          ║
║  SIZE SO SÁNH                                            ║
║  Áo trắng:  Nhỏ [S ▼]  Lớn [L ▼]                      ║
║  Quần đen:  Nhỏ [S ▼]  Lớn [L ▼]                      ║
║                                                          ║
║  [🎽 THỬ ĐỒ NGAY]   [⚡ XEM CỰC ĐẠI]                  ║
╠══════════════════════════════════════════════════════════╣
║  📊 KẾT QUẢ                                              ║
║  ┌───────────────────┐   ┌───────────────────┐          ║
║  │  [ảnh size nhỏ]  │   │  [ảnh size lớn]  │          ║
║  │   S — Vừa sát     │   │   L — Rộng rãi    │          ║
║  │  [✓ Chọn size S] │   │  [✓ Chọn size L] │          ║
║  └───────────────────┘   └───────────────────┘          ║
╚══════════════════════════════════════════════════════════╝
```

---

## 6. Loading UX — Xử Lý Thời Gian Chờ ~15 Phút

```
Nhấn "Thử Đồ Ngay"
       │
       ▼
Progress bar + thông báo từng giai đoạn:
  "⚙️ Đang tạo mô hình cơ thể 3D..."          0% → 15%
  "🧵 Đang mô phỏng vải TailorNet..."           15% → 60%
  "💡 Đang tính toán ánh sáng 3D..."            60% → 85%
  "🎨 Đang render hình ảnh cuối cùng..."        85% → 95%
  "✅ Hoàn tất!"                                95% → 100%
       │
       ▼
Hiển thị 2 ảnh kết quả
```

```javascript
// Luồng dữ liệu vào Fitting Room (từ trang sản phẩm)
localStorage.setItem('fitting_items', JSON.stringify([{
  product_id: 123,
  name: "Black Woven Loose Pants",
  image: "/img/product123.jpg",
  tailornet_type: "pant",
  color_hex: "#111827",
  available_sizes: ["S", "M", "L", "XL"],
  selected: { small: "S", large: "L" }
}]));
```

---

## 7. Roadmap 4 Giai Đoạn

### 🔷 Giai Đoạn 1 — Backend & Database (Ngày 1)

- [ ] Test `POST /try-on-outfit` với áo + quần — fix nếu có bug
- [ ] Test màu hex đang render đúng chưa (thử `#DC2626` đỏ, `#111827` đen)
- [ ] Thêm `tailornet_type` và `color_hex` vào bảng `products`
- [ ] Populate data: map từng danh mục sản phẩm → `tailornet_type`
- [ ] Kiểm tra `GarmentItem` trong `/try-on-outfit` có field `color_hex` chưa (hiện chỉ có `garment_type`, `size_small`, `size_large`)

---

### 🔷 Giai Đoạn 2 — Trang Sản Phẩm (Ngày 2)

- [ ] Thêm nút **"👗 Thử Đồ Ảo"** vào product detail page
- [ ] Chỉ hiện nút nếu `tailornet_type != NULL`
- [ ] Hiển thị chấm màu từ `color_hex` cạnh nút
- [ ] Implement `addToFittingRoom()` → lưu localStorage → redirect

---

### 🔷 Giai Đoạn 3 — Trang Fitting Room (Ngày 3-5)

- [ ] Tạo route `/fitting-room`
- [ ] Section A: Hiển thị sản phẩm đang thử (đọc localStorage)
- [ ] Section B: Form nhập số đo (lưu localStorage để tự điền lần sau)
- [ ] Section C: Dropdown chọn size nhỏ/lớn per sản phẩm
- [ ] Button: gọi API → nhận base64 → hiển thị ảnh
- [ ] Loading UX: progress bar giả lập theo giai đoạn
- [ ] Section D: Kết quả + nút "Chọn size này"

---

### 🔷 Giai Đoạn 4 — Kết Nối Giỏ Hàng (Ngày 5-6)

- [ ] Nút "Chọn size M" → gọi API cập nhật cart item size
- [ ] Redirect về `/cart` sau khi chọn
- [ ] Edge case: size hết hàng → ẩn nút chọn
- [ ] Test E2E toàn bộ luồng

---

## 8. Rủi Ro & Giải Pháp

| Rủi ro | Mức độ | Giải pháp |
|---|---|---|
| Render 15 phút → user bỏ trang | 🔴 Cao | Progress bar rõ ràng + thông báo thời gian |
| `/try-on-outfit` chưa test → có bug | 🟡 Trung bình | Test ngày đầu tiên, fix trước khi build UI |
| `GarmentItem` thiếu `color_hex` | 🟡 Trung bình | Thêm field vào schema và logic render |
| Docker crash giữa chừng | 🟡 Trung bình | Health check + restart policy trong docker-compose |
| Nhiều user cùng request → quá tải | 🔴 Cao | Queue 1 request/lần (dùng `asyncio.Lock` hoặc Celery) |

---

## 9. Định Nghĩa "Done" ✅

- [ ] User vào trang sản phẩm → thấy nút "Thử Đồ Ảo"
- [ ] Nhấn nút → vào Fitting Room, thấy sản phẩm đã chọn
- [ ] Nhập số đo → nhấn "Thử" → thấy progress bar chạy
- [ ] Sau ~15 phút → thấy 2 ảnh 3D đúng màu sản phẩm
- [ ] Nhấn "Chọn size M" → size trong giỏ hàng được cập nhật
- [ ] Có thể thử cùng lúc áo + quần trong 1 ảnh
