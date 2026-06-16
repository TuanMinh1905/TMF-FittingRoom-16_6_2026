# Pipeline Tích Hợp TailorNet vào Website Bán Hàng

## Tổng Quan Kiến Trúc

```mermaid
flowchart TD
    A[Trang sản phẩm] -->|Nhấn 'Thử Đồ'| B[Phòng Thử Đồ]
    B --> C[Nhập số đo\nchiều cao + cân nặng + giới tính]
    C --> D[Chọn sản phẩm muốn thử\ntừ giỏ hàng]
    D --> E[Nhấn 'Thử Ngay']
    E --> F[TailorNet API\nPOST /try-on]
    F --> G[Hiển thị kết quả\nSize nhỏ vs Size lớn]
    G --> H{Hài lòng?}
    H -->|Chọn size| I[Thêm vào giỏ hàng đúng size]
    H -->|Thử lại| D
```

---

## Phân Tích Từng Bước

### Bước 1 — Trang Sản Phẩm (Đã có)

**Thêm vào trang hiện tại:**
- Nút **"👗 Thử Đồ Ảo"** bên cạnh nút "Thêm vào giỏ hàng"
- Khi nhấn: lưu `{product_id, garment_type, available_sizes}` vào session/localStorage
- Redirect sang trang Phòng Thử Đồ

**Thông tin product cần bổ sung vào DB:**

| Field hiện có | Field cần thêm |
|---|---|
| name, price, images | `tailornet_type` |
| sizes: S/M/L/XL | (dùng sizes hiện có) |
| category | (map sang tailornet_type) |

**Mapping category → TailorNet type:**
```
Áo thun, tank top   → "t-shirt"
Áo sơ mi, blouse    → "shirt"
Quần dài, jeans     → "pant"
Quần short, shorts  → "short-pant"
Váy, skirt          → "skirt"
```

---

### Bước 2 — Phòng Thử Đồ (Trang mới cần tạo)

**URL đề xuất:** `/fitting-room`

**Layout gồm 3 section:**

```
┌─────────────────────────────────────────┐
│  1. SẢN PHẨM ĐÃ CHỌN (từ localStorage) │
│  [Áo thun đen M-XL] [Quần đen S-L]    │
├─────────────────────────────────────────┤
│  2. SỐ ĐO CỦA BẠN                      │
│  Chiều cao: [___] Cân nặng: [___]       │
│  Giới tính: [Nam/Nữ]                   │
├─────────────────────────────────────────┤
│  3. CHỌN SẢN PHẨM ĐỂ THỬ              │
│  ☑ Áo thun đen  (Size so sánh: M vs XL)│
│  ☐ Quần đen     (Size so sánh: S vs L) │
│                                         │
│  [⚡ THỬ ĐỒ NGAY]                      │
└─────────────────────────────────────────┘
```

---

### Bước 3 — Gọi TailorNet API

**Trường hợp 1: Thử 1 sản phẩm**
```json
POST /try-on
{
  "height_cm": 165,
  "weight_kg": 55,
  "gender": "female",
  "garment_type": "t-shirt",
  "size_small": "M",
  "size_large": "XL"
}
```
→ Nhận về 2 ảnh: Size M vs Size XL

**Trường hợp 2: Thử 2 sản phẩm (áo + quần)**
```
Gọi 2 request song song:
  Request 1: garment_type="t-shirt", size_small="M", size_large="XL"
  Request 2: garment_type="pant", size_small="S", size_large="L"

→ Hiển thị 4 ảnh: áo M | áo XL | quần S | quần L
```

> [!NOTE]
> TailorNet không render áo + quần cùng lúc trên 1 body. Mỗi garment_type cần 1 API call riêng. Có thể gọi song song (Promise.all) để tiết kiệm thời gian.

---

### Bước 4 — Hiển Thị Kết Quả + Chọn Size

**Layout kết quả:**
```
Áo thun đen                    Quần đen
┌──────────┬──────────┐    ┌──────────┬──────────┐
│  Size M  │  Size XL │    │  Size S  │  Size L  │
│  [img]   │  [img]   │    │  [img]   │  [img]   │
└──────────┴──────────┘    └──────────┴──────────┘
  [Chọn M] [Chọn XL]          [Chọn S] [Chọn L]
```

Khi nhấn "Chọn M/XL": tự động cập nhật size trong giỏ hàng và redirect về checkout.

---

## Kiến Trúc Kỹ Thuật

```mermaid
graph LR
    FE["Frontend\n(E-commerce site)"] -->|POST /try-on| TN["TailorNet API\n(Docker container\nlocalhost:8000)"]
    FE -->|GET /products| DB["Product DB\n(Đã có)"]
    TN -->|3D render| TN
    TN -->|base64 PNG| FE
```

**Deployment:**
- TailorNet backend: chạy riêng trên server (Docker), expose port 8000
- E-commerce frontend: gọi API qua `fetch()` hoặc `axios`
- Không cần thay đổi DB schema nhiều — chỉ thêm field `tailornet_type`

---

## Ưu Tiên Triển Khai

| Giai đoạn | Việc cần làm | Thời gian ước tính |
|---|---|---|
| **1** | Thêm `tailornet_type` vào DB sản phẩm | 1-2 ngày |
| **2** | Thêm nút "Thử Đồ Ảo" vào trang product | 1 ngày |
| **3** | Tạo trang `/fitting-room` | 2-3 ngày |
| **4** | Kết nối TailorNet API (gọi + hiển thị ảnh) | 1-2 ngày |
| **5** | Deploy TailorNet lên server riêng | 1 ngày |
| **Total** | | **~1 tuần** |

---

## Điểm Cần Lưu Ý

> [!IMPORTANT]
> **Thời gian xử lý:** Mỗi API call mất ~10-15 phút (CPU). Cần thêm:
> - Loading bar với estimated time
> - Hoặc chuyển sang GPU server để giảm xuống ~30 giây

> [!WARNING]
> **Giới hạn garment_type:** TailorNet chỉ hỗ trợ 5 loại trang phục cơ bản. Các sản phẩm đặc biệt (áo khoác, đầm dài...) cần map sang type gần nhất hoặc bỏ qua tính năng thử đồ.

> [!TIP]
> **Tối ưu UX:** Lưu kết quả thử đồ vào localStorage 24h để user không cần đợi lại khi quay lại trang.
