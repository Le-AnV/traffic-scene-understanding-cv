# Implementation

# 1. Công nghệ sử dụng

Hệ thống được xây dựng bằng ngôn ngữ lập trình Python và phát triển theo kiến trúc mô-đun nhằm tăng khả năng bảo trì cũng như mở rộng trong tương lai.

Các công nghệ chính được sử dụng bao gồm:

| Thành phần            | Công nghệ             |
| --------------------- | --------------------- |
| Programming Language  | Python 3.10           |
| Backend Framework     | FastAPI               |
| Frontend              | HTML, CSS, JavaScript |
| Computer Vision       | OpenCV                |
| Deep Learning         | PyTorch               |
| Semantic Segmentation | U-Net                 |
| Depth Estimation      | MiDaS                 |
| Image Processing      | NumPy                 |
| Web Server            | Uvicorn               |

---

# 2. Kiến trúc hệ thống

Hệ thống được chia thành ba tầng chính:

- Presentation Layer
- Application Layer
- AI Inference Layer

```text
                    User
                      │
                      ▼
                Web Interface
                      │
                      ▼
               FastAPI Backend
                      │
      ┌───────────────┴───────────────┐
      ▼                               ▼
Semantic Segmentation          Depth Estimation
      │                               │
      └───────────────┬───────────────┘
                      ▼
          Scene Understanding Pipeline
                      ▼
             Result Visualization
```

Kiến trúc này giúp tách biệt giao diện, xử lý nghiệp vụ và mô hình AI, giúp việc bảo trì và nâng cấp hệ thống trở nên đơn giản hơn.

---

# 3. Cấu trúc thư mục

Dự án được tổ chức theo hướng mô-đun nhằm tách biệt từng chức năng.

```text
project/

│
├── app/
│   ├── static/
│   ├── templates/
│   ├── routes/
│   └── main.py
│
├── inference/
│   ├── segmentation/
│   ├── depth/
│   ├── pipeline.py
│   └── pipeline/
│
├── checkpoints/
│
├── outputs/
│
└── utils/
```

Trong đó:

- **app/** chứa toàn bộ ứng dụng web.
- **inference/** chứa pipeline AI.
- **checkpoints/** lưu các mô hình đã huấn luyện.
- **outputs/** lưu kết quả xử lý.
- **utils/** chứa các hàm dùng chung.

---

# 4. Quy trình xử lý

Sau khi người dùng tải lên ảnh hoặc video, hệ thống sẽ thực hiện các bước sau:

1. Tiếp nhận dữ liệu từ giao diện web.
2. Kiểm tra định dạng tệp.
3. Tiền xử lý dữ liệu.
4. Thực hiện Semantic Segmentation.
5. Thực hiện Monocular Depth Estimation.
6. Phân tích khoảng cách các đối tượng.
7. Sinh Fusion Overlay.
8. Trả kết quả về giao diện.

```text
Upload
   │
   ▼
Validation
   │
   ▼
Preprocessing
   │
   ▼
Semantic Segmentation
   │
   ▼
Depth Estimation
   │
   ▼
Distance Analysis
   │
   ▼
Fusion Visualization
   │
   ▼
Display Result
```

---

# 5. Semantic Segmentation

Hệ thống sử dụng mô hình U-Net để phân đoạn ngữ nghĩa.

Quá trình xử lý bao gồm:

- Resize ảnh đầu vào.
- Chuẩn hóa dữ liệu.
- Thực hiện suy luận.
- Chuyển đổi kết quả dự đoán thành mặt nạ phân đoạn.
- Tô màu từng lớp đối tượng.
- Chồng mặt nạ lên ảnh gốc.

Kết quả thu được là bản đồ phân đoạn giúp xác định vị trí của từng đối tượng trong cảnh giao thông.

---

# 6. Monocular Depth Estimation

Để ước lượng khoảng cách tương đối, hệ thống sử dụng mô hình MiDaS.

Pipeline xử lý bao gồm:

- Tiền xử lý ảnh.
- Thực hiện suy luận.
- Nội suy về kích thước ảnh gốc.
- Chuẩn hóa giá trị độ sâu.
- Sinh bản đồ màu (Depth Heatmap).

Bản đồ độ sâu thể hiện khoảng cách tương đối giữa camera và các vùng trong ảnh.

---

# 7. Scene Understanding Pipeline

Sau khi hoàn thành hai bước suy luận, hệ thống kết hợp kết quả để xây dựng Scene Understanding.

Pipeline thực hiện:

- Loại bỏ các lớp không cần thiết.
- Tách từng đối tượng bằng Connected Components.
- Tính giá trị median depth cho từng đối tượng.
- Phân loại khoảng cách thành Near, Medium và Far.
- Sinh ảnh Fusion Overlay.

Việc kết hợp Semantic Segmentation và Depth Estimation giúp hệ thống không chỉ xác định loại đối tượng mà còn cung cấp thông tin về vị trí tương đối của chúng trong không gian.

---

# 8. Xử lý Video

Ngoài ảnh, hệ thống còn hỗ trợ xử lý video.

Pipeline video bao gồm:

1. Đọc từng frame bằng OpenCV.
2. Thực hiện Scene Understanding trên từng frame.
3. Sinh Fusion Overlay.
4. Ghi kết quả thành video mới.
5. Trả video đã xử lý cho người dùng.

FPS của video đầu ra được giữ nguyên theo video gốc nhằm đảm bảo tốc độ phát và trải nghiệm xem không bị thay đổi.

---

# 9. Giao diện Web

Ứng dụng web được xây dựng bằng FastAPI kết hợp HTML, CSS và JavaScript.

Giao diện cung cấp các chức năng:

- Tải ảnh.
- Tải video.
- Hiển thị ảnh gốc.
- Hiển thị Semantic Segmentation.
- Hiển thị Depth Map.
- Hiển thị Fusion Overlay.
- Tải kết quả sau xử lý.

Thiết kế giao diện hướng đến sự đơn giản, trực quan và dễ sử dụng.

---

# 10. Khả năng mở rộng

Nhờ kiến trúc mô-đun, hệ thống có thể dễ dàng mở rộng trong tương lai.

Một số hướng phát triển bao gồm:

- Thay thế mô hình Semantic Segmentation bằng các kiến trúc mới.
- Bổ sung nhiều mô hình Depth Estimation khác.
- Hỗ trợ xử lý video thời gian thực từ webcam.
- Tích hợp thêm Object Detection hoặc Object Tracking.
- Triển khai lên máy chủ hoặc nền tảng điện toán đám mây khi cần thiết.
