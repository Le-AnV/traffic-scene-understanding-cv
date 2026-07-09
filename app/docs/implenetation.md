# Implementation

# 1. Technology Stack

Hệ thống được xây dựng theo kiến trúc tách biệt giữa giao diện người dùng, dịch vụ xử lý yêu cầu và pipeline suy luận nhằm tăng khả năng tái sử dụng mã nguồn và thuận tiện cho việc mở rộng sau này.

| Component        | Technology                           | Purpose                                          |
| ---------------- | ------------------------------------ | ------------------------------------------------ |
| Frontend         | HTML5, CSS3, JavaScript, Bootstrap 5 | Xây dựng giao diện web                           |
| Backend          | FastAPI                              | Xây dựng REST API và xử lý yêu cầu từ người dùng |
| Inference Engine | PyTorch                              | Thực hiện suy luận mô hình Deep Learning         |
| Computer Vision  | OpenCV, NumPy                        | Đọc ảnh, tiền xử lý và hậu xử lý                 |
| Image Processing | Pillow                               | Chuyển đổi định dạng ảnh                         |
| Storage          | Amazon S3                            | Lưu trữ mô hình, ảnh đầu vào và kết quả          |
| Web Server       | Uvicorn                              | Chạy ứng dụng FastAPI                            |
| Deployment       | AWS EC2                              | Triển khai hệ thống                              |

---

# 2. Frontend

Frontend được xây dựng bằng HTML, CSS và JavaScript kết hợp với Bootstrap 5 nhằm tạo giao diện trực quan và dễ sử dụng.

Các chức năng chính gồm:

- Upload ảnh từ máy tính.
- Hiển thị ảnh gốc.
- Hiển thị Semantic Segmentation.
- Hiển thị Depth Map.
- Hiển thị ảnh Scene Understanding.
- Theo dõi trạng thái xử lý.
- Tải xuống kết quả sau khi suy luận hoàn tất.

Frontend chỉ đảm nhiệm việc tương tác với người dùng và gửi yêu cầu tới Backend thông qua HTTP API.

---

# 3. Backend

Backend sử dụng FastAPI để xây dựng RESTful API.

FastAPI được lựa chọn vì:

- Hiệu năng cao nhờ ASGI.
- Hỗ trợ asynchronous programming.
- Tích hợp Swagger UI để kiểm thử API.
- Dễ triển khai trên AWS EC2.
- Phù hợp với các hệ thống AI Inference.

Backend chịu trách nhiệm:

- Nhận yêu cầu từ giao diện web.
- Kiểm tra dữ liệu đầu vào.
- Upload ảnh lên Amazon S3.
- Gọi Inference Pipeline.
- Upload kết quả lên Amazon S3.
- Trả kết quả cho người dùng.

---

# 4. Code Reusability

Một trong những mục tiêu của dự án là tận dụng lại toàn bộ pipeline suy luận đã được xây dựng trước đó.

Thay vì viết lại logic xử lý trong Backend, FastAPI chỉ đóng vai trò gọi các module có sẵn trong thư mục `./inference`.

Cấu trúc được sử dụng như sau:

```text
inference/
│
├── segmentation/
│   ├── preprocess.py
│   ├── inference.py
│   └── postprocess.py
│
├── depth/
│   ├── preprocess.py
│   ├── inference.py
│   └── postprocess.py
│
└── pipeline.py
```

Trong đó:

- `segmentation/` xử lý toàn bộ pipeline của U-Net.
- `depth/` xử lý toàn bộ pipeline của MiDaS.
- `pipeline.py` kết hợp hai kết quả thành một quy trình Scene Understanding hoàn chỉnh.

Backend chỉ cần import và gọi pipeline:

```python
result = run_pipeline(image_path=image_path)
```

Cách tiếp cận này giúp:

- Không trùng lặp mã nguồn.
- Dễ bảo trì.
- Có thể sử dụng chung cho Notebook, API hoặc các ứng dụng khác.
- Việc cập nhật mô hình không ảnh hưởng đến Backend.

---

# 5. Backend Architecture

Backend được chia thành các module độc lập.

```text
backend/

├── main.py
├── api/
│   └── routes.py
│
├── services/
│   ├── inference_service.py
│   └── s3_service.py
│
├── utils/
│   └── file_utils.py
│
└── config.py
```

Trong đó:

- `main.py` khởi tạo ứng dụng FastAPI.
- `routes.py` định nghĩa các API.
- `inference_service.py` gọi pipeline suy luận.
- `s3_service.py` quản lý upload và download dữ liệu từ Amazon S3.
- `config.py` quản lý các biến cấu hình.

---

# 6. Request Processing

Luồng xử lý của hệ thống diễn ra như sau:

```text
User

↓

Frontend

↓

FastAPI

↓

Upload Input Image to Amazon S3

↓

Inference Pipeline

↓

Semantic Segmentation

+

Depth Estimation

↓

Generate Outputs

↓

Upload Results to Amazon S3

↓

Return Response

↓

Frontend Display
```

---

# 7. Amazon S3 Integration

Amazon S3 được sử dụng để lưu trữ toàn bộ dữ liệu của hệ thống.

```text
scene-understanding/

├── models/
│
├── input/
│
└── output/
```

Trong quá trình khởi động:

- Backend tải các mô hình từ `models/`.
- Mô hình được giữ trong bộ nhớ để phục vụ inference.

Trong quá trình xử lý:

- Ảnh người dùng được lưu vào `input/`.
- Kết quả suy luận được lưu vào `output/`.

Điều này giúp giảm thời gian tải mô hình cho mỗi yêu cầu và tăng hiệu năng của hệ thống.

---

# 8. API Design

Backend cung cấp các REST API chính:

| Method | Endpoint             | Description                               |
| ------ | -------------------- | ----------------------------------------- |
| POST   | `/predict`           | Nhận ảnh và thực hiện Scene Understanding |
| GET    | `/health`            | Kiểm tra trạng thái hệ thống              |
| GET    | `/result/{image_id}` | Lấy thông tin kết quả của một ảnh         |

Các API được xây dựng theo chuẩn REST và trả dữ liệu ở định dạng JSON.

---

# 9. Deployment Environment

Hệ thống được triển khai trên AWS EC2.

Mỗi EC2 chạy:

- FastAPI
- Uvicorn
- Inference Pipeline

Các mô hình được tải vào bộ nhớ khi ứng dụng khởi động và được tái sử dụng cho các yêu cầu tiếp theo.

Amazon S3 đóng vai trò là nơi lưu trữ tập trung cho mô hình, dữ liệu đầu vào và kết quả đầu ra, giúp các EC2 có thể chia sẻ cùng một nguồn dữ liệu mà không cần đồng bộ thủ công.

# 10. Configuration Management

Để tăng tính bảo mật và thuận tiện khi triển khai trên nhiều môi trường (Development, Testing, Production), toàn bộ thông tin cấu hình được tách khỏi mã nguồn và lưu trong tệp `.env`.

Các thông tin cấu hình bao gồm:

- AWS Access Key
- AWS Secret Access Key
- AWS Region
- Amazon S3 Bucket Name
- Đường dẫn lưu trữ dữ liệu
- Thông tin cấu hình của ứng dụng

Ví dụ:

```text
AWS_ACCESS_KEY_ID=xxxxxxxxxxxxxxxx
AWS_SECRET_ACCESS_KEY=xxxxxxxxxxxxxxxx
AWS_REGION=ap-southeast-1

S3_BUCKET=scene-understanding

MODEL_FOLDER=models
INPUT_FOLDER=input
OUTPUT_FOLDER=output
```

Backend sẽ đọc các biến môi trường này khi khởi động ứng dụng và sử dụng chúng để kết nối với Amazon S3 cũng như quản lý các đường dẫn lưu trữ.

Việc tách cấu hình ra khỏi mã nguồn mang lại các lợi ích sau:

- Không để lộ thông tin nhạy cảm trong source code.
- Dễ dàng thay đổi môi trường triển khai mà không cần sửa mã nguồn.
- Thuận tiện khi triển khai trên nhiều EC2.
- Tuân theo nguyên tắc quản lý cấu hình của các ứng dụng hiện đại.

# Project Structure

Dự án được chia thành hai thành phần chính:

- **`inference/`**: chứa toàn bộ pipeline Scene Understanding đã được xây dựng trước đó.
- **`app/`**: chứa toàn bộ mã nguồn của website, bao gồm Backend, Frontend và các dịch vụ kết nối với AWS.

Cấu trúc thư mục như sau:

```text
project/
│
├── app/
│   ├── main.py                 # Entry point của FastAPI
│   │
│   ├── api/
│   │   └── routes.py           # Định nghĩa REST API
│   │
│   ├── services/
│   │   ├── inference_service.py
│   │   └── s3_service.py
│   │
│   ├── templates/              # HTML
│   │
│   ├── static/
│   │   ├── css/
│   │   ├── js/
│   │   └── images/
│   │
│   ├── config.py               # Đọc cấu hình từ .env
│   └── utils/
│
├── inference/
│   │
│   ├── segmentation/
│   │
│   ├── depth/
│   │
│   └── pipeline.py             # Scene Understanding Pipeline
│
├── .env
├── requirements.txt
└── README.md
```

Trong kiến trúc này:

- `app/` chịu trách nhiệm xây dựng website và cung cấp API.
- `inference/` chứa toàn bộ logic AI, bao gồm tiền xử lý, suy luận và hậu xử lý.
- `config.py` đọc các biến cấu hình từ tệp `.env`.
- `services/` đóng vai trò trung gian giữa Backend, Amazon S3 và Inference Pipeline.

---

# Code Reusability

Để tránh trùng lặp mã nguồn, Backend không triển khai lại các thuật toán xử lý ảnh.

Thay vào đó, `inference_service.py` chỉ thực hiện việc gọi pipeline đã có trong thư mục `../inference`.

Luồng hoạt động:

```text
Frontend
      │
      ▼
FastAPI
      │
      ▼
Inference Service
      │
      ▼
../inference/pipeline.py
      │
      ├──────────────┐
      ▼              ▼
Semantic         Depth
Segmentation     Estimation
      │              │
      └──────┬───────┘
             ▼
     Scene Understanding
```

Cách tổ chức này mang lại các lợi ích sau:

- Pipeline AI chỉ được xây dựng một lần và có thể tái sử dụng ở nhiều môi trường khác nhau.
- Website chỉ đóng vai trò điều phối, không chứa logic Machine Learning.
- Việc nâng cấp hoặc thay thế mô hình chỉ cần cập nhật trong thư mục `inference/` mà không ảnh hưởng đến mã nguồn của website.
- Pipeline có thể được sử dụng lại cho Notebook, CLI, REST API hoặc các ứng dụng khác mà không cần chỉnh sửa.
