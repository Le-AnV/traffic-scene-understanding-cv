# Problem Definition

# Web-based Scene Understanding System for Traffic Images

## 1. Overview

Dự án hướng đến việc xây dựng một hệ thống web cho phép người dùng tải lên ảnh giao thông và nhận kết quả phân tích ngữ cảnh (Scene Understanding). Hệ thống sử dụng hai mô hình đã được chuẩn bị sẵn để thực hiện:

- **Semantic Segmentation**: phân đoạn các đối tượng trong ảnh như đường, xe, người, bầu trời,...
- **Depth Estimation**: ước lượng khoảng cách từ camera đến từng điểm ảnh.

Toàn bộ quá trình suy luận được tích hợp thành một pipeline thống nhất và triển khai trên nền tảng AWS để người dùng có thể truy cập thông qua trình duyệt.

---

# 2. Existing Assets

Các thành phần Machine Learning đã được hoàn thành trước khi triển khai hệ thống:

- U-Net checkpoint cho bài toán Semantic Segmentation.
- MiDaS pretrained model cho bài toán Depth Estimation.
- Inference Pipeline kết hợp hai mô hình.
- Các hàm tiền xử lý và hậu xử lý riêng cho từng mô hình.
- Pipeline trực quan hóa kết quả.

Do đó, phạm vi của dự án tập trung vào việc xây dựng hệ thống triển khai và không bao gồm quá trình huấn luyện mô hình.

---

# 3. Objectives

Hệ thống cần đáp ứng các mục tiêu sau:

- Cung cấp giao diện web để người dùng tải ảnh giao thông.
- Thực hiện suy luận bằng hai mô hình đã được huấn luyện sẵn.
- Hiển thị ảnh gốc, Semantic Segmentation và Depth Map.
- Lưu trữ dữ liệu đầu vào và đầu ra trên Amazon S3.
- Thiết kế kiến trúc có khả năng mở rộng khi số lượng người dùng tăng.

---

# 4. Functional Requirements

Hệ thống cần hỗ trợ các chức năng sau:

- Người dùng tải ảnh từ trình duyệt.
- Kiểm tra định dạng ảnh hợp lệ.
- Lưu ảnh đầu vào lên Amazon S3.
- Thực hiện Scene Understanding.
- Sinh kết quả Semantic Segmentation.
- Sinh kết quả Depth Map.
- Hiển thị kết quả trên website.
- Lưu kết quả xử lý lên Amazon S3.

---

# 5. Non-functional Requirements

Ngoài các chức năng chính, hệ thống cần đáp ứng các yêu cầu sau:

- Thời gian phản hồi ngắn cho mỗi yêu cầu.
- Hỗ trợ nhiều người dùng truy cập đồng thời.
- Dễ dàng mở rộng bằng cách bổ sung thêm EC2.
- Tách biệt phần lưu trữ dữ liệu và phần xử lý.
- Dễ bảo trì và cập nhật mô hình trong tương lai.

---

# 6. System Architecture

Kiến trúc hệ thống được thiết kế theo mô hình nhiều tầng.

```text
                     User
                       │
                       ▼
                Web Browser
                       │
                       ▼
              Application Load Balancer
                       │
          ┌────────────┴────────────┐
          │                         │
      EC2 Instance 1           EC2 Instance 2
      Web + Inference          Web + Inference
          │                         │
          └────────────┬────────────┘
                       │
                       ▼
                   Amazon S3
      ┌────────────┼────────────┐
      │            │            │
      ▼            ▼            ▼
    Models       Input        Output
```

Trong kiến trúc này:

- EC2 chịu trách nhiệm xử lý yêu cầu từ người dùng và thực hiện suy luận.
- Amazon S3 lưu trữ mô hình, ảnh đầu vào và kết quả đầu ra.
- Khi EC2 khởi động, các mô hình được tải từ Amazon S3 vào bộ nhớ cục bộ và được tái sử dụng cho các yêu cầu tiếp theo nhằm giảm thời gian xử lý.

---

# 7. Request Processing Workflow

Quy trình xử lý một yêu cầu gồm các bước:

1. Người dùng tải ảnh lên website.
2. Website lưu ảnh đầu vào lên Amazon S3.
3. EC2 nhận yêu cầu xử lý.
4. Ảnh được đưa vào Inference Pipeline.
5. Pipeline chạy:
   - Semantic Segmentation bằng U-Net.
   - Depth Estimation bằng MiDaS.

6. Hệ thống tạo các ảnh kết quả.
7. Các kết quả được lưu lên Amazon S3.
8. Website trả kết quả cho người dùng.

---

# 8. Storage Strategy

Amazon S3 được sử dụng làm nơi lưu trữ tập trung.

```text
s3://scene-understanding/

├── models/
│   ├── unet_cityscapes.pth
│   └── dpt_large.pt
│
├── input/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
│
├── output/
│   ├── segmentation/
│   ├── depth/
│   └── overlay/
```

Mô hình chỉ được tải từ S3 khi EC2 khởi động hoặc khi có phiên bản mới. Trong quá trình vận hành, các mô hình được giữ trong bộ nhớ để phục vụ inference, trong khi ảnh đầu vào và kết quả đầu ra được lưu trữ trên Amazon S3.

---

# 9. Deployment Considerations

Hệ thống được thiết kế theo hướng mở rộng:

- Có thể bổ sung thêm EC2 phía sau Application Load Balancer khi lượng truy cập tăng.
- Có thể đóng gói ứng dụng bằng Docker để triển khai đồng nhất trên nhiều máy chủ.
- Có thể tích hợp Auto Scaling Group nhằm tự động tăng hoặc giảm số lượng EC2 theo tải hệ thống.
- Việc thay đổi mô hình chỉ yêu cầu cập nhật tệp trọng số trên Amazon S3 mà không ảnh hưởng đến giao diện người dùng.

---

# 10. Expected Outcome

Sau khi triển khai, hệ thống sẽ cho phép người dùng:

- Truy cập website thông qua trình duyệt.
- Tải ảnh giao thông lên hệ thống.
- Nhận kết quả Semantic Segmentation và Depth Map trong thời gian ngắn.
- Lưu trữ toàn bộ dữ liệu đầu vào và đầu ra trên Amazon S3.
- Vận hành trên hạ tầng AWS với khả năng mở rộng và bảo trì thuận tiện.
