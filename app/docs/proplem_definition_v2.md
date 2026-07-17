# Problem Definition

# Hệ thống Web Scene Understanding cho Ảnh và Video Giao thông

## 1. Tổng quan

Dự án hướng đến việc xây dựng một ứng dụng web cho phép người dùng tải lên ảnh hoặc video giao thông và nhận kết quả phân tích ngữ cảnh (Scene Understanding). Hệ thống tích hợp hai mô hình học sâu đã được huấn luyện sẵn để thực hiện phân tích nội dung của cảnh giao thông.

Mô hình thứ nhất thực hiện **Semantic Segmentation**, có nhiệm vụ phân loại từng điểm ảnh vào các lớp ngữ nghĩa như đường, xe, người đi bộ, tòa nhà, bầu trời,... Mô hình thứ hai thực hiện **Monocular Depth Estimation**, dùng để ước lượng khoảng cách tương đối từ camera đến từng điểm ảnh trong ảnh.

Kết quả của hai mô hình được kết hợp trong một pipeline thống nhất nhằm tạo ra bản đồ phân đoạn ngữ nghĩa, bản đồ độ sâu và thông tin khoảng cách tương đối của các đối tượng quan trọng trong cảnh. Toàn bộ hệ thống được triển khai trên máy cục bộ (localhost) và người dùng có thể truy cập thông qua trình duyệt web.

---

# 2. Các thành phần đã hoàn thành

Các thành phần Machine Learning đã được xây dựng trước khi phát triển ứng dụng web, bao gồm:

- Mô hình U-Net cho bài toán Semantic Segmentation.
- Mô hình MiDaS cho bài toán Monocular Depth Estimation.
- Pipeline tiền xử lý và hậu xử lý cho từng mô hình.
- Pipeline Scene Understanding kết hợp hai mô hình.
- Module trực quan hóa kết quả phân đoạn ngữ nghĩa, bản đồ độ sâu và ảnh Fusion Overlay.

Do đó, phạm vi của dự án tập trung vào việc xây dựng ứng dụng web và tích hợp hệ thống suy luận, không bao gồm quá trình huấn luyện mô hình.

---

# 3. Mục tiêu

Hệ thống được xây dựng nhằm đáp ứng các mục tiêu sau:

- Cung cấp giao diện web cho phép người dùng tải lên ảnh hoặc video giao thông.
- Thực hiện Scene Understanding bằng các mô hình học sâu đã được huấn luyện.
- Hiển thị kết quả Semantic Segmentation, Depth Map và Fusion Overlay.
- Phân tích khoảng cách tương đối của các đối tượng quan trọng trong cảnh giao thông.
- Cho phép người dùng tải kết quả xử lý về máy.
- Xây dựng hệ thống theo hướng mô-đun để thuận tiện cho việc bảo trì và mở rộng trong tương lai.

---

# 4. Yêu cầu chức năng

Hệ thống cần hỗ trợ các chức năng sau:

- Người dùng tải lên ảnh giao thông.
- Người dùng tải lên video giao thông.
- Kiểm tra định dạng tệp đầu vào.
- Thực hiện Semantic Segmentation.
- Thực hiện Monocular Depth Estimation.
- Tách từng đối tượng bằng thuật toán Connected Components.
- Ước lượng khoảng cách tương đối của các đối tượng quan trọng.
- Sinh ảnh Fusion Overlay kết hợp kết quả phân đoạn và thông tin khoảng cách.
- Hiển thị kết quả trực tiếp trên giao diện web.
- Cho phép tải xuống ảnh hoặc video sau khi xử lý.

---

# 5. Yêu cầu phi chức năng

Ngoài các chức năng chính, hệ thống cần đáp ứng các yêu cầu sau:

- Thời gian phản hồi ngắn trong quá trình suy luận.
- Hoạt động hoàn toàn trên máy cục bộ, không phụ thuộc vào dịch vụ điện toán đám mây.
- Chỉ tải các mô hình AI một lần khi ứng dụng khởi động.
- Tái sử dụng các mô hình đã được nạp cho các yêu cầu tiếp theo nhằm giảm thời gian xử lý.
- Kiến trúc phần mềm được tổ chức theo hướng mô-đun, dễ bảo trì và mở rộng.
- Dễ dàng thay thế hoặc cập nhật mô hình AI trong tương lai.
- Giao diện trực quan, dễ sử dụng đối với người dùng.

---

# 6. Kiến trúc hệ thống

Hệ thống được tổ chức theo kiến trúc nhiều lớp, bao gồm giao diện người dùng, ứng dụng web và pipeline suy luận.

```text
                     Người dùng
                          │
                          ▼
                  Trình duyệt Web
                          │
                          ▼
                 FastAPI Web Server
                          │
                          ▼
          Scene Understanding Pipeline
                 ┌────────┴────────┐
                 │                 │
                 ▼                 ▼
      Semantic Segmentation   Depth Estimation
            (U-Net)               (MiDaS)
                 └────────┬────────┘
                          ▼
              Phân tích khoảng cách đối tượng
                          ▼
                 Sinh Fusion Overlay
                          ▼
                 Hiển thị kết quả Web
```

Trong kiến trúc này:

- **FastAPI** tiếp nhận yêu cầu từ người dùng và điều phối toàn bộ quá trình xử lý.
- **Pipeline Scene Understanding** thực hiện suy luận bằng hai mô hình AI.
- **Semantic Segmentation** tạo bản đồ phân đoạn ngữ nghĩa của ảnh.
- **Depth Estimation** tạo bản đồ độ sâu tương đối.
- **Connected Components Analysis** được sử dụng để tách từng đối tượng riêng biệt và tính toán khoảng cách tương đối.
- **Fusion Overlay** kết hợp kết quả phân đoạn ngữ nghĩa và thông tin khoảng cách để trực quan hóa kết quả cuối cùng.

---

# 7. Quy trình xử lý

Quy trình xử lý một yêu cầu được thực hiện theo các bước sau:

1. Người dùng tải lên ảnh hoặc video thông qua giao diện web.
2. Hệ thống kiểm tra định dạng của tệp đầu vào.
3. Ứng dụng đưa dữ liệu vào Scene Understanding Pipeline.
4. Pipeline thực hiện:
   - Semantic Segmentation bằng mô hình U-Net.
   - Monocular Depth Estimation bằng mô hình MiDaS.

5. Hệ thống kết hợp kết quả của hai mô hình để phân tích khoảng cách tương đối của các đối tượng.
6. Sinh các kết quả trực quan bao gồm Semantic Segmentation, Depth Map và Fusion Overlay.
7. Hiển thị kết quả trên giao diện web.
8. Người dùng có thể tải các kết quả xử lý về máy.

---

# 8. Tổ chức dữ liệu đầu ra

Các kết quả được lưu tạm thời trong thư mục cục bộ của ứng dụng.

```text
outputs/

├── segmentation/
│   ├── image_001.png
│   └── ...
│
├── depth/
│   ├── image_001.png
│   └── ...
│
├── fusion/
│   ├── image_001.png
│   └── ...
│
└── videos/
    ├── output_video.mp4
    └── ...
```

Việc lưu trữ cục bộ giúp đơn giản hóa quá trình triển khai và thuận tiện cho việc kiểm tra, đánh giá cũng như phát triển hệ thống trong môi trường localhost.

---

# 9. Triển khai hệ thống

Ứng dụng được triển khai trên máy cục bộ và vận hành thông qua FastAPI.

Khi ứng dụng khởi động, các mô hình AI sẽ được tải vào bộ nhớ một lần duy nhất. Trong quá trình hoạt động, tất cả yêu cầu từ người dùng sẽ sử dụng lại các mô hình đã được nạp, giúp giảm đáng kể thời gian suy luận cho các lần xử lý tiếp theo.

Hệ thống được thiết kế theo hướng mô-đun, cho phép dễ dàng thay thế mô hình AI hoặc bổ sung thêm các chức năng mới mà không ảnh hưởng đến các thành phần còn lại.

---

# 10. Kết quả mong đợi

Sau khi hoàn thành, hệ thống sẽ cho phép người dùng:

- Truy cập ứng dụng thông qua trình duyệt web.
- Tải lên ảnh hoặc video giao thông.
- Quan sát kết quả Semantic Segmentation.
- Quan sát bản đồ độ sâu (Depth Map).
- Quan sát ảnh Fusion Overlay kết hợp thông tin phân đoạn và khoảng cách.
- Tải xuống các kết quả sau khi xử lý.

Hệ thống cung cấp một quy trình Scene Understanding hoàn chỉnh, trực quan và dễ sử dụng, đồng thời tạo nền tảng để mở rộng thêm các chức năng phân tích giao thông thông minh trong tương lai.
