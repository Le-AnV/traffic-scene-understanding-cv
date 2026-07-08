import torch
import segmentation_models_pytorch as smp

from inference.segmentation.config import DEFAULT_MODEL_PATH


def load_segmentation_model(
    model_path: str = DEFAULT_MODEL_PATH, device: torch.device = torch.device("cpu")
) -> torch.nn.Module:
    """
    Hàm này nạp mô hình UNet từ file checkpoint và trả về mô hình đã nạp.

    Args:
        model_path (str): Đường dẫn tới file checkpoint (.pth).
        device (torch.device): Thiết bị để chạy mô hình (CPU hoặc GPU).

    Returns:
        model (torch.nn.Module): Mô hình UNet đã nạp trọng số.
    """
    # 1. Khởi tạo lại kiến trúc mô hình UNet
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=19,
    )

    # 2. Load toàn bộ checkpoint một cách an toàn với map_location
    checkpoint = torch.load(model_path, map_location=device)

    # 3. Chỉ nạp riêng phần trọng số của mô hình từ dictionary
    model.load_state_dict(checkpoint["model_state_dict"])

    # 4. Chuyển toàn bộ mô hình sang device (CPU hoặc GPU)
    model = model.to(device)

    # 5. Chuyển sang chế độ đánh giá (Inference)
    model.eval()

    print(f"Load U-Net model completed successfully on device: {device}!")
    return model
