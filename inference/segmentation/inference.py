import numpy as np
import torch


def segmentation_inference(
    input_tensor: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device | None = None,
) -> np.ndarray:
    """
    Run semantic segmentation inference.

    Args:
        input_tensor: Preprocessed input tensor.
        model: Pretrained segmentation model.
        device: Inference device.

    Returns:
        Predicted segmentation mask (H_model, W_model).
    """
    input_tensor = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(input_tensor)
        mask = prediction.argmax(dim=1).squeeze(0).cpu().numpy()

    return mask
