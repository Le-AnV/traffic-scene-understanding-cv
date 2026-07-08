import torch


def preprocess_depth_image(
    image: torch.Tensor, transform: torch.nn.Module
) -> torch.Tensor:
    return transform(image)
