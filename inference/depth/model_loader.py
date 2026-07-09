import os
from typing import Any

import torch

from inference.depth.config import DEFAULT_MODEL_NAME, DEFAULT_MODEL_PATH


def load_depth_model(
    device: torch.device | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    model_path: str = DEFAULT_MODEL_PATH,
) -> tuple[torch.nn.Module, Any]:
    """
    Load a pretrained MiDaS depth estimation model and its preprocessing transform.

    Args:
        device: Target device.
        model_name: MiDaS model name.
        model_path: Path to the pretrained checkpoint.

    Returns:
        tuple:
            - Loaded MiDaS model.
            - Corresponding preprocessing transform.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    else:
        print(f"Loading model from: {model_path}")

    model = torch.hub.load(
        repo_or_dir="intel-isl/MiDaS",
        model=model_name,
        pretrained=False,
        trust_repo=True,
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    # Handle checkpoints saved as {"model": state_dict}
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]

    model.load_state_dict(checkpoint)  # type: ignore
    model.to(device)  # type: ignore
    model.eval()  # type: ignore

    transforms = torch.hub.load(
        repo_or_dir="intel-isl/MiDaS",
        model="transforms",
    )

    transform = (
        transforms.dpt_transform  # type: ignore
        if model_name.startswith("DPT")
        else transforms.small_transform  # type: ignore
    )

    return model, transform  # type: ignore


# device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
# model, transform = load_depth_model(device=device)  # type: ignore
