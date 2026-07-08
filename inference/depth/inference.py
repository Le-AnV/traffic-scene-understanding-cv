import numpy as np
import torch


def depth_inference(
    input_tensor: torch.Tensor,
    model: torch.nn.Module,
) -> torch.Tensor:

    with torch.no_grad():
        prediction = model(input_tensor)

    return prediction
