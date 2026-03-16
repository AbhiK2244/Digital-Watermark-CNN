# algorithms/utils.py
import torchvision.utils as vutils
import torch

def save_tensor_image(tensor, path):
    """
    tensor: [B, C, H, W] or [C,H,W] in [0,1]
    saves first image if batch
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    vutils.save_image(tensor, path)