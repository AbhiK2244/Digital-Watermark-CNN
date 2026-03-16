# algorithms/attacks.py
import io
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as T
import random

to_pil = T.ToPILImage()
to_tensor = T.ToTensor()

def add_gaussian_noise(img_tensor, std=0.02):
    # img_tensor in [0,1]
    noise = torch.randn_like(img_tensor) * std
    out = img_tensor + noise
    return out.clamp(0,1)

def jpeg_compress(img_tensor, quality=50):
    # convert to PIL and compress to bytes, reopen
    pil = to_pil(img_tensor.squeeze(0) if img_tensor.dim()==4 else img_tensor)
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    pil2 = Image.open(buf).convert('RGB')
    return to_tensor(pil2)

def random_attack(img_tensor):
    # img_tensor: [C,H,W] or [B,C,H,W]
    if img_tensor.dim()==4:
        batch = []
        for im in img_tensor:
            im2 = _maybe_attack(im)
            batch.append(im2)
        return torch.stack(batch)
    else:
        return _maybe_attack(img_tensor)

def _maybe_attack(im):
    import random
    if random.random() < 0.3:
        im = add_gaussian_noise(im, std=random.uniform(0.01,0.03))
    if random.random() < 0.3:
        qual = random.randint(30,90)
        im = jpeg_compress(im, quality=qual)
    return im