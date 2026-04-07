# algorithms/dataset.py
import os
from PIL import Image
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class WatermarkDataset(Dataset):
    def __init__(self, cover_dir, watermark_dir=None, image_size=256, transform=None):
        """
        cover_dir: path to folder with cover images
        watermark_dir: path to folder with watermark images (optional)
        If watermark_dir is None, synthetic random binary watermarks will be generated.
        """
        self.cover_paths = [os.path.join(cover_dir, f) for f in os.listdir(cover_dir)
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if watermark_dir:
            self.watermark_paths = [os.path.join(watermark_dir, f) for f in os.listdir(watermark_dir)
                                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        else:
            self.watermark_paths = None

        self.image_size = image_size
        self.transform = transform or T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.cover_paths)

    def __getitem__(self, idx):
        cover_path = self.cover_paths[idx]
        cover = Image.open(cover_path).convert('RGB')
        cover = self.transform(cover)  # [3,H,W], values 0..1

        if self.watermark_paths:
            wm_path = random.choice(self.watermark_paths)
            # wm = Image.open(wm_path).convert('L')  # grayscale
            # wm = self.transform(wm)  # [1,H,W]
            wm = Image.open(wm_path).convert('L')  # grayscale
            wm = self.transform(wm)  # [1,H,W]

            # 🔥 IMPORTANT: make watermark binary (for sharp extraction)
            wm = (wm > 0.5).float()
        else:
            # synthetic watermark: small logo centered or random binary mask
            wm = self._synthetic_watermark()

        return cover, wm

    def _synthetic_watermark(self):
        # create binary mask with small centered square or random pattern
        import torchvision.transforms.functional as F
        import torch
        size = self.image_size
        mask = torch.zeros(1, size, size)
        # place a small square logo at center
        s = size // 6
        start = size//2 - s//2
        mask[:, start:start+s, start:start+s] = 1.0
        # optionally add random noise to mask
        if random.random() > 0.8:
            mask = (torch.rand_like(mask) > 0.5).float()
        return mask